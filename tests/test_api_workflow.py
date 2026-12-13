"""HTTP workflow tests for the claim API (SQLite-backed, no LLM calls).


"""
import json

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import main
from db import Base, ClaimJob, PolycontextResult, get_db


ENGINE = create_engine(
    "sqlite://",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(
    autocommit=False, autoflush=False, bind=ENGINE
)

_REAL_PROCESS_CLAIM = main._process_claim_job
_real_async = main.process_claim_async


def _override_get_db():
    db = TestingSessionLocal()
    try:
        yield db
    finally:
        db.close()


def _payload():
    return {
        "id": "PC-API-1",
        "claim": {"claimId": "CLM-API-1", "claimant": "Alice"},
        "policy": {"policyId": "POL-API-1", "product": "PBI"},
        "contextDocuments": [
            {
                "extractedDocumentId": "DOC-API-1",
                "extractedDocumentContent": "Claim report",
                "documentType": "claim_report",
                "channel": "Email",
            }
        ],
        "rules": [
            {"id": "R1", "rule": "Rule text", "status": "PASSED"},
        ],
    }


@pytest.fixture
def client(monkeypatch):
    Base.metadata.create_all(bind=ENGINE)
    main.app.dependency_overrides[get_db] = _override_get_db
    monkeypatch.setattr(main, "ADMIN_API_TOKEN", "")
    monkeypatch.setattr(main, "ALLOW_INSECURE_ADMIN", True)
    monkeypatch.setattr(main, "process_claim_async", lambda claim_id: None)
    # Do not enter the app as a context manager: startup would create tables on
    # the configured PostgreSQL engine, which is not part of these tests.
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=ENGINE)


def test_submit_stores_claim_as_initial(client):
    response = client.post("/claims", json=_payload())
    assert response.status_code == 202
    body = response.json()
    claim_id = body["claim_id"]
    assert body["status"] == "initial"
    assert body["status_url"] == f"/claims/{claim_id}/status"
    assert body["results_url"] == f"/claims/{claim_id}/results"

    status = client.get(f"/claims/{claim_id}/status")
    assert status.status_code == 200
    status_body = status.json()
    assert status_body["status"] == "initial"
    assert status_body["document_count"] == 1
    assert status_body["rule_count"] == 1
    assert status_body["result_available"] is False

    results = client.get(f"/claims/{claim_id}/results")
    assert results.status_code == 409

    listing = client.get("/claims")
    assert listing.status_code == 200
    assert listing.json()["total"] == 1


def test_admin_start_and_results(client):
    claim_id = client.post("/claims", json=_payload()).json()["claim_id"]

    started = client.post(
        f"/admin/claims/{claim_id}/start",
        json={},
        headers={"X-Admin-User": "reviewer@example.test"},
    )
    assert started.status_code == 202
    assert started.json()["status"] == "in_progress"

    db = TestingSessionLocal()
    try:
        job = db.query(ClaimJob).filter(ClaimJob.id == claim_id).first()
        assert job.started_by == "reviewer@example.test"
    finally:
        db.close()

    duplicate = client.post(f"/admin/claims/{claim_id}/start", json={})
    assert duplicate.status_code == 409

    # Simulate the background worker finishing and storing a result.
    db = TestingSessionLocal()
    try:
        job = db.query(ClaimJob).filter(ClaimJob.id == claim_id).first()
        job.status = "completed"
        job.response = json.dumps(
            {"job_id": job.id, "result": {"shap_analysis": [{"rule_id": "R1"}]}}
        )
        db.commit()
    finally:
        db.close()

    results = client.get(f"/claims/{claim_id}/results")
    assert results.status_code == 200
    assert results.json()["result"]["result"]["shap_analysis"][0]["rule_id"] == "R1"


def test_background_worker_persists_result(client, monkeypatch):
    claim_id = client.post("/claims", json=_payload()).json()["claim_id"]
    started = client.post(f"/admin/claims/{claim_id}/start", json={})
    assert started.status_code == 202

    def fake_run_shap_processing(job_id, polycontext):
        assert polycontext["contextDocuments"][0]["extractedDocumentId"] == "DOC-API-1"
        assert polycontext["rules"][0]["id"] == "R1"
        return {
            "job_id": job_id,
            "result": {"shap_analysis": [{"rule_id": "R1"}]},
        }

    monkeypatch.setattr(main, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(main, "run_shap_processing", fake_run_shap_processing)

    _REAL_PROCESS_CLAIM(claim_id)

    status = client.get(f"/claims/{claim_id}/status").json()
    assert status["status"] == "completed"
    assert status["result_available"] is True

    results = client.get(f"/claims/{claim_id}/results")
    assert results.status_code == 200
    assert results.json()["result"]["result"]["shap_analysis"][0]["rule_id"] == "R1"


def test_worker_skips_claim_that_was_not_started(client, monkeypatch):
    claim_id = client.post("/claims", json=_payload()).json()["claim_id"]
    called = {"value": False}

    def fake_run_shap_processing(job_id, polycontext):
        called["value"] = True
        return {"job_id": job_id, "result": {"shap_analysis": []}}

    monkeypatch.setattr(main, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(main, "run_shap_processing", fake_run_shap_processing)

    _REAL_PROCESS_CLAIM(claim_id)

    assert called["value"] is False
    status = client.get(f"/claims/{claim_id}/status").json()
    assert status["status"] == "initial"


def test_body_size_limit_rejects_chunked_body():
    import asyncio

    from main import BodySizeLimitMiddleware

    calls = []
    sent = []

    async def app(scope, receive, send):
        calls.append(True)

    chunks = [b"a" * 60, b"b" * 60]

    async def receive():
        if chunks:
            body = chunks.pop(0)
            return {
                "type": "http.request",
                "body": body,
                "more_body": bool(chunks),
            }
        return {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    middleware = BodySizeLimitMiddleware(app, max_bytes=100)
    asyncio.run(middleware(
        {"type": "http", "method": "POST", "headers": []},
        receive,
        send,
    ))

    assert calls == []
    assert sent[0]["status"] == 413


def test_admin_token_is_enforced_when_configured(client, monkeypatch):
    claim_id = client.post("/claims", json=_payload()).json()["claim_id"]
    monkeypatch.setattr(main, "ADMIN_API_TOKEN", "secret-token")

    unauthorized = client.post(f"/admin/claims/{claim_id}/start", json={})
    assert unauthorized.status_code == 401
    assert client.get("/claims").status_code == 401

    authorized = client.post(
        f"/admin/claims/{claim_id}/start",
        json={},
        headers={"X-Admin-Token": "secret-token"},
    )
    assert authorized.status_code == 202
    assert (
        client.get("/claims", headers={"X-Admin-Token": "secret-token"}).status_code
        == 200
    )


def test_admin_fails_closed_without_token_or_insecure_flag(client, monkeypatch):
    claim_id = client.post("/claims", json=_payload()).json()["claim_id"]
    monkeypatch.setattr(main, "ADMIN_API_TOKEN", "")
    monkeypatch.setattr(main, "ALLOW_INSECURE_ADMIN", False)

    assert client.get("/claims").status_code == 503
    assert client.post(f"/admin/claims/{claim_id}/start", json={}).status_code == 503


def test_validation_rejects_missing_documents(client):
    payload = _payload()
    payload["contextDocuments"] = []
    response = client.post("/claims", json=payload)
    assert response.status_code == 400


def test_unknown_claim_returns_404(client):
    assert client.get("/claims/does-not-exist/status").status_code == 404
    assert client.get("/claims/does-not-exist/results").status_code == 404


def test_legacy_polycontext_alias(client):
    submitted = client.post("/polycontext", json=_payload())
    assert submitted.status_code == 202
    body = submitted.json()
    assert body["status"] == "initial"
    assert body["start_url"].startswith("/admin/polycontext/")

    status = client.get(f"/polycontext/{body['job_id']}")
    assert status.status_code == 200
    assert status.json()["job_id"] == body["job_id"]
    assert status.json()["status"] == "initial"


def test_legacy_polycontext_accepts_old_lenient_payload(client):
    submitted = client.post("/polycontext", json={"anything": "goes"})
    assert submitted.status_code == 202
    body = submitted.json()
    assert body["status"] == "initial"

    status = client.get(f"/polycontext/{body['job_id']}").json()
    assert status["status"] == "initial"
    assert status["document_count"] == 0
    assert status["rule_count"] == 0


def test_legacy_polycontext_status_falls_back_to_old_table(client):
    legacy_id = "legacy-job-1"
    db = TestingSessionLocal()
    try:
        db.add(
            PolycontextResult(
                id=legacy_id,
                status="completed",
                polycontext=json.dumps(
                    {"contextDocuments": [{"extractedDocumentId": "D1"}], "rules": []}
                ),
                response=json.dumps(
                    {"result": {"shap_analysis": [{"rule_id": "OLD"}]}}
                ),
            )
        )
        db.commit()
    finally:
        db.close()

    status = client.get(f"/polycontext/{legacy_id}")
    assert status.status_code == 200
    body = status.json()
    assert body["job_id"] == legacy_id
    assert body["status"] == "completed"
    assert body["document_count"] == 1
    assert body["result"]["result"]["shap_analysis"][0]["rule_id"] == "OLD"


def test_stale_in_progress_claims_recovered_on_startup(client, monkeypatch):
    stale_id = client.post("/claims", json=_payload()).json()["claim_id"]
    fresh_id = client.post("/claims", json=_payload()).json()["claim_id"]
    client.post(f"/admin/claims/{stale_id}/start", json={})
    monkeypatch.setattr(main, "SessionLocal", TestingSessionLocal)

    assert main.recover_stale_claims() == 1

    stale = client.get(f"/claims/{stale_id}/status").json()
    assert stale["status"] == "error"
    assert client.get(f"/claims/{fresh_id}/status").json()["status"] == "initial"
    # An errored claim can be started again.
    assert client.post(f"/admin/claims/{stale_id}/start", json={}).status_code == 202


class _NoopPool:
    def shutdown(self, **kwargs):
        pass


def _started_claim(client):
    claim_id = client.post("/claims", json=_payload()).json()["claim_id"]
    assert client.post(f"/admin/claims/{claim_id}/start", json={}).status_code == 202
    return claim_id


def test_shutdown_marks_cancelled_queued_claims(client, monkeypatch):
    from concurrent.futures import Future

    claim_id = _started_claim(client)
    monkeypatch.setattr(main, "SessionLocal", TestingSessionLocal)
    cancelled = Future()
    cancelled.cancel()
    monkeypatch.setattr(main, "_ACTIVE_JOBS", {claim_id: cancelled})
    monkeypatch.setattr(main, "PROCESSING_EXECUTOR", _NoopPool())

    main._shutdown_workers()

    status = client.get(f"/claims/{claim_id}/status").json()
    assert status["status"] == "error"
    assert "before processing started" in status["error"]


def test_shutdown_marks_running_claims(client, monkeypatch):
    """A job that is mid-run when the service stops must not stay in_progress:
    uvicorn kills the process right after the lifespan hook, workers included."""
    from concurrent.futures import Future

    claim_id = _started_claim(client)
    other_id = client.post("/claims", json=_payload()).json()["claim_id"]  # still initial
    monkeypatch.setattr(main, "SessionLocal", TestingSessionLocal)
    running = Future()
    assert running.set_running_or_notify_cancel()  # not cancelled, not finished
    monkeypatch.setattr(main, "_ACTIVE_JOBS", {claim_id: running})
    monkeypatch.setattr(main, "PROCESSING_EXECUTOR", _NoopPool())

    main._shutdown_workers()

    status = client.get(f"/claims/{claim_id}/status").json()
    assert status["status"] == "error"
    assert "interrupted by a service shutdown" in status["error"]
    assert client.get(f"/claims/{other_id}/status").json()["status"] == "initial"
    # An interrupted claim can be started again.
    assert client.post(f"/admin/claims/{claim_id}/start", json={}).status_code == 202


def test_shutdown_does_not_overwrite_completed_claim(client, monkeypatch):
    """Race: the job finished just before shutdown looked at it."""
    from concurrent.futures import Future

    claim_id = _started_claim(client)
    db = TestingSessionLocal()
    try:
        job = db.query(ClaimJob).filter(ClaimJob.id == claim_id).first()
        job.status = "completed"
        job.response = json.dumps({"job_id": claim_id, "result": {"shap_analysis": []}})
        db.commit()
    finally:
        db.close()
    monkeypatch.setattr(main, "SessionLocal", TestingSessionLocal)
    stale = Future()
    stale.set_running_or_notify_cancel()
    monkeypatch.setattr(main, "_ACTIVE_JOBS", {claim_id: stale})
    monkeypatch.setattr(main, "PROCESSING_EXECUTOR", _NoopPool())

    main._shutdown_workers()

    status = client.get(f"/claims/{claim_id}/status").json()
    assert status["status"] == "completed"
    assert client.get(f"/claims/{claim_id}/results").status_code == 200


def test_shutdown_survives_database_failure(client, monkeypatch):
    from concurrent.futures import Future

    claim_id = _started_claim(client)
    running = Future()
    running.set_running_or_notify_cancel()
    monkeypatch.setattr(main, "_ACTIVE_JOBS", {claim_id: running})
    monkeypatch.setattr(main, "PROCESSING_EXECUTOR", _NoopPool())

    def broken():
        raise RuntimeError("db down")

    monkeypatch.setattr(main, "SessionLocal", broken)
    main._shutdown_workers()  # must log and return, never raise


def test_shutdown_with_no_active_jobs_touches_nothing(client, monkeypatch):
    monkeypatch.setattr(main, "_ACTIVE_JOBS", {})
    monkeypatch.setattr(main, "PROCESSING_EXECUTOR", _NoopPool())

    def must_not_be_called():
        raise AssertionError("database opened although nothing was active")

    monkeypatch.setattr(main, "SessionLocal", must_not_be_called)
    main._shutdown_workers()


def test_completion_after_shutdown_marking_clears_error_message(client, monkeypatch):
    """If the worker still finishes after shutdown marked the claim, the final
    state must be a clean ``completed`` without a stale shutdown message."""
    claim_id = _started_claim(client)

    def fake_run(job_id, polycontext):
        # simulate the shutdown hook winning the race while the job is running
        db = TestingSessionLocal()
        try:
            db.query(ClaimJob).filter(ClaimJob.id == job_id).update(
                {"status": "error", "error_message": main.SHUTDOWN_RUNNING_MESSAGE}
            )
            db.commit()
        finally:
            db.close()
        return {"job_id": job_id, "result": {"shap_analysis": []}}

    monkeypatch.setattr(main, "SessionLocal", TestingSessionLocal)
    monkeypatch.setattr(main, "run_shap_processing", fake_run)

    _REAL_PROCESS_CLAIM(claim_id)

    status = client.get(f"/claims/{claim_id}/status").json()
    assert status["status"] == "completed"
    assert "error" not in status


def test_process_claim_async_tracks_and_releases_future(client, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    pool = ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(main, "PROCESSING_EXECUTOR", pool)
    monkeypatch.setattr(main, "_process_claim_job", lambda claim_id: None)
    monkeypatch.setattr(main, "_ACTIVE_JOBS", {})
    # fixture stubs process_claim_async; restore the real one
    monkeypatch.setattr(main, "process_claim_async", _real_async)

    main.process_claim_async("abc")
    pool.shutdown(wait=True)
    assert "abc" not in main._ACTIVE_JOBS


def _eight_doc_payload(tag):
    payload = _payload()
    payload["id"] = f"PC-{tag}"
    payload["claim"] = {"claimId": f"CLM-{tag}", "claimant": "Alice"}
    payload["contextDocuments"] = [
        {
            "extractedDocumentId": f"DOC-{tag}-{i}",
            "extractedDocumentContent": f"content {tag} {i}",
            "documentType": "claim_report",
            "channel": "Email",
        }
        for i in range(8)  # > monte_carlo_threshold: exercises sampled RNG path
    ]
    payload["rules"] = [
        {"id": "R1", "rule": f"rule one {tag}", "status": "PASSED"},
        {"id": "R2", "rule": f"rule two {tag}", "status": "FAILED"},
    ]
    return payload


def _run_claims(tmp_path, monkeypatch, workers, tags):
    """Submit claims, start them all, run the REAL executor/worker/SHAP path
    (only the LLM call is faked) and return {tag: shap_analysis}."""
    import threading
    import time
    import zlib
    from concurrent.futures import ThreadPoolExecutor

    import shap_matrix_analysis as sma

    engine = create_engine(
        f"sqlite:///{tmp_path}/claims-{workers}.db",
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(autocommit=False, autoflush=False, bind=engine)

    def override_db():
        db = Session()
        try:
            yield db
        finally:
            db.close()

    inflight = {"n": 0, "peak": 0}
    guard = threading.Lock()

    def fake_score(rule_text, status, ctx, pool, meta="", deadline=None):
        with guard:
            inflight["n"] += 1
            inflight["peak"] = max(inflight["peak"], inflight["n"])
        time.sleep(0.003)
        with guard:
            inflight["n"] -= 1
        return (zlib.crc32(f"{rule_text}|{ctx}".encode()) % 1000) / 1000.0

    # Per-job concurrency would be hidden by the 8 intra-job LLM workers, so
    # measure overlap between *claims* instead.
    claim_running = {"n": 0, "peak": 0}
    real_run = main.run_shap_processing

    def tracked_run(job_id, polycontext):
        with guard:
            claim_running["n"] += 1
            claim_running["peak"] = max(claim_running["peak"], claim_running["n"])
        try:
            return real_run(job_id, polycontext)
        finally:
            with guard:
                claim_running["n"] -= 1

    monkeypatch.setattr(sma, "get_confidence_score", fake_score)
    monkeypatch.setattr(sma, "_load_api_keys", lambda: ["test-key"])
    monkeypatch.setattr(sma, "API_BASE_URL", "http://localhost:1/v1")
    monkeypatch.setattr(main, "SessionLocal", Session)
    monkeypatch.setattr(main, "run_shap_processing", tracked_run)
    monkeypatch.setattr(main, "ADMIN_API_TOKEN", "")
    monkeypatch.setattr(main, "ALLOW_INSECURE_ADMIN", True)
    monkeypatch.setattr(main, "_ACTIVE_JOBS", {})
    pool = ThreadPoolExecutor(max_workers=workers)
    monkeypatch.setattr(main, "PROCESSING_EXECUTOR", pool)
    main.app.dependency_overrides[get_db] = override_db

    try:
        http = TestClient(main.app)
        ids = {}
        for tag in tags:
            r = http.post("/claims", json=_eight_doc_payload(tag))
            assert r.status_code == 202
            ids[tag] = r.json()["claim_id"]
        for claim_id in ids.values():
            assert http.post(f"/admin/claims/{claim_id}/start", json={}).status_code == 202
        pool.shutdown(wait=True)  # wait for every queued job

        out = {}
        for tag, claim_id in ids.items():
            status = http.get(f"/claims/{claim_id}/status").json()
            assert status["status"] == "completed", status
            body = http.get(f"/claims/{claim_id}/results").json()
            out[tag] = body["result"]["result"]["shap_analysis"]
        return out, claim_running["peak"]
    finally:
        main.app.dependency_overrides.clear()
        engine.dispose()


def test_claims_processed_concurrently_match_sequential(tmp_path, monkeypatch):
    """MAX_CONCURRENT_JOBS > 1: claims really overlap, all complete, and each
    claim's SHAP values equal the single-worker result."""
    tags = ["A", "B", "C", "D"]
    sequential, seq_peak = _run_claims(tmp_path, monkeypatch, 1, tags)
    assert seq_peak == 1

    for _ in range(2):  # repeat to give a race a chance to show up
        concurrent, peak = _run_claims(tmp_path, monkeypatch, 3, tags)
        assert peak >= 2, "claims did not overlap; test would prove nothing"
        assert concurrent == sequential
