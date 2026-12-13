# 
"""Core SHAP pipeline tests (T01–T09)."""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "input-datasets" / "polycontext-test-001.json"


def test_repo_config_values():
    from shap_matrix_analysis import load_shap_config

    cfg = load_shap_config(str(ROOT / "shap_config.yaml"))
    assert cfg["monte_carlo_threshold"] == 5
    assert cfg["monte_carlo_combinations"] == 1000
    assert cfg["monte_carlo_rounds"] == 2
    assert cfg["max_workers"] == 8


def test_missing_config_uses_defaults(tmp_path):
    from shap_matrix_analysis import load_shap_config

    cfg = load_shap_config(str(tmp_path / "nope.yaml"))
    assert cfg["monte_carlo_threshold"] == 5
    assert cfg["monte_carlo_combinations"] == 1000
    assert cfg["save_documents_generate_html"] is False


def test_three_tier_thresholds():
    import shap_matrix_analysis as s

    assert s.MONTE_CARLO_THRESHOLD == 5
    assert s.MONTE_CARLO_COMBINATIONS == 1000
    assert s.MONTE_CARLO_ROUNDS == 2
    # EXACT for <=5 docs: 2^5 = 32 coalitions
    assert 2 ** s.MONTE_CARLO_THRESHOLD == 32


def test_context_from_mask_selects_documents():
    from shap_matrix_analysis import build_context_from_mask

    docs = [
        {"id": "DOC-1", "type": "photo", "content": "alpha"},
        {"id": "DOC-2", "type": "report", "content": "beta"},
        {"id": "DOC-3", "type": "policy", "content": "gamma"},
    ]
    ctx = build_context_from_mask(docs, [1, 0, 1])
    assert "DOC-1" in ctx and "DOC-3" in ctx
    assert "DOC-2" not in ctx
    assert "alpha" in ctx and "gamma" in ctx
    assert "---" in ctx


def test_context_from_empty_mask():
    from shap_matrix_analysis import build_context_from_mask

    docs = [{"id": "D", "type": "t", "content": "x"}]
    assert build_context_from_mask(docs, [0]) == ""


def test_extract_sample_polycontext():
    from shap_matrix_analysis import extract_polycontext

    data = json.loads(SAMPLE.read_text(encoding="utf-8"))
    documents, rules, claim_metadata = extract_polycontext(data)
    assert len(documents) == 7
    assert len(rules) == 49
    assert "Claim ID" in claim_metadata
    assert documents[0]["id"] and documents[0]["content"]
    assert rules[0]["id"] and rules[0]["status"] in {"PASSED", "FAILED", "UNRESOLVABLE"}


def test_load_polycontext_matches_extract():
    from shap_matrix_analysis import extract_polycontext, load_polycontext

    docs, rules, meta = load_polycontext(str(SAMPLE))
    data = json.loads(SAMPLE.read_text(encoding="utf-8"))
    exp_docs, exp_rules, exp_meta = extract_polycontext(data)
    assert len(docs) == len(exp_docs) == 7
    assert [r["id"] for r in rules] == [r["id"] for r in exp_rules]
    assert meta == exp_meta


def test_serialize_shap_values():
    from shap_matrix_analysis import serialize_shap_values

    results = [
        {
            "rule_id": "R1",
            "rule_text": "Rule text",
            "rule_status": "PASSED",
            "doc_ids": ["D1", "D2"],
            "shap_values": [0.25, -0.5],
        }
    ]
    out = serialize_shap_values(results, polycontext_id="PC-1", seed=42, timestamp="20260101_000000")
    assert out["polycontext_id"] == "PC-1"
    assert out["seed"] == 42
    entry = out["shap_analysis"][0]
    assert entry["rule_id"] == "R1"
    assert entry["shap_values"] == [{"D1": 0.25}, {"D2": -0.5}]


def test_confidence_empty_context_is_neutral():
    from shap_matrix_analysis import get_confidence_score

    # Empty context returns 0.5 before any LLM/API call (pool deliberately None).
    assert get_confidence_score("rule", "PASSED", "", None) == 0.5


def test_safe_filename_component_avoids_collisions():
    from shap_matrix_analysis import _safe_filename_component

    first = _safe_filename_component("DOC/1")
    second = _safe_filename_component("DOC:1")
    assert first != second
    assert "/" not in first and ":" not in first
    assert "/" not in second and ":" not in second


def test_expired_deadline_aborts_confidence_call():
    import time

    from shap_matrix_analysis import get_confidence_score

    with pytest.raises(TimeoutError):
        get_confidence_score(
            "rule", "PASSED", "document", None,
            deadline=time.monotonic() - 1,
        )


def _docs(n):
    return [
        {"id": f"D{i}", "type": "t", "content": f"doc {i}", "channel": "c"}
        for i in range(n)
    ]


def test_rng_lock_released_during_llm_batch(monkeypatch):
    """The global RNG lock must not be held while coalitions hit the LLM."""
    import shap_matrix_analysis as sma

    observed = []

    def fake_score(rule_text, status, ctx, pool, meta="", deadline=None):
        observed.append(sma.SHAP_RNG_LOCK.locked())
        return 0.5 + 0.1 * ctx.count("doc")

    monkeypatch.setattr(sma, "get_confidence_score", fake_score)
    out = sma.analyse_rule(
        {"id": "R1", "rule": "x", "status": "PASSED"}, _docs(3), None, ""
    )
    assert len(out["shap_values"]) == 3
    # 2 single-row probes (background, f(x)) keep the lock so seeding stays
    # deterministic; the 2^3-2 = 6 coalition calls must run without it.
    assert observed.count(False) == 6
    assert observed.count(True) == 2
    assert not sma.SHAP_RNG_LOCK.locked()


def test_deadline_aborts_rule_instead_of_neutral_score(monkeypatch):
    import shap_matrix_analysis as sma

    def expired(*args, **kwargs):
        raise TimeoutError("deadline")

    monkeypatch.setattr(sma, "get_confidence_score", expired)
    with pytest.raises(TimeoutError):
        sma.analyse_rule(
            {"id": "R1", "rule": "x", "status": "PASSED"}, _docs(3), None, ""
        )
    assert not sma.SHAP_RNG_LOCK.locked()


def test_retry_backoff_does_not_cross_deadline(monkeypatch):
    import time

    import shap_matrix_analysis as sma

    class FailingClient:
        class chat:
            class completions:
                @staticmethod
                def create(**kwargs):
                    raise ConnectionError("boom")

    class Pool:
        def next_client(self):
            return FailingClient()

    slept = []
    monkeypatch.setattr(sma.time, "sleep", lambda s: slept.append(s))
    monkeypatch.setattr(sma, "REQUEST_DELAY", 0)
    monkeypatch.setattr(sma, "INITIAL_RETRY_DELAY", 5.0)
    with pytest.raises(TimeoutError):
        sma.get_confidence_score(
            "rule", "PASSED", "document", Pool(),
            deadline=time.monotonic() + 1.0,
        )
    assert [s for s in slept if s > 0] == []


def _deterministic_score(rule_text, ctx):
    import zlib

    return (zlib.crc32(f"{rule_text}|{ctx}".encode()) % 1000) / 1000.0


def test_concurrent_rules_are_deterministic_and_overlap(monkeypatch):
    """Concurrent jobs (MAX_CONCURRENT_JOBS > 1) must not corrupt seeded
    sampling, and their LLM phases must really run in parallel."""
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np

    import shap_matrix_analysis as sma

    # rule_text -> number of its calls currently in flight
    state = {"inflight": {}, "peak_rules": 0}
    guard = threading.Lock()

    def fake_score(rule_text, status, ctx, pool, meta="", deadline=None):
        with guard:
            state["inflight"][rule_text] = state["inflight"].get(rule_text, 0) + 1
            live = sum(1 for n in state["inflight"].values() if n > 0)
            state["peak_rules"] = max(state["peak_rules"], live)
        time.sleep(0.005)  # yield so jobs interleave like real network I/O
        with guard:
            state["inflight"][rule_text] -= 1
        return _deterministic_score(rule_text, ctx)

    monkeypatch.setattr(sma, "get_confidence_score", fake_score)

    # 8 documents > monte_carlo_threshold (5): sampled mode uses NumPy's global RNG.
    docs = _docs(8)
    rules = [
        {"id": f"R{i}", "rule": f"rule-{i}", "status": "PASSED"} for i in range(4)
    ]

    def run(rule):
        return sma.analyse_rule(rule, docs, None, "")["shap_values"]

    baseline = [run(r) for r in rules]  # sequential reference
    np.random.seed(999)  # perturb global RNG: results must not depend on it
    state["peak_rules"] = 0  # measure overlap only for the concurrent phase

    for _ in range(3):  # repeat to give a race a chance to show up
        with ThreadPoolExecutor(max_workers=len(rules)) as pool:
            concurrent = list(pool.map(run, rules))
        for expected, got in zip(baseline, concurrent):
            np.testing.assert_array_equal(expected, got)

    assert not sma.SHAP_RNG_LOCK.locked()
    # LLM calls of different rules were genuinely in flight at the same time.
    assert state["peak_rules"] >= 2


def test_key_pool_builds_without_importing_httpx_directly(monkeypatch):
    """The pool must not depend on a direct `httpx` import: which HTTP client
    package openai pulls in (httpx or httpx2) changes between releases."""
    import sys

    import shap_matrix_analysis as sma

    monkeypatch.setitem(sys.modules, "httpx", None)  # `import httpx` -> ImportError
    pool = sma.RoundRobinKeyPool(["k1", "k2"], "http://localhost:1/v1")
    assert pool.next_client() is not pool.next_client()
    timeout = pool._clients[0].timeout
    assert timeout.read == sma.API_TIMEOUT_READ
    assert timeout.connect == sma.API_TIMEOUT_CONNECT
