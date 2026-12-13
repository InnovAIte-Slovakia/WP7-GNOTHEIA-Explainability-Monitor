# Generated/modified by AI OpenCode, used model google/gemini-4-neon
"""
Explainability Monitor API - FastAPI server for claim SHAP processing.

Workflow:
  1. Frontend submits a claim (claim + documents + rules) -> status ``initial``.
     No analysis is started at submission time.
  2. An admin explicitly starts the SHAP workflow for the claim.
  3. Status can be polled from the admin panel and the frontend UI.
  4. SHAP results are fetched from a dedicated results endpoint.


"""
import json
import os
import secrets
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Dict, Optional

import structlog
import uvicorn
from fastapi import (
    BackgroundTasks,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Query,
)
from fastapi.responses import JSONResponse, Response
from dotenv import load_dotenv
from sqlalchemy import func
from sqlalchemy.orm import Session, load_only

# Load environment variables
load_dotenv(os.getenv("PYTHON_ENV", ".env"))

# Import database and exceptions
from db import (
    get_db,
    create_tables,
    SessionLocal,
    ClaimJob,
    ClaimDocument,
    PolycontextResult,
    STATUS_INITIAL,
    STATUS_IN_PROGRESS,
    STATUS_COMPLETED,
    STATUS_ERROR,
    STATUSES,
    utcnow,
)
from exceptions import (
    PolycontextValidationError,
    ProcessingError,
)

# Configure logging
logger = structlog.get_logger(__name__).bind(component="explainability-monitor")

# Configuration from environment
REQUEST_TIMEOUT_SECONDS = int(os.getenv("REQUEST_TIMEOUT_SECONDS", str(3600)))
MAX_REQUEST_BYTES = int(os.getenv("MAX_REQUEST_BYTES", str(100 * 1024 * 1024)))
MAX_CONCURRENT_JOBS = max(1, int(os.getenv("MAX_CONCURRENT_JOBS", "1")))
UVICORN_HOST = os.getenv("UVICORN_HOST", "0.0.0.0")
UVICORN_PORT = int(os.getenv("UVICORN_PORT", 8000))
ADMIN_API_TOKEN = os.getenv("ADMIN_API_TOKEN", "").strip()
ALLOW_INSECURE_ADMIN = os.getenv("ALLOW_INSECURE_ADMIN", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
APP_VERSION = "1.1.2"

ALLOWED_RULE_STATUSES = {"PASSED", "FAILED", "UNRESOLVABLE"}

# Orphaned-job recovery: a claim left ``in_progress`` by a crash or restart
# would otherwise be stuck forever (start returns 409). Assumes a single
# service instance per database; disable if several instances share one DB.
RECOVER_STALE_CLAIMS = os.getenv("RECOVER_STALE_CLAIMS", "true").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}

PROCESSING_EXECUTOR = ThreadPoolExecutor(
    max_workers=MAX_CONCURRENT_JOBS,
    thread_name_prefix="claim-worker",
)

# claim_id -> Future for jobs that are queued or running in this process.
_ACTIVE_JOBS: Dict[str, Future] = {}
_ACTIVE_JOBS_LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize database on startup and clean up the worker pool on shutdown."""
    try:
        logger.info("application_startup", version=APP_VERSION)
        create_tables()
        logger.info("database_tables_created")
        if RECOVER_STALE_CLAIMS:
            recover_stale_claims()
        yield
    finally:
        _shutdown_workers()
        logger.info("application_shutdown")


# FastAPI application
app = FastAPI(
    title="GNOTHEIA Explainability Monitor API",
    description=(
        "Claim-centric API for SHAP analysis. Claims are submitted with status "
        "'initial'; an admin must explicitly start the SHAP workflow."
    ),
    version=APP_VERSION,
    lifespan=lifespan,
)


class BodySizeLimitMiddleware:
    """ASGI middleware enforcing a request-body limit, including chunked bodies."""

    def __init__(self, app, max_bytes: int):
        self.app = app
        self.max_bytes = max_bytes

    async def _send_error(self, send, status: int, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
            ],
        })
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("method") not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return

        headers = {
            key.decode("latin-1").lower(): value.decode("latin-1")
            for key, value in scope.get("headers", [])
        }
        content_length = headers.get("content-length")
        if content_length is not None:
            try:
                too_large = int(content_length) > self.max_bytes
            except ValueError:
                await self._send_error(send, 400, "Invalid Content-Length")
                return
            if too_large:
                await self._send_error(send, 413, "Request body too large")
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            if message["type"] != "http.request":
                continue
            body.extend(message.get("body", b""))
            if len(body) > self.max_bytes:
                await self._send_error(send, 413, "Request body too large")
                return
            if not message.get("more_body", False):
                break

        replayed = False

        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {
                    "type": "http.request",
                    "body": bytes(body),
                    "more_body": False,
                }
            return {"type": "http.disconnect"}

        await self.app(scope, replay_receive, send)


app.add_middleware(BodySizeLimitMiddleware, max_bytes=MAX_REQUEST_BYTES)


@app.get("/metrics", include_in_schema=False)
def metrics():
    """Prometheus metrics exposition endpoint."""
    try:
        from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
        import shap_telemetry
    except ImportError:
        return Response(status_code=503, content="Metrics unavailable")

    registry = shap_telemetry.REGISTRY
    if registry is None:
        return Response(status_code=503, content="Metrics unavailable")
    return Response(content=generate_latest(registry), media_type=CONTENT_TYPE_LATEST)


# ============================================================================
# Validation
# ============================================================================

def validate_polycontext(polycontext: dict) -> None:
    """
    Validate that the submitted payload is a non-empty JSON object of bounded size.

    Args:
        polycontext: The claim / polycontext payload

    Raises:
        PolycontextValidationError: If validation fails
    """
    if not isinstance(polycontext, dict):
        raise PolycontextValidationError(
            "Invalid polycontext: must be a JSON object",
            detail="Expected JSON object, got " + type(polycontext).__name__,
        )

    if not polycontext:
        raise PolycontextValidationError(
            "Invalid polycontext: empty object",
            detail="Polycontext cannot be empty",
        )

    polycontext_json = json.dumps(polycontext)
    if len(polycontext_json) > 100 * 1024 * 1024:
        raise PolycontextValidationError(
            "Polycontext too large",
            detail="Polycontext exceeds 100MB size limit",
        )


def validate_claim_submission(payload: dict) -> None:
    """
    Validate a claim submission before it is stored with status ``initial``.

    A valid submission needs claim metadata, at least one document and at least
    one rule with an SME verdict. Documents are the SHAP features.

    Args:
        payload: Claim payload containing claim, contextDocuments and rules

    Raises:
        PolycontextValidationError: If validation fails
    """
    validate_polycontext(payload)

    claim = payload.get("claim")
    if not isinstance(claim, dict) or not claim:
        raise PolycontextValidationError(
            "Invalid claim",
            detail="'claim' must be a non-empty object",
        )
    if not claim.get("claimId"):
        raise PolycontextValidationError(
            "Invalid claim",
            detail="'claim.claimId' is required",
        )

    documents = payload.get("contextDocuments")
    if not isinstance(documents, list) or not documents:
        raise PolycontextValidationError(
            "Invalid documents",
            detail="'contextDocuments' must be a non-empty array",
        )

    seen_document_ids = set()
    for index, doc in enumerate(documents):
        if not isinstance(doc, dict):
            raise PolycontextValidationError(
                "Invalid document",
                detail=f"contextDocuments[{index}] must be an object",
            )
        document_id = doc.get("extractedDocumentId")
        if not document_id:
            raise PolycontextValidationError(
                "Invalid document",
                detail=f"contextDocuments[{index}].extractedDocumentId is required",
            )
        if str(document_id) in seen_document_ids:
            raise PolycontextValidationError(
                "Invalid document",
                detail=f"Duplicate extractedDocumentId: {document_id}",
            )
        seen_document_ids.add(str(document_id))

        content = doc.get("extractedDocumentContent")
        if not isinstance(content, str) or not content.strip():
            raise PolycontextValidationError(
                "Invalid document",
                detail=(
                    f"contextDocuments[{index}].extractedDocumentContent "
                    "must be a non-empty string"
                ),
            )

    rules = payload.get("rules")
    if not isinstance(rules, list) or not rules:
        raise PolycontextValidationError(
            "Invalid rules",
            detail="'rules' must be a non-empty array",
        )

    for index, rule in enumerate(rules):
        if not isinstance(rule, dict):
            raise PolycontextValidationError(
                "Invalid rule",
                detail=f"rules[{index}] must be an object",
            )
        if not rule.get("id"):
            raise PolycontextValidationError(
                "Invalid rule",
                detail=f"rules[{index}].id is required",
            )
        if not rule.get("rule"):
            raise PolycontextValidationError(
                "Invalid rule",
                detail=f"rules[{index}].rule is required",
            )
        if rule.get("status") not in ALLOWED_RULE_STATUSES:
            raise PolycontextValidationError(
                "Invalid rule",
                detail=(
                    f"rules[{index}].status must be one of "
                    f"{sorted(ALLOWED_RULE_STATUSES)}"
                ),
            )


# ============================================================================
# Helpers
# ============================================================================

def require_admin(
    x_admin_token: Optional[str] = Header(default=None, alias="X-Admin-Token"),
) -> None:
    """
    Guard admin-only endpoints.

    Authentication fails closed: a configured ``ADMIN_API_TOKEN`` must match the
    ``X-Admin-Token`` header. When no token is configured, admin endpoints stay
    disabled unless ``ALLOW_INSECURE_ADMIN=true`` is set explicitly for local
    development.
    """
    if ADMIN_API_TOKEN:
        if not x_admin_token or not secrets.compare_digest(
            x_admin_token, ADMIN_API_TOKEN
        ):
            raise HTTPException(
                status_code=401, detail="Invalid or missing admin token"
            )
        return

    if ALLOW_INSECURE_ADMIN:
        return

    raise HTTPException(
        status_code=503,
        detail=(
            "Admin API is disabled. Set ADMIN_API_TOKEN, or set "
            "ALLOW_INSECURE_ADMIN=true for local development."
        ),
    )


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def _rule_count(job: ClaimJob) -> int:
    try:
        return len(json.loads(job.rules or "[]"))
    except (json.JSONDecodeError, TypeError):
        return 0


def _get_job_or_404(
    db: Session, claim_id: str, for_update: bool = False
) -> ClaimJob:
    query = db.query(ClaimJob).filter(ClaimJob.id == claim_id)
    if for_update:
        query = query.with_for_update()
    job = query.first()
    if not job:
        logger.warning("claim_not_found", claim_id=claim_id)
        raise HTTPException(status_code=404, detail=f"Claim {claim_id} not found")
    return job


def _document_count(db: Session, claim_id: str) -> int:
    return (
        db.query(func.count(ClaimDocument.id))
        .filter(ClaimDocument.claim_id == claim_id)
        .scalar()
        or 0
    )


def _job_status_payload(
    job: ClaimJob,
    document_count: int,
    result_available: Optional[bool] = None,
) -> dict:
    if result_available is None:
        result_available = job.status == STATUS_COMPLETED and bool(job.response)

    payload = {
        "claim_id": job.id,
        "id": job.id,
        "external_claim_id": job.external_claim_id,
        "status": job.status,
        "document_count": document_count,
        "rule_count": _rule_count(job),
        "result_available": result_available,
        "created_at": _iso(job.created_at),
        "updated_at": _iso(job.updated_at),
        "started_at": _iso(job.started_at),
        "completed_at": _iso(job.completed_at),
    }
    if job.status == STATUS_ERROR and job.error_message:
        payload["error"] = job.error_message
    return payload


def _create_claim_job(db: Session, payload: dict) -> ClaimJob:
    """
    Persist a claim and its documents with status ``initial``.

    New ``/claims`` submissions are strictly validated before this helper runs.
    The legacy ``/polycontext`` alias stays lenient, so this helper tolerates a
    missing or malformed document/rule list and stores what it can.
    """
    claim = payload.get("claim") if isinstance(payload.get("claim"), dict) else {}
    claim_context = {
        key: value for key, value in payload.items() if key != "contextDocuments"
    }
    external_claim_id = claim.get("claimId") or payload.get("id")

    raw_documents = payload.get("contextDocuments")
    documents = raw_documents if isinstance(raw_documents, list) else []
    raw_rules = payload.get("rules")
    rules = raw_rules if isinstance(raw_rules, list) else []

    job = ClaimJob(
        id=str(uuid.uuid4()),
        external_claim_id=str(external_claim_id) if external_claim_id else None,
        status=STATUS_INITIAL,
        claim_context=json.dumps(claim_context),
        rules=json.dumps(rules),
        submitted_by=None,
    )
    db.add(job)
    db.flush()

    for position, doc in enumerate(documents):
        if not isinstance(doc, dict):
            continue
        document_id = doc.get("extractedDocumentId") or f"DOC-{position + 1}"
        content = doc.get("extractedDocumentContent")
        db.add(
            ClaimDocument(
                id=str(uuid.uuid4()),
                claim_id=job.id,
                document_id=str(document_id),
                document_type=doc.get("documentType"),
                channel=doc.get("channel"),
                content=content if isinstance(content, str) else "",
                document_metadata=json.dumps(doc),
                position=position,
            )
        )

    db.commit()
    db.refresh(job)
    return job


def build_polycontext_from_claim(job: ClaimJob) -> dict:
    """
    Reconstruct the SHAP engine input from a persisted claim job.

    Documents are restored from the ``claim_documents`` table; claim metadata
    and rules come from the JSON columns on the job.
    """
    try:
        context = json.loads(job.claim_context or "{}")
    except json.JSONDecodeError:
        context = {}

    polycontext = dict(context)
    polycontext.setdefault("id", job.external_claim_id or job.id)

    context_documents = []
    for doc in sorted(job.documents, key=lambda item: item.position or 0):
        try:
            raw = json.loads(doc.document_metadata) if doc.document_metadata else {}
        except json.JSONDecodeError:
            raw = {}
        raw.setdefault("extractedDocumentId", doc.document_id)
        raw.setdefault("extractedDocumentContent", doc.content)
        raw.setdefault("documentType", doc.document_type or "unknown")
        raw.setdefault("channel", doc.channel or "")
        context_documents.append(raw)

    polycontext["contextDocuments"] = context_documents
    try:
        polycontext["rules"] = json.loads(job.rules or "[]")
    except json.JSONDecodeError:
        polycontext["rules"] = []

    return polycontext


# ============================================================================
# Claim endpoints (frontend UI + admin panel)
# ============================================================================

@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return JSONResponse(
        content={"status": "running", "service": "explainability-monitor"}
    )


@app.post(
    "/claims",
    status_code=202,
    tags=["claims"],
    responses={
        202: {"description": "Claim stored with status initial; analysis not started"},
        400: {"description": "Invalid claim payload"},
        500: {"description": "Internal server error"},
    },
)
async def submit_claim(payload: dict, db: Session = Depends(get_db)):
    """
    Store a claim for manual SHAP analysis.

    The claim and its documents are persisted with status ``initial``. No SHAP
    workflow is started here; an admin must call
    ``POST /admin/claims/{claim_id}/start``.
    """
    try:
        validate_claim_submission(payload)
        job = _create_claim_job(db, payload)

        logger.info(
            "claim_submitted",
            claim_id=job.id,
            external_claim_id=job.external_claim_id,
            documents=len(payload.get("contextDocuments", [])),
            rules=len(payload.get("rules", [])),
        )

        return JSONResponse(
            status_code=202,
            content={
                "claim_id": job.id,
                "id": job.id,
                "external_claim_id": job.external_claim_id,
                "status": job.status,
                "status_url": f"/claims/{job.id}/status",
                "results_url": f"/claims/{job.id}/results",
                "start_url": f"/admin/claims/{job.id}/start",
                "created_at": _iso(job.created_at),
            },
        )

    except PolycontextValidationError as e:
        logger.warning("claim_validation_failed", error=e.detail)
        raise HTTPException(status_code=e.http_status, detail=e.detail)
    except Exception as e:
        db.rollback()
        logger.error("claim_creation_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get("/claims", tags=["claims"])
@app.get("/admin/claims", tags=["admin"], include_in_schema=False)
async def list_claims(
    status: Optional[str] = Query(default=None, description="Filter by status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    _admin: None = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """List claims for the admin panel, newest first."""
    if status is not None and status not in STATUSES:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown status '{status}'. Allowed: {sorted(STATUSES)}",
        )

    base_query = db.query(ClaimJob)
    if status is not None:
        base_query = base_query.filter(ClaimJob.status == status)

    total = base_query.count()

    # Load summary columns only: full SHAP responses and claim contexts can be
    # large and are not needed by the admin list.
    rows = (
        base_query.options(
            load_only(
                ClaimJob.id,
                ClaimJob.external_claim_id,
                ClaimJob.status,
                ClaimJob.rules,
                ClaimJob.error_message,
                ClaimJob.created_at,
                ClaimJob.updated_at,
                ClaimJob.started_at,
                ClaimJob.completed_at,
            )
        )
        .add_columns(ClaimJob.response.isnot(None).label("result_available"))
        .order_by(ClaimJob.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )

    jobs = [row[0] for row in rows]
    availability = {row[0].id: bool(row[1]) for row in rows}

    counts = {}
    job_ids = [job.id for job in jobs]
    if job_ids:
        document_rows = (
            db.query(ClaimDocument.claim_id, func.count(ClaimDocument.id))
            .filter(ClaimDocument.claim_id.in_(job_ids))
            .group_by(ClaimDocument.claim_id)
            .all()
        )
        counts = {claim_id: count for claim_id, count in document_rows}

    return JSONResponse(
        content={
            "total": total,
            "limit": limit,
            "offset": offset,
            "claims": [
                _job_status_payload(
                    job,
                    counts.get(job.id, 0),
                    availability.get(job.id, False),
                )
                for job in jobs
            ],
        }
    )


@app.get(
    "/claims/{claim_id}/status",
    tags=["claims"],
    responses={
        200: {"description": "Claim status"},
        404: {"description": "Claim not found"},
    },
)
async def get_claim_status(claim_id: str, db: Session = Depends(get_db)):
    """
    Get claim status for the admin panel and the frontend UI.

    Returns lifecycle timestamps, document/rule counts and the error message
    when processing failed. SHAP results are served by the results endpoint.
    """
    job = _get_job_or_404(db, claim_id)
    document_count = _document_count(db, claim_id)
    return JSONResponse(content=_job_status_payload(job, document_count))


@app.get(
    "/claims/{claim_id}/results",
    tags=["claims"],
    responses={
        200: {"description": "SHAP results"},
        404: {"description": "Claim not found"},
        409: {"description": "Results not available yet or processing failed"},
    },
)
async def get_claim_results(claim_id: str, db: Session = Depends(get_db)):
    """
    Get SHAP results for a completed claim.

    While the claim is still initial or in progress, or when processing failed,
    the endpoint returns 409 with the current status.
    """
    job = _get_job_or_404(db, claim_id)

    if job.status != STATUS_COMPLETED:
        raise HTTPException(
            status_code=409,
            detail={
                "claim_id": job.id,
                "status": job.status,
                "error": job.error_message,
                "message": "SHAP results are not available",
            },
        )

    if not job.response:
        logger.error("claim_completed_without_result", claim_id=claim_id)
        raise HTTPException(
            status_code=500, detail="Completed claim has no stored result"
        )

    try:
        result = json.loads(job.response)
    except json.JSONDecodeError:
        result = job.response

    return JSONResponse(
        content={
            "claim_id": job.id,
            "external_claim_id": job.external_claim_id,
            "status": job.status,
            "completed_at": _iso(job.completed_at),
            "result": result,
        }
    )


@app.post(
    "/admin/claims/{claim_id}/start",
    status_code=202,
    tags=["admin"],
    responses={
        202: {"description": "SHAP workflow started"},
        401: {"description": "Invalid or missing admin token"},
        404: {"description": "Claim not found"},
        409: {"description": "Claim already in progress or completed"},
        503: {"description": "Admin API disabled (no token and insecure mode off)"},
    },
)
@app.post(
    "/admin/polycontext/{claim_id}/start",
    status_code=202,
    tags=["admin"],
    include_in_schema=False,
)
async def start_claim_workflow(
    claim_id: str,
    background_tasks: BackgroundTasks,
    x_admin_user: Optional[str] = Header(default=None, alias="X-Admin-User"),
    _admin: None = Depends(require_admin),
    db: Session = Depends(get_db),
):
    """
    Manually start the SHAP workflow for a claim.

    This is the only way to run SHAP analysis. Claims in ``initial`` or
    ``error`` state can be started; in-progress or completed claims are
    rejected with 409.
    """
    job = _get_job_or_404(db, claim_id, for_update=True)

    if job.status == STATUS_IN_PROGRESS:
        raise HTTPException(
            status_code=409, detail=f"Claim {claim_id} is already in progress"
        )
    if job.status == STATUS_COMPLETED:
        raise HTTPException(
            status_code=409, detail=f"Claim {claim_id} is already completed"
        )

    previous_status = job.status
    job.status = STATUS_IN_PROGRESS
    job.started_at = utcnow()
    job.completed_at = None
    job.error_message = None
    job.response = None
    job.started_by = (x_admin_user or "admin").strip()[:128] or "admin"
    job.updated_at = utcnow()
    db.commit()

    background_tasks.add_task(process_claim_async, claim_id=claim_id)

    logger.info(
        "claim_workflow_started",
        claim_id=claim_id,
        previous_status=previous_status,
        status=STATUS_IN_PROGRESS,
    )

    return JSONResponse(
        status_code=202,
        content={
            "claim_id": job.id,
            "status": job.status,
            "status_url": f"/claims/{job.id}/status",
            "results_url": f"/claims/{job.id}/results",
            "started_at": _iso(job.started_at),
        },
    )


# ============================================================================
# Legacy /polycontext compatibility endpoints
# ============================================================================

@app.post(
    "/polycontext",
    status_code=202,
    tags=["legacy"],
    responses={
        202: {"description": "Polycontext stored with status initial; analysis not started"},
        400: {"description": "Invalid polycontext input"},
        500: {"description": "Internal server error"},
    },
)
async def create_polycontext_job(payload: dict, db: Session = Depends(get_db)):
    """
    Compatibility alias for ``POST /claims``.

    Accepts the legacy payload shape (any non-empty JSON object) and stores it
    as a claim with status ``initial``. Processing is no longer started
    automatically; call the admin start endpoint.
    """
    try:
        validate_polycontext(payload)
        job = _create_claim_job(db, payload)

        logger.info(
            "polycontext_submitted",
            job_id=job.id,
            external_claim_id=job.external_claim_id,
            documents=len(job.documents),
            rules=_rule_count(job),
        )

        return JSONResponse(
            status_code=202,
            content={
                "job_id": job.id,
                "claim_id": job.id,
                "external_claim_id": job.external_claim_id,
                "status": job.status,
                "status_url": f"/polycontext/{job.id}",
                "results_url": f"/claims/{job.id}/results",
                "start_url": f"/admin/polycontext/{job.id}/start",
                "created_at": _iso(job.created_at),
            },
        )

    except PolycontextValidationError as e:
        logger.warning("polycontext_validation_failed", error=e.detail)
        raise HTTPException(status_code=e.http_status, detail=e.detail)
    except Exception as e:
        db.rollback()
        logger.error("polycontext_creation_failed", error=str(e), exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@app.get(
    "/polycontext/{job_id}",
    tags=["legacy"],
    responses={
        200: {"description": "Job status retrieved"},
        404: {"description": "Job not found"},
    },
)
async def get_polycontext_status(job_id: str, db: Session = Depends(get_db)):
    """
    Compatibility status endpoint for ``POST /polycontext``.

    Resolves claim jobs first, then falls back to rows stored by older releases
    in ``polycontext_results`` so pre-upgrade job IDs stay reachable. Includes
    the stored result when completed, mirroring the earlier API contract.
    """
    job = db.query(ClaimJob).filter(ClaimJob.id == job_id).first()
    if job:
        document_count = _document_count(db, job_id)
        response_data = _job_status_payload(job, document_count)
        response_data["job_id"] = job.id
        response_data["status_url"] = f"/polycontext/{job.id}"
        response_data["results_url"] = f"/claims/{job.id}/results"
        response_data["start_url"] = f"/admin/polycontext/{job.id}/start"

        if job.status == STATUS_COMPLETED and job.response:
            try:
                response_data["result"] = json.loads(job.response)
            except json.JSONDecodeError:
                response_data["result"] = job.response

        return JSONResponse(content=response_data)

    legacy = (
        db.query(PolycontextResult)
        .filter(PolycontextResult.id == job_id)
        .first()
    )
    if not legacy:
        logger.warning("polycontext_not_found", job_id=job_id)
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")

    try:
        legacy_polycontext = json.loads(legacy.polycontext or "{}")
    except json.JSONDecodeError:
        legacy_polycontext = {}

    legacy_documents = legacy_polycontext.get("contextDocuments")
    legacy_rules = legacy_polycontext.get("rules")
    response_data = {
        "job_id": legacy.id,
        "status": legacy.status,
        "document_count": (
            len(legacy_documents) if isinstance(legacy_documents, list) else 0
        ),
        "rule_count": len(legacy_rules) if isinstance(legacy_rules, list) else 0,
        "result_available": (
            legacy.status == STATUS_COMPLETED and bool(legacy.response)
        ),
        "created_at": _iso(legacy.created_at),
        "updated_at": _iso(legacy.updated_at),
        "started_at": None,
        "completed_at": None,
        "status_url": f"/polycontext/{legacy.id}",
    }

    if legacy.status == STATUS_COMPLETED and legacy.response:
        try:
            response_data["result"] = json.loads(legacy.response)
        except json.JSONDecodeError:
            response_data["result"] = legacy.response
    if legacy.status == STATUS_ERROR and legacy.error_message:
        response_data["error"] = legacy.error_message

    return JSONResponse(content=response_data)


# ============================================================================
# Background Processing
# ============================================================================

def _mark_claim_error(
    db: Session, job: Optional[ClaimJob], message: str
) -> None:
    if job is None:
        return
    try:
        job.status = STATUS_ERROR
        job.error_message = message
        job.completed_at = utcnow()
        job.updated_at = utcnow()
        db.commit()
    except Exception:
        db.rollback()
        logger.error(
            "claim_error_state_update_failed",
            claim_id=getattr(job, "id", None),
            exc_info=True,
        )


def recover_stale_claims() -> int:
    """Mark claims left ``in_progress`` by a previous process as ``error``.

    Returns the number of recovered claims. Failures are logged, never raised,
    so a recovery problem cannot prevent the service from starting.
    """
    db = None
    try:
        db = SessionLocal()
        stale = db.query(ClaimJob).filter(ClaimJob.status == STATUS_IN_PROGRESS).all()
        for job in stale:
            job.status = STATUS_ERROR
            job.error_message = (
                "Processing was interrupted by a service restart; start the claim again."
            )
            job.completed_at = utcnow()
            job.updated_at = utcnow()
        db.commit()
        if stale:
            logger.warning("stale_claims_recovered", count=len(stale))
        return len(stale)
    except Exception:
        if db is not None:
            db.rollback()
        logger.error("stale_claim_recovery_failed", exc_info=True)
        return 0
    finally:
        if db is not None:
            db.close()


SHUTDOWN_QUEUED_MESSAGE = (
    "Service shut down before processing started; start the claim again."
)
SHUTDOWN_RUNNING_MESSAGE = (
    "Processing was interrupted by a service shutdown; start the claim again."
)


def _shutdown_workers() -> None:
    """Stop the worker pool and mark every unfinished claim as ``error``.

    Claims still tracked in ``_ACTIVE_JOBS`` are either queued (their future was
    cancelled and will never run) or running. Running jobs cannot be waited for:
    uvicorn re-raises SIGTERM with the default handler once the lifespan hook
    returns, which ends the process immediately, worker threads included. So the
    status is corrected here, while the process is still alive.

    The update is conditional on ``status == in_progress`` and atomic, so a job
    that completes at the same moment keeps its ``completed`` result. A hard
    kill (SIGKILL, out-of-memory) cannot run this hook and is repaired by
    ``recover_stale_claims`` on the next start.
    """
    PROCESSING_EXECUTOR.shutdown(wait=False, cancel_futures=True)
    with _ACTIVE_JOBS_LOCK:
        pending = list(_ACTIVE_JOBS.items())
    if not pending:
        return

    queued = [cid for cid, future in pending if future.cancelled()]
    running = [cid for cid, future in pending if not future.cancelled()]

    db = None
    try:
        db = SessionLocal()
        now = utcnow()
        counts = {}
        for label, ids, message in (
            ("queued", queued, SHUTDOWN_QUEUED_MESSAGE),
            ("running", running, SHUTDOWN_RUNNING_MESSAGE),
        ):
            if not ids:
                continue
            counts[label] = (
                db.query(ClaimJob)
                .filter(ClaimJob.id.in_(ids), ClaimJob.status == STATUS_IN_PROGRESS)
                .update(
                    {
                        ClaimJob.status: STATUS_ERROR,
                        ClaimJob.error_message: message,
                        ClaimJob.completed_at: now,
                        ClaimJob.updated_at: now,
                    },
                    synchronize_session=False,
                )
            )
        db.commit()
        logger.warning(
            "unfinished_claims_marked_on_shutdown",
            queued=counts.get("queued", 0),
            running=counts.get("running", 0),
        )
    except Exception:
        if db is not None:
            db.rollback()
        logger.error("shutdown_claim_update_failed", exc_info=True)
    finally:
        if db is not None:
            db.close()


def process_claim_async(claim_id: str) -> None:
    """Submit a claim analysis to the bounded background worker pool."""
    future = PROCESSING_EXECUTOR.submit(_process_claim_job, claim_id)
    with _ACTIVE_JOBS_LOCK:
        _ACTIVE_JOBS[claim_id] = future

    def _forget(done: Future, claim_id: str = claim_id) -> None:
        # Keep cancelled futures so shutdown can mark them; drop finished ones.
        if not done.cancelled():
            with _ACTIVE_JOBS_LOCK:
                if _ACTIVE_JOBS.get(claim_id) is done:
                    del _ACTIVE_JOBS[claim_id]

    future.add_done_callback(_forget)


def _process_claim_job(claim_id: str) -> None:
    """
    Worker that runs SHAP analysis for one claim.

    The admin start endpoint has already moved the claim to ``in_progress``.
    This worker reconstructs the polycontext from the database, runs the SHAP
    pipeline and stores the result (or the error) back on the claim.
    """
    db = None
    start_time = utcnow()
    job: Optional[ClaimJob] = None

    try:
        db = SessionLocal()
        job = db.query(ClaimJob).filter(ClaimJob.id == claim_id).first()

        if not job:
            logger.error("claim_processing_failed_not_found", claim_id=claim_id)
            return

        if job.status != STATUS_IN_PROGRESS:
            logger.warning(
                "claim_processing_skipped_not_in_progress",
                claim_id=claim_id,
                status=job.status,
            )
            return

        logger.info(
            "claim_processing_started",
            claim_id=claim_id,
            external_claim_id=job.external_claim_id,
        )

        polycontext = build_polycontext_from_claim(job)
        processing_result = run_shap_processing(claim_id, polycontext)

        job.status = STATUS_COMPLETED
        job.error_message = None
        job.response = json.dumps(processing_result)
        job.completed_at = utcnow()
        job.updated_at = utcnow()
        db.commit()

        elapsed_seconds = (utcnow() - start_time).total_seconds()
        logger.info(
            "claim_processing_completed",
            claim_id=claim_id,
            status=STATUS_COMPLETED,
            duration_seconds=elapsed_seconds,
        )

    except Exception as e:
        if db is not None:
            _mark_claim_error(db, job, "Processing failed; see server logs.")
        elapsed_seconds = (utcnow() - start_time).total_seconds()
        logger.error(
            "claim_processing_failed",
            claim_id=claim_id,
            error=str(e),
            duration_seconds=elapsed_seconds,
            exc_info=True,
        )
    finally:
        if db is not None:
            db.close()


def run_shap_processing(job_id: str, polycontext: dict) -> dict:
    """
    Run SHAP analysis on the polycontext.

    Delegates to the real pipeline in shap_matrix_analysis.py
    (extract_polycontext -> analyse_rule -> serialize_results).

    Args:
        job_id: The claim job ID
        polycontext: The reconstructed polycontext object

    Returns:
        Processing result dictionary (JSON-safe)
    """
    logger.info("shap_processing_started", job_id=job_id)

    try:
        from shap_matrix_analysis import run_shap_analysis

        analysis_result = run_shap_analysis(
            polycontext,
            deadline=time.monotonic() + REQUEST_TIMEOUT_SECONDS,
        )

        result = {
            "job_id": job_id,
            "processing_type": "shap_analysis",
            "status": "completed",
            "timestamp": utcnow().isoformat(),
            "summary": {
                "documents_analyzed": len(polycontext.get("contextDocuments", [])),
                "rules_evaluated": len(polycontext.get("rules", [])),
            },
            "result": analysis_result,
        }

        logger.info(
            "shap_processing_completed",
            job_id=job_id,
            documents_analyzed=result["summary"]["documents_analyzed"],
            rules_evaluated=result["summary"]["rules_evaluated"],
        )

        return result

    except Exception as e:
        logger.error(
            "shap_processing_failed",
            job_id=job_id,
            error=str(e),
            exc_info=True,
        )
        raise ProcessingError(
            "SHAP processing failed", detail="SHAP processing failed; see server logs."
        )


# ============================================================================
# Main Entry Point
# ============================================================================

if __name__ == "__main__":
    logger.info(
        "service_startup",
        host=UVICORN_HOST,
        port=UVICORN_PORT,
        request_timeout_seconds=REQUEST_TIMEOUT_SECONDS,
    )

    uvicorn.run(
        app,
        host=UVICORN_HOST,
        port=UVICORN_PORT,
        log_config=None,
    )

    logger.info("service_shutdown")
