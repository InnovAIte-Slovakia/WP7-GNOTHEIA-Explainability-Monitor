"""
Database module for claim SHAP processing results.


"""
import os
from datetime import datetime, timezone
from dotenv import load_dotenv
from sqlalchemy import (
    create_engine,
    Column,
    String,
    Integer,
    Text,
    DateTime,
    ForeignKey,
)
from sqlalchemy.orm import declarative_base, sessionmaker, relationship

# Allow standalone imports (for example, `from db import create_tables`) to
# pick up DATABASE_URL from the same .env file used by main.py.
load_dotenv(os.getenv("PYTHON_ENV", ".env"))

# Get database URL from environment. Production must set DATABASE_URL explicitly.
DATABASE_URL = os.getenv("DATABASE_URL", "").strip()
ALLOW_SQLITE_FALLBACK = os.getenv("ALLOW_SQLITE_FALLBACK", "false").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
if not DATABASE_URL:
    if not ALLOW_SQLITE_FALLBACK:
        raise RuntimeError(
            "DATABASE_URL is not set. Configure a database DSN, or set "
            "ALLOW_SQLITE_FALLBACK=true for local development."
        )
    DATABASE_URL = "sqlite:///./explainability_monitor.db"

engine_kwargs = {"echo": False, "pool_pre_ping": True}
if DATABASE_URL.startswith("sqlite"):
    engine_kwargs["connect_args"] = {"check_same_thread": False}

# Create SQLAlchemy engine
engine = create_engine(DATABASE_URL, **engine_kwargs)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Create base for declarative models
Base = declarative_base()


def utcnow() -> datetime:
    """UTC timestamp stored as naive UTC for existing DateTime columns."""
    return datetime.now(timezone.utc).replace(tzinfo=None)

# Job status vocabulary shared by the API and the admin panel
STATUS_INITIAL = "initial"
STATUS_IN_PROGRESS = "in_progress"
STATUS_COMPLETED = "completed"
STATUS_ERROR = "error"
STATUSES = (STATUS_INITIAL, STATUS_IN_PROGRESS, STATUS_COMPLETED, STATUS_ERROR)


class PolycontextResult(Base):
    """
    Legacy database model for polycontext processing results.

    Kept for schema compatibility with earlier releases. New submissions are
    stored in :class:`ClaimJob` / :class:`ClaimDocument`; ``/polycontext`` is a
    compatibility alias over the claim workflow.

    
    """
    __tablename__ = "polycontext_results"

    id = Column(String(36), primary_key=True, index=True)
    status = Column(String(20), index=True, default=STATUS_INITIAL)
    polycontext = Column(Text, nullable=False)  # JSON input data
    response = Column(Text, nullable=True)  # JSON response/result
    error_message = Column(Text, nullable=True)  # Error details if failed
    created_at = Column(DateTime, default=utcnow, index=True)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)


class ClaimJob(Base):
    """
    A claim submitted for manual SHAP analysis.

    A claim is created by the frontend with status ``initial`` and no analysis
    is started. An admin must explicitly start the workflow. The claim context
    (claim, policy and other top-level metadata) is stored as JSON; documents
    are stored in :class:`ClaimDocument` and rules as a JSON array so the
    original polycontext can be reconstructed for the SHAP engine.

    

    Attributes:
        id: Internal job identifier (UUID)
        external_claim_id: Claim identifier supplied by the source system
        status: initial, in_progress, completed or error
        claim_context: JSON object with claim/policy and other top-level fields
        rules: JSON array of rules with SME verdicts
        response: Serialized SHAP result (JSON) once completed
        error_message: Failure details when status is 'error'
        submitted_by: Optional frontend user identifier
        started_by: Optional admin user identifier that triggered the run
        created_at / updated_at / started_at / completed_at: Lifecycle timestamps
    """
    __tablename__ = "claim_jobs"

    id = Column(String(36), primary_key=True, index=True)
    external_claim_id = Column(String(128), nullable=True, index=True)
    status = Column(String(20), index=True, default=STATUS_INITIAL)
    claim_context = Column(Text, nullable=False)  # JSON: claim, policy, metadata
    rules = Column(Text, nullable=False)  # JSON array of rules
    response = Column(Text, nullable=True)  # JSON SHAP result
    error_message = Column(Text, nullable=True)
    submitted_by = Column(String(128), nullable=True)
    started_by = Column(String(128), nullable=True)
    created_at = Column(DateTime, default=utcnow, index=True)
    updated_at = Column(DateTime, default=utcnow, onupdate=utcnow)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)

    documents = relationship(
        "ClaimDocument",
        back_populates="claim",
        cascade="all, delete-orphan",
        order_by="ClaimDocument.position",
    )


class ClaimDocument(Base):
    """
    A source document belonging to a :class:`ClaimJob`.

    Documents are the SHAP features. The full original document object is kept
    in ``document_metadata`` so the polycontext can be rebuilt without losing
    fields the engine may use.

    
    """
    __tablename__ = "claim_documents"

    id = Column(String(36), primary_key=True, index=True)
    claim_id = Column(
        String(36),
        ForeignKey("claim_jobs.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    document_id = Column(String(128), nullable=False, index=True)
    document_type = Column(String(64), nullable=True)
    channel = Column(String(64), nullable=True)
    content = Column(Text, nullable=False)
    document_metadata = Column(Text, nullable=True)  # JSON original document
    position = Column(Integer, default=0)
    created_at = Column(DateTime, default=utcnow)

    claim = relationship("ClaimJob", back_populates="documents")


def create_tables():
    """Create all database tables."""
    Base.metadata.create_all(bind=engine)


def get_db():
    """Dependency for FastAPI to get database session."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
