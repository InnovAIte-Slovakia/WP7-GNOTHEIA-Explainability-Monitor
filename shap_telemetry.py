# Generated/modified by AI OpenCode, used model google/gemini-4-neon
# 

"""
GNOTHEIA Explainability Monitor — Telemetry Integration
========================================================

Implements full observability (traces, logs, metrics) for SHAP Matrix Analysis.

Protocol:
  - Traces → OTLP HTTP → http://localhost:4318/v1/traces
  - Logs → Loki HTTP API → http://localhost:3100/loki/api/v1/push
  - Metrics → Prometheus pull (/metrics in main.py)

Environment variables (from .env or shell):
  SERVICE_NAME=explainability-monitor (default)
  PROJECT=gnotheia (default)
  VERSION=1.1.2 (default)
  ENVIRONMENT=local-dev|dev|staging|prod
  TEMPO_ENDPOINT=http://localhost:4318/v1/traces
  LOKI_ENDPOINT=http://localhost:3100/loki/api/v1/push
"""

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Optional

import requests
from opentelemetry import trace
from opentelemetry.trace import StatusCode
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.sampling import ParentBased, ALWAYS_ON, TraceIdRatioBased
from opentelemetry.sdk.trace.export import BatchSpanProcessor

try:
    from prometheus_client import (
        Counter,
        Histogram,
        Gauge,
        REGISTRY,
    )
except ImportError:
    REGISTRY = None

# ============================================================================
# CONFIGURATION
# ============================================================================

SERVICE_NAME = os.environ.get("SERVICE_NAME", "explainability-monitor")
PROJECT = os.environ.get("PROJECT", "gnotheia")
VERSION = os.environ.get("VERSION", "1.1.2")
ENVIRONMENT = os.environ.get("ENVIRONMENT", "local-dev")
SERVICE_NAMESPACE = os.environ.get("SERVICE_NAMESPACE", "gnotheia")
INSTANCE_ID = os.environ.get("INSTANCE_ID", os.environ.get("HOSTNAME", "unknown"))

TEMPO_ENDPOINT = os.environ.get(
    "TEMPO_ENDPOINT", "http://localhost:4318/v1/traces"
)
LOKI_ENDPOINT = os.environ.get(
    "LOKI_ENDPOINT", "http://localhost:3100/loki/api/v1/push"
)

# ============================================================================
# RESOURCE ATTRIBUTES (Traces)
# ============================================================================

RESOURCE = Resource.create({
    "project": PROJECT,
    "service.namespace": SERVICE_NAMESPACE,
    "service.name": SERVICE_NAME,
    "service.version": VERSION,
    "deployment.environment.name": ENVIRONMENT,
    "service.instance.id": INSTANCE_ID,
})

# ============================================================================
# TRACES — OTLP HTTP → Tempo
# ============================================================================

def _probe_endpoint(url: str, timeout: int = 3) -> bool:
    """Return True if the endpoint is reachable (any HTTP response or auth error)."""
    try:
        requests.post(url, data=b"", timeout=timeout)
        # Any HTTP response (even 4xx) means the server is reachable
        return True
    except Exception:
        return False


_sampling_rate = {
    "dev": 1.0,
    "local-dev": 1.0,
    "staging": 0.5,
    "prod": 0.1,
}.get(ENVIRONMENT, 1.0)

_trace_sampler = ParentBased(
    TraceIdRatioBased(_sampling_rate) if _sampling_rate < 1.0 else ALWAYS_ON
)

trace_provider = TracerProvider(resource=RESOURCE, sampler=_trace_sampler)

_tempo_reachable = _probe_endpoint(TEMPO_ENDPOINT)
if _tempo_reachable:
    trace_exporter = OTLPSpanExporter(
        endpoint=TEMPO_ENDPOINT,
        timeout=5,
    )
    trace_processor = BatchSpanProcessor(
        trace_exporter,
        max_queue_size=512,
        max_export_batch_size=64,
        schedule_delay_millis=2000,
    )
    trace_provider.add_span_processor(trace_processor)
else:
    logging.getLogger(__name__).warning(
        "Tempo endpoint unreachable (%s) — traces disabled", TEMPO_ENDPOINT
    )

trace.set_tracer_provider(trace_provider)
tracer = trace.get_tracer(SERVICE_NAME, VERSION)

_loki_reachable = _probe_endpoint(LOKI_ENDPOINT)
if not _loki_reachable:
    logging.getLogger(__name__).warning(
        "Loki endpoint unreachable (%s) — logs disabled", LOKI_ENDPOINT
    )


# ============================================================================
# LOGS — Loki HTTP API
# ============================================================================

def get_current_trace_ids() -> tuple[Optional[str], Optional[str]]:
    """Extract traceId and spanId from active span."""
    span = trace.get_current_span()
    ctx = span.get_span_context()
    if ctx.is_valid:
        return format(ctx.trace_id, "032x"), format(ctx.span_id, "016x")
    return None, None


def push_log(
    level: str,
    message: str,
    rule_id: Optional[str] = None,
    n_docs: Optional[int] = None,
    **extra_fields,
) -> None:
    """
    Push structured log to Loki.

    Three-tier format:
      Tier 1 (stream labels): project, service, environment, level
      Tier 2 (structured metadata): traceId, spanId, version, rule_id, n_docs, ...
      Tier 3 (body): JSON with timestamp, level, message, service, project, ...
    """
    trace_id, span_id = get_current_trace_ids()
    timestamp_ns = str(int(time.time() * 1e9))

    # Tier 1: stream labels (low-cardinality)
    stream_labels = {
        "project": PROJECT,
        "service_name": SERVICE_NAME,
        "service_namespace": SERVICE_NAMESPACE,
        "deployment_environment_name": ENVIRONMENT,
        "level": level.lower(),
    }

    # Tier 2: structured metadata
    structured_metadata = {
        "version": VERSION,
        **{k: str(v) for k, v in extra_fields.items()},
    }
    if rule_id:
        structured_metadata["rule_id"] = rule_id
    if n_docs is not None:
        structured_metadata["n_docs"] = str(n_docs)
    if trace_id:
        structured_metadata["traceId"] = trace_id
        structured_metadata["spanId"] = span_id

    # Tier 3: log body (JSON)
    body = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "level": level.upper(),
        "logger": SERVICE_NAME,
        "message": message,
        "service_name": SERVICE_NAME,
        "service_namespace": SERVICE_NAMESPACE,
        "project": PROJECT,
        "deployment_environment_name": ENVIRONMENT,
        "version": VERSION,
    }
    if rule_id:
        body["rule_id"] = rule_id
    if n_docs is not None:
        body["n_docs"] = n_docs
    if trace_id:
        body["traceId"] = trace_id
        body["spanId"] = span_id

    error_type = extra_fields.pop("error_type", None)
    error_message = extra_fields.pop("error_message", None)
    error_stacktrace = extra_fields.pop("error_stacktrace", None)

    body.update(extra_fields)

    if error_type is not None:
        body["error"] = {
            "type": error_type,
            "message": error_message,
        }
        if error_stacktrace:
            body["error"]["stacktrace"] = error_stacktrace

    payload = {
        "streams": [
            {
                "stream": stream_labels,
                "values": [[timestamp_ns, json.dumps(body), structured_metadata]],
            }
        ]
    }

    if not _loki_reachable:
        return
    try:
        requests.post(
            LOKI_ENDPOINT,
            json=payload,
            headers={"Content-Type": "application/json"},
            timeout=5,
        )
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Failed to push log to Loki: %s", exc
        )


# Convenience helpers
def log_info(message: str, **kw):
    push_log("info", message, **kw)


def log_warn(message: str, **kw):
    push_log("warn", message, **kw)


def log_error(message: str, **kw):
    push_log("error", message, **kw)


def log_debug(message: str, **kw):
    push_log("debug", message, **kw)


# ============================================================================
# METRICS — Prometheus via prometheus_client
# ============================================================================

if REGISTRY is not None:
    ANALYSIS_TOTAL = Counter(
        "analysis_total",
        "Total number of SHAP analyses",
        ["project", "service_name", "service_namespace", "deployment_environment_name", "status"],
    )

    ANALYSIS_DURATION_SECONDS = Histogram(
        "analysis_duration_seconds",
        "SHAP analysis duration in seconds",
        ["project", "service_name", "service_namespace", "deployment_environment_name", "analysis_type"],
        buckets=[0.5, 1, 2.5, 5, 10, 25, 60, 120, 300],
    )

    SHAP_COALITION_SAMPLES = Histogram(
        "shap_coalition_samples",
        "Number of coalition samples per analysis",
        ["project", "service_name", "service_namespace", "deployment_environment_name", "sampling_mode"],
        buckets=[32, 64, 128, 256, 512, 1000, 2000, 5000],
    )

    PROCESSING_ITEMS_TOTAL = Counter(
        "processing_items_total",
        "Total items processed",
        ["project", "service_name", "service_namespace", "deployment_environment_name", "type"],
    )

    LLM_CALLS_TOTAL = Counter(
        "llm_calls_total",
        "Total LLM API calls made",
        ["project", "service_name", "service_namespace", "deployment_environment_name", "model", "status"],
    )

    ERRORS_TOTAL = Counter(
        "errors_total",
        "Total errors encountered",
        ["project", "service_name", "service_namespace", "deployment_environment_name", "type"],
    )

    COVERAGE_RATIO = Gauge(
        "coverage_ratio",
        "Document coverage ratio in analysis (0-1)",
        ["project", "service_name", "service_namespace", "deployment_environment_name"],
    )

    SHAP_VALUE = Gauge(
        "shap_value",
        "SHAP value scores",
        ["project", "service_name", "service_namespace", "deployment_environment_name"],
    )

    LLM_TOKENS_GENERATED_TOTAL = Counter(
        "llm_tokens_generated_total",
        "Total tokens generated by LLM",
        ["project", "service_name", "service_namespace", "deployment_environment_name", "model"],
    )

    LLM_TOKENS_INPUT_TOTAL = Counter(
        "llm_tokens_input_total",
        "Total tokens sent to LLM",
        ["project", "service_name", "service_namespace", "deployment_environment_name", "model"],
    )

    LLM_CALL_DURATION_SECONDS = Histogram(
        "llm_call_duration_seconds",
        "LLM call duration in seconds",
        ["project", "service_name", "service_namespace", "deployment_environment_name", "model"],
        buckets=[0.1, 0.25, 0.5, 1, 2.5, 5, 10, 25, 60],
    )
else:
    ANALYSIS_TOTAL = None
    ANALYSIS_DURATION_SECONDS = None
    SHAP_COALITION_SAMPLES = None
    PROCESSING_ITEMS_TOTAL = None
    LLM_CALLS_TOTAL = None
    ERRORS_TOTAL = None
    COVERAGE_RATIO = None
    SHAP_VALUE = None
    LLM_TOKENS_GENERATED_TOTAL = None
    LLM_TOKENS_INPUT_TOTAL = None
    LLM_CALL_DURATION_SECONDS = None


def record_metric_counter(metric, value: int = 1, **labels) -> None:
    """Record counter metric with labels."""
    if metric is None:
        return
    try:
        label_dict = {
            "project": PROJECT,
            "service_name": SERVICE_NAME,
            "service_namespace": SERVICE_NAMESPACE,
            "deployment_environment_name": ENVIRONMENT,
            **labels,
        }
        metric.labels(**label_dict).inc(value)
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Failed to record metric: %s", exc
        )


def record_metric_histogram(metric, value: float, **labels) -> None:
    """Record histogram metric with labels."""
    if metric is None:
        return
    try:
        label_dict = {
            "project": PROJECT,
            "service_name": SERVICE_NAME,
            "service_namespace": SERVICE_NAMESPACE,
            "deployment_environment_name": ENVIRONMENT,
            **labels,
        }
        metric.labels(**label_dict).observe(value)
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Failed to record metric: %s", exc
        )


def record_metric_gauge(metric, value: float, **labels) -> None:
    """Record gauge metric with labels."""
    if metric is None:
        return
    try:
        label_dict = {
            "project": PROJECT,
            "service_name": SERVICE_NAME,
            "service_namespace": SERVICE_NAMESPACE,
            "deployment_environment_name": ENVIRONMENT,
            **labels,
        }
        metric.labels(**label_dict).set(value)
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Failed to record metric: %s", exc
        )


# ============================================================================
# CONTEXT MANAGERS FOR TRACING
# ============================================================================

class ShapAnalysisSpan:
    """Context manager for SHAP analysis spans."""

    def __init__(
        self,
        rule_id: str,
        n_docs: int,
        sampling_mode: str = "UNKNOWN",
        n_samples: int = 0,
    ):
        self.rule_id = rule_id
        self.n_docs = n_docs
        self.sampling_mode = sampling_mode
        self.n_samples = n_samples
        self.span_ctx = None
        self.span = None
        self.start_time = None

    def __enter__(self):
        self.start_time = time.monotonic()
        self.span_ctx = tracer.start_as_current_span(
            "shap.analyze_rule",
            attributes={
                "rule.id": self.rule_id,
                "rule.documents": self.n_docs,
                "shap.sampling_mode": self.sampling_mode,
                "shap.sample_count": self.n_samples,
            },
        )
        self.span = self.span_ctx.__enter__()
        log_info(
            "Starting SHAP analysis",
            rule_id=self.rule_id,
            n_docs=self.n_docs,
            sampling_mode=self.sampling_mode,
            n_samples=self.n_samples,
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.monotonic() - self.start_time

        if exc_type is not None:
            if self.span is not None:
                self.span.set_status(StatusCode.ERROR)
                self.span.record_exception(exc_val)
            log_error(
                "SHAP analysis failed",
                rule_id=self.rule_id,
                error_type=exc_type.__name__,
                error_message=str(exc_val),
                duration_ms=round(duration * 1000),
            )
            record_metric_counter(
                ANALYSIS_TOTAL,
                status="error",
            )
            record_metric_counter(
                ERRORS_TOTAL,
                type=exc_type.__name__,
            )
        else:
            log_info(
                "SHAP analysis completed",
                rule_id=self.rule_id,
                duration_ms=round(duration * 1000),
            )
            record_metric_counter(
                ANALYSIS_TOTAL,
                status="success",
            )

        record_metric_histogram(
            ANALYSIS_DURATION_SECONDS,
            duration,
            analysis_type="rule",
        )
        record_metric_histogram(
            SHAP_COALITION_SAMPLES,
            self.n_samples,
            sampling_mode=self.sampling_mode,
        )

        self.span_ctx.__exit__(exc_type, exc_val, exc_tb)
        return False


class LlmCallSpan:
    """Context manager for LLM API calls."""

    def __init__(self, call_type: str = "confidence_score", model: str = "unknown"):
        self.call_type = call_type
        self.model = model
        self.span_ctx = None
        self.span = None
        self.start_time = None
        self.tokens_input = 0
        self.tokens_output = 0

    def __enter__(self):
        self.start_time = time.monotonic()
        self.span_ctx = tracer.start_as_current_span(
            "llm.call",
            attributes={
                "llm.operation": self.call_type,
                "llm.model.name": self.model,
            },
        )
        self.span = self.span_ctx.__enter__()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.monotonic() - self.start_time

        if exc_type is not None:
            if self.span is not None:
                self.span.set_status(StatusCode.ERROR)
                self.span.record_exception(exc_val)
            record_metric_counter(
                LLM_CALLS_TOTAL,
                status="error",
                model=self.model,
            )
            log_error(
                "LLM call failed",
                call_type=self.call_type,
                error_type=exc_type.__name__,
                duration_ms=round(duration * 1000),
            )
        else:
            record_metric_counter(
                LLM_CALLS_TOTAL,
                status="success",
                model=self.model,
            )

        record_metric_histogram(
            LLM_CALL_DURATION_SECONDS,
            duration,
            model=self.model,
        )
        if self.tokens_input > 0:
            record_metric_counter(LLM_TOKENS_INPUT_TOTAL, self.tokens_input, model=self.model)
        if self.tokens_output > 0:
            record_metric_counter(LLM_TOKENS_GENERATED_TOTAL, self.tokens_output, model=self.model)

        self.span_ctx.__exit__(exc_type, exc_val, exc_tb)
        return False


# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def record_analysis_metadata(
    n_docs: int,
    n_rules: int,
    sampling_mode: str,
    n_samples: int,
) -> None:
    """Record analysis metadata."""
    record_metric_counter(PROCESSING_ITEMS_TOTAL, n_docs, type="document")
    record_metric_counter(PROCESSING_ITEMS_TOTAL, n_rules, type="rule")
    coverage_ratio = (n_samples / (2 ** n_docs)) if n_docs > 0 else 1.0
    record_metric_gauge(COVERAGE_RATIO, coverage_ratio)
    log_info(
        "Analysis started",
        n_docs=n_docs,
        n_rules=n_rules,
        sampling_mode=sampling_mode,
        n_samples=n_samples,
        coverage_ratio=round(coverage_ratio, 4),
    )


def record_shap_value(shap_value: float) -> None:
    """Record individual SHAP value."""
    record_metric_gauge(SHAP_VALUE, shap_value)
