<!-- Generated/modified by AI OpenCode, used model google/gemini-4-neon -->

# Observability


The EXPLAINABILITY MONITOR exports traces, logs and metrics for analysis runs. Endpoints are environment-configurable and optional. Telemetry is emitted by [`../shap_telemetry.py`](../shap_telemetry.py).

## What gets monitored

### Traces — Tempo / OpenTelemetry

- `shap.analyze_rule` — one span per rule analysis, carrying `rule_id`, `n_docs` and `sampling_mode`.
- `llm.call` — one span per LLM API call, with operation `confidence_score`, retry tracking and error recording.

Spans are linked by trace ID and include sampling mode, sample count and document count.

### Logs — Loki, three-tier format

- **Tier 1 — stream labels:** `project=gnotheia`, `service=explainability-monitor`, `environment=local-dev`, `level=info|error`.
- **Tier 2 — structured metadata:** `traceId`, `spanId`, `rule_id`, `sampling_mode`, `n_docs`, `n_samples`.
- **Tier 3 — body:** full JSON with context and error details.

### Metrics — Prometheus

| Metric | Type | Meaning |
|---|---|---|
| `analysis_total` | Counter | SHAP analyses by status |
| `analysis_duration_seconds` | Histogram | Analysis latency |
| `shap_coalition_samples` | Histogram / counter | Coalition samples per analysis by mode |
| `llm_calls_total` | Counter | LLM API calls by status |
| `errors_total` | Counter | Errors by type |
| `processing_items_total` | Counter | Rules and documents processed |
| `coverage_ratio` | Gauge | Coalition-space coverage (0–1) |
| `shap_value` | Gauge | SHAP value scores |
| `llm_tokens_input_total` | Counter | LLM input tokens |
| `llm_tokens_generated_total` | Counter | LLM generated tokens |

Series carry `project=gnotheia` and `service_name=explainability-monitor` labels.

## Endpoint configuration

Telemetry is configured in `.env` or `.env.local`:

```bash
SERVICE_NAME=explainability-monitor
PROJECT=gnotheia
VERSION=1.1.2
ENVIRONMENT=local-dev

# Traces -> Tempo (OTLP HTTP)
TEMPO_ENDPOINT=http://localhost:4318/v1/traces

# Logs -> Loki (HTTP API)
LOKI_ENDPOINT=http://localhost:3100/loki/api/v1/push

# Metrics -> Prometheus (remote write)
PROMETHEUS_ENDPOINT=http://localhost:9090/api/v1/write
```

Endpoint values in the repository default to `localhost`. Deployment-specific addresses are provided through the environment and are not embedded in defaults.

## Graceful degradation

If telemetry endpoints are unreachable:

- endpoints are probed at module import time;
- unreachable services log a warning but do not block execution;
- traces, logs and metrics degrade to no-ops;
- the analysis runs to completion without telemetry.

This allows local development without external monitoring infrastructure. The code path alone does not prove that a target environment is receiving telemetry; delivery requires separate runtime evidence.

## Example trace flow

A batch run with three polycontexts and 49 rules each:

```text
trace: batch run (duration: 1.5 min)
├── shap.analyze_rule (rule.id=RA-001) (duration: 2s, sampling: ADAPTIVE, samples: 98)
│   ├── llm.call (duration: 0.5s, retries: 0, status: success)
│   ├── llm.call (duration: 0.6s, retries: 0, status: success)
│   └── ... 96 more LLM calls
├── shap.analyze_rule (rule.id=RA-002) (duration: 1.8s, sampling: ADAPTIVE, samples: 98)
│   ├── llm.call (...)
│   └── ...
└── ... 146 more rule spans
```

Each span includes attributes (`rule_id`, `sampling_mode`, `n_samples`) and all LLM calls are linked by trace ID.

## Overhead

Telemetry adds less than 5% overhead to analysis runs: endpoint probing is one-time and export is asynchronous.

## Related

- [`operations.md`](operations.md) — troubleshooting unreachable endpoints.
- [`usage.md`](usage.md) — configuration and output layout.
- [`../.env.example`](../.env.example) — telemetry endpoint template.
