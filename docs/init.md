<!-- Generated/modified by AI OpenCode, used model google/gemini-4-neon -->

# Initialisation and Setup


This guide installs the GNOTHEIA EXPLAINABILITY MONITOR, configures the model gateway, telemetry and optional PostgreSQL service, and verifies the installation with a small analysis. For a first run, continue with [`quickstart.md`](quickstart.md). For the project overview, see [`../README.md`](../README.md).

## Prerequisites

- Python 3.10 or newer.
- `pip` and a virtual environment (recommended).
- Access to an OpenAI-compatible / LiteLLM gateway serving the evaluation model.
- One or more API keys for the gateway (round-robin across `MISTRAL_API_KEY_1` … `MISTRAL_API_KEY_20`).
- Optional: reachable Tempo (traces), Loki (logs) and Prometheus (metrics) endpoints. Analysis runs without them.
- Optional: PostgreSQL only for the FastAPI service. The CLI and batch paths do not need a database.

## 1. Install dependencies

```bash
pip install -r requirements.txt
```

Key packages:

- `shap` — Kernel SHAP explanation engine.
- `numpy` — coalition mask arrays and numerical handling.
- `openai` — OpenAI-compatible client for LLM confidence scoring.
- `python-dotenv` — environment variable loading.
- `pyyaml` — `shap_config.yaml` parsing.
- `tqdm` — progress bars.
- `pip-system-certs` — system certificate trust; fixes corporate CA issues.
- `opentelemetry-api`, `opentelemetry-sdk`, `opentelemetry-exporter-otlp-proto-http` — distributed tracing.
- `prometheus-client`, `structlog`, `requests` — metrics, structured logging and telemetry export.
- `fastapi`, `uvicorn`, `python-multipart` — REST service.
- `sqlalchemy`, `psycopg2-binary` — PostgreSQL job tracking for the service.

`requirements.lock` records the resolved dependency versions used for release verification.

## 2. Configure `.env` or `.env.local`

Copy the template and edit it. Never commit `.env` or `.env.local`.

```bash
cp .env.example .env
nano .env
```

`main.py` loads `.env` by default. To load a different file, set `PYTHON_ENV`:

```bash
PYTHON_ENV=.env.local python3 main.py
```

Full configuration reference:

```bash
# LLM / API Configuration (shap_matrix_analysis.py, run_shap_batch.py)
MISTRAL_API_BASE_URL=https://your-litellm-gateway.example/v1   # required; no default
MISTRAL_MODEL=Mistral-Small-3.2-24B-Instruct

# API keys for round-robin rotation (use DISTINCT keys)
MISTRAL_API_KEY=your-key-here
MISTRAL_API_KEY_1=your-key-1-here
MISTRAL_API_KEY_2=your-key-2-here
MISTRAL_API_KEY_3=your-key-3-here

# Database Configuration (db.py — PostgreSQL, service only)
DATABASE_URL=postgresql://postgres:password@localhost:5433/explainability_monitor

# FastAPI Server Configuration (main.py)
UVICORN_HOST=0.0.0.0
UVICORN_PORT=8000
REQUEST_TIMEOUT_SECONDS=3600

# Optional admin token for admin endpoints (X-Admin-Token header)
ADMIN_API_TOKEN=
# Local-development escape hatch; keep false in shared/production environments
ALLOW_INSECURE_ADMIN=false

# Telemetry Configuration (shap_telemetry.py — optional, degrades gracefully)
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

`MISTRAL_API_BASE_URL` has no hardcoded default; the client fails fast if it is unset. Telemetry endpoints are environment-specific and optional; see [`observability.md`](observability.md).

### Verify configuration

```bash
grep -E "MISTRAL|TEMPO|LOKI|PROMETHEUS|DATABASE_URL" .env
```

## 3. Database for the FastAPI service (optional)

The service stores job state in PostgreSQL. The reference setup uses a Dockerized Postgres (`em-postgres`) mapped to host port **5433**:

```bash
docker run --name em-postgres \
  -e POSTGRES_PASSWORD=password \
  -e POSTGRES_DB=explainability_monitor \
  -p 5433:5432 -d postgres:15-alpine
```

`DATABASE_URL` must point at the mapped port:

```bash
DATABASE_URL=postgresql://postgres:password@localhost:5433/explainability_monitor
```

Create the schema:

```bash
python3 -c "from db import create_tables; create_tables()"
```

The CLI and batch paths work without PostgreSQL.

## 4. Verify the installation

Run a single small polycontext with a fixed seed:

```bash
python3 shap_matrix_analysis.py input-datasets/polycontext-test-001.json --output-dir results --seed 42
```

Or run a one-record batch as a smoke test:

```bash
./shap_batch.sh input-datasets/polycontexts-test-100.jsonl --limit 1 --output-dir batch_results
```

Start the service (only if PostgreSQL is configured):

```bash
python3 main.py
# API:        http://localhost:8000
# Swagger UI: http://localhost:8000/docs
```

If telemetry is configured, check delivery after the run:

- **Traces** — Tempo, service `explainability-monitor`.
- **Logs** — Loki, query `{service="explainability-monitor"}`.
- **Metrics** — Prometheus, query `analysis_*`, `shap_*` and `llm_*` families.

## 5. Run the automated tests

```bash
pytest -q                 # sampling, extraction, serialisation, release hygiene
python3 -m compileall -q . -x '(^|/)(\.git|\.kilo|output|shap_results_batch|__pycache__)(/|$)'
```

The API contract check requires a running service:

```bash
python3 test_api.py       # quick endpoint check
python3 test_api.py --full
```

The internal CI runs the same compile and test stages.

## Credentials and sanitisation

- Credentials live only in `.env` / `.env.local`, which are gitignored; `.env.example` contains placeholders.
- The LLM gateway URL has no embedded default and must be provided through `MISTRAL_API_BASE_URL`.
- Internal infrastructure addresses are not embedded in defaults; telemetry endpoints default to `localhost`.
- Dataset content is synthetic; no personal or customer data is included.

## Next steps

- [`quickstart.md`](quickstart.md) — run the first analysis and choose an entry point.
- [`usage.md`](usage.md) — configuration, input format, output layout and sampling details.
- [`operations.md`](operations.md) — performance and troubleshooting.
