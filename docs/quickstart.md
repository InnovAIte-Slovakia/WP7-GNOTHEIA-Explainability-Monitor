# Quick Start

This page gets you from a configured checkout to a completed analysis. If the repository is not configured yet, start with [`init.md`](init.md). For the project overview, see [`../README.md`](../README.md).

## Four main entry points

| Entry point | What it does | Typical use |
|---|---|---|
| `shap_matrix_analysis.py` | Analyze one POLYCONTEXT and write SHAP outputs | Single-file analysis and debugging |
| `run_shap_batch.py` | Process a JSONL file of polycontexts | Programmatic batch processing |
| `shap_batch.sh` | Shell wrapper around `run_shap_batch.py` | Command-line batch processing |
| `main.py` | FastAPI service with PostgreSQL job tracking | Asynchronous REST analyses |

The analysis strategy (EXACT / ADAPTIVE / MONTE-CARLO) is selected automatically from the document count; see [`usage.md`](usage.md).

## 1. Analyze a single polycontext

```bash
# Basic usage
python3 shap_matrix_analysis.py input-datasets/polycontext-test-001.json

# Custom output directory
python3 shap_matrix_analysis.py input-datasets/polycontext-test-001.json --output-dir results

# Fixed seed for reproducibility
python3 shap_matrix_analysis.py input-datasets/polycontext-test-001.json --output-dir results --seed 42
```

Output (compact `shap_values` JSON, named with the polycontext `id`):

```text
results/
└── shap_values_PC-20260423-261477134-001_20260917_123959.json
    # {"polycontext_id", "timestamp", "seed",
    #  "shap_analysis": [{"rule_id", "rule_text", "rule_status",
    #                     "shap_values": [{"doc_id": value}, ...]}, ...]}
```

An HTML report and coalition JSON are additionally written when `save_documents_generate_html: true` is set in [`shap_config.yaml`](../shap_config.yaml).

## 2. Batch process JSONL

```bash
# Process all polycontexts
python3 run_shap_batch.py input-datasets/polycontexts-test-100.jsonl --output-dir batch_results

# Or use the shell wrapper
./shap_batch.sh input-datasets/polycontexts-test-100.jsonl --output-dir batch_results

# Limit to the first N records for a smoke test
./shap_batch.sh input-datasets/polycontexts-test-100.jsonl --limit 3
```

Output:

```text
batch_results/
└── shap_results_batch_20260612_104000/
    ├── polycontext_1_20260612_104000/
    │   ├── shap_matrix_*.html
    │   ├── shap_coalitions_*.json
    │   ├── shap_values_*.json
    │   └── documents/
    ├── polycontext_2_20260612_104000/
    └── ...
```

## 3. Run the REST service

The service stores job state in PostgreSQL. Complete the database setup in [`init.md`](init.md) first.

```bash
python3 main.py
# API:        http://localhost:8000
# Swagger UI: http://localhost:8000/docs
```

### Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness check |
| POST | `/claims` | Store a claim + documents + rules → `202 Accepted` + `claim_id`, status `initial` |
| GET | `/claims` | List claims for the admin panel (requires admin auth) |
| GET | `/claims/{claim_id}/status` | Status for the frontend UI and admin panel |
| POST | `/admin/claims/{claim_id}/start` | Manually start the SHAP workflow |
| GET | `/claims/{claim_id}/results` | Fetch SHAP results once completed |
| POST | `/polycontext` | Legacy alias for `POST /claims` |
| GET | `/polycontext/{job_id}` | Legacy status alias |

### Claim lifecycle

```text
initial → in_progress → completed | error
```

```mermaid
sequenceDiagram
  participant FE as Frontend UI
  participant ADM as Admin panel
  participant API as FastAPI (/claims, /admin)
  participant DB as PostgreSQL
  participant BG as Background analysis task
  FE->>API: POST /claims
  API->>DB: store claim, documents, rules (status=initial)
  API-->>FE: 202 Accepted
  ADM->>API: POST /admin/claims/{id}/start (X-Admin-Token)
  API->>DB: status=in_progress
  API--)BG: kick off async analysis
  BG->>BG: per rule: sampling → LLM scoring → SHAP
  BG->>DB: results + status=completed|error
  FE->>API: GET /claims/{id}/status | /results
  API-->>FE: 200 with status / SHAP outputs
```

- `POST /claims` validates the payload (claim with `claimId`, non-empty `contextDocuments`, non-empty `rules` with expert verdicts, ≤ 100 MB), persists a `claim_jobs` row and one `claim_documents` row per document, and leaves the status at `initial`. No analysis starts.
- `POST /admin/claims/{claim_id}/start` moves the claim to `in_progress` and schedules the background task. This is the only way to run SHAP. In-progress or completed claims return `409`; `error` claims may be restarted. Admin endpoints (`GET /claims`, start) fail closed unless `ADMIN_API_TOKEN` is set (send `X-Admin-Token`) or `ALLOW_INSECURE_ADMIN=true` is set for local development. An optional `X-Admin-User` header is stored in `started_by`.
- The background task reconstructs the polycontext, runs `run_shap_processing` → `run_shap_analysis` with the same EXACT / ADAPTIVE / MONTE-CARLO pipeline as the CLI (including LLM key rotation), and stores the serialised result.
- `GET /claims/{claim_id}/status` is shared by the UI and admin panel; `GET /claims/{claim_id}/results` returns `409` until the claim is completed.
- `POST /polycontext` / `GET /polycontext/{job_id}` remain as compatibility aliases and also require the manual admin start.

### Quick API test

```bash
# 1. Extract the first record from the test dataset
head -1 input-datasets/polycontexts-test-100.jsonl > input-datasets/polycontext-test-001.json

# 2. Submit the claim (stored as initial, analysis not started)
curl -X POST http://localhost:8000/claims \
  -H "Content-Type: application/json" \
  --data @input-datasets/polycontext-test-001.json

# 3. Start the SHAP workflow manually (use the returned claim_id)
CLAIM_ID="paste-your-claim-id-here"
curl -X POST "http://localhost:8000/admin/claims/${CLAIM_ID}/start" \
  -H "Content-Type: application/json" \
  -H "X-Admin-Token: ${ADMIN_API_TOKEN}" \
  -d '{}'

# 4. Poll status, then fetch results
curl "http://localhost:8000/claims/${CLAIM_ID}/status"
curl "http://localhost:8000/claims/${CLAIM_ID}/results"
```

The server binds to `UVICORN_HOST:UVICORN_PORT` (default `0.0.0.0:8000`), so other hosts on the local network can reach the same endpoints. Completed example results are written under `output/` (gitignored). The test dataset contains 100 synthetic records.

## Direct Python CLI

For fine-grained control, invoke the scripts directly:

```bash
# Single polycontext with custom output and seed
python3 shap_matrix_analysis.py polycontext.json --output-dir ./my_results --seed 42

# Batch with a limit and custom output
python3 run_shap_batch.py polycontexts.jsonl --limit 10 --output-dir ./batch_20260612 --seed 42
```

See [`usage.md`](usage.md) for configuration, input schema and output details.

## Workflow examples

### Scenario 1 — Small polycontext (5 documents)

```bash
# Exact SHAP values, includes telemetry when configured
python3 shap_matrix_analysis.py input-datasets/polycontext-test-001.json --output-dir results

# Open the generated report when HTML output is enabled
xdg-open results/shap_matrix_*.html
```

### Scenario 2 — Batch 100 claims offline

```bash
# Disable telemetry for offline operation
TEMPO_ENDPOINT=http://unreachable:9999 \
LOKI_ENDPOINT=http://unreachable:9999 \
./shap_batch.sh input-datasets/polycontexts-test-100.jsonl --output-dir batch_results

# Monitor progress
tail -f batch_results/*/shap_values_*.json
```

### Scenario 3 — High-precision analysis with full observability

```yaml
# shap_config.yaml
monte_carlo_combinations: 3000    # More sampled coalitions
monte_carlo_rounds: 3             # Triple-run averaging
max_workers: 16                   # More parallelism
```

```bash
python3 shap_matrix_analysis.py large_polycontext.json --output-dir results
```

Monitor telemetry during the run:

- **Traces** — Tempo, service `explainability-monitor`.
- **Logs** — Loki, query `{service="explainability-monitor"}`.
- **Metrics** — Prometheus, query `analysis_total`, `shap_coalition_samples` and related families.

## Best practices

**Do:**

- Start with small test polycontexts (5–10 documents).
- Use EXACT mode for precision and MONTE-CARLO for scalability.
- Run multiple rounds when you need more stable results.
- Retain coalition JSON and HTML reports for reproducibility (cross-run caching is a planned enhancement).
- Watch API costs with `--limit` during testing.
- Use telemetry in production to track performance and errors.
- Query Loki by `{service="explainability-monitor"}` and use Tempo to find slow rules or LLM call bottlenecks.

**Don't:**

- Run exact enumeration on 50+ document polycontexts.
- Skip configuring `max_retries` for unreliable connections.
- Process too many polycontexts in parallel without monitoring (rate-limit risk).
- Change `llm_seed` mid-analysis (it breaks reproducibility).
- Commit `.env` with real API keys; use `.env.example` and a local untracked file.

## Next steps

- [`usage.md`](usage.md) — configuration, input format, output layout and sampling details.
- [`operations.md`](operations.md) — performance and troubleshooting.
- [`reference.md`](reference.md) — component map, file reference and release information.
- [`observability.md`](observability.md) — traces, logs and metrics.
