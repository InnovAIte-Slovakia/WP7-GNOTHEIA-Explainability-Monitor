# Operations

This page covers performance expectations, service operation, troubleshooting and support. For invocation and output layout, see [`usage.md`](usage.md).

## Performance

### Time estimates (8 parallel workers)

| Docs | Strategy | Samples | Time/rule | Total (4 rules) |
|---|---|---|---|---|
| 5 | EXACT | 32 | ~1 min | ~4 min |
| 8 | ADAPTIVE | 128 | ~2 min | ~8 min |
| 10 | ADAPTIVE | 200 | ~3 min | ~12 min |
| 50 | MONTE-CARLO | 1,000 | ~8 min | ~32 min |
| 100 | MONTE-CARLO | 1,000 | ~8 min | ~32 min |

Notes:

- Times include LLM latency of about 1–2 seconds per call.
- Batch processing benefits from key rotation across multiple API keys.
- MONTE-CARLO scales gracefully to 200+ documents.
- Telemetry adds less than 5% overhead (probing is one-time, export is asynchronous).
- Large polycontexts with 50+ rules take proportionally longer; increase `max_workers` or prioritise rules.

## Service operation

The FastAPI service (`main.py`) requires PostgreSQL. The CLI and batch paths do not.

| Setting | Default | Purpose |
|---|---|---|
| `UVICORN_HOST` | `0.0.0.0` | Bind host |
| `UVICORN_PORT` | `8000` | Bind port |
| `REQUEST_TIMEOUT_SECONDS` | `3600` | Maximum processing time per job |
| `DATABASE_URL` | none (required) | PostgreSQL DSN; `ALLOW_SQLITE_FALLBACK=true` enables a local SQLite file for development only |
| `MAX_REQUEST_BYTES` | `104857600` | Request body limit (100 MB), enforced for chunked bodies too |
| `MAX_CONCURRENT_JOBS` | `1` | Number of claims analysed in parallel. Results are identical to sequential runs. See [Parallel processing](#parallel-processing) before raising it |
| `RECOVER_STALE_CLAIMS` | `true` | On startup, mark claims left `in_progress` by a crash/restart as `error` so they can be started again. Set `false` if several instances share one database |

### Parallel processing

`MAX_CONCURRENT_JOBS` sets the size of the worker pool that runs claims. The default of `1` processes claims one after another.

- **Correctness.** With values above `1`, each claim produces the same SHAP values as it would when run alone. SHAP sampling is seeded and serialized by a process-wide lock; only the LLM evaluation of coalitions overlaps between claims.
- **Throughput.** Each claim already sends up to `max_workers` (see `shap_config.yaml`) LLM requests in parallel, so total throughput is bounded by what the LLM gateway accepts. Raising this value does not by itself make an analysis faster and can increase gateway load. Leave it at `1` unless you have measured a benefit on your own deployment.
- **Capacity.** The combined request rate is roughly `MAX_CONCURRENT_JOBS × max_workers`. Make sure the gateway and its rate limits tolerate it.
- **Memory.** Each running claim holds its documents and coalition data in memory.

Operational notes:

- Jobs move through `initial → in_progress → completed | error`.
- On shutdown (SIGTERM/SIGINT, for example `docker stop`), claims that are queued or still running are marked `error` ("interrupted by a service shutdown") so their status is correct while the service is down. Running analyses are **not** waited for: uvicorn ends the process right after its shutdown hook, so an interrupted claim has no result and must be started again with `POST /admin/claims/{id}/start`.
- A hard kill (`SIGKILL`, out-of-memory kill, power loss) cannot run the shutdown hook; such claims stay `in_progress` until the next start, when the recovery sweep (`RECOVER_STALE_CLAIMS`) marks them `error`.
- Job state is stored in the `claim_jobs` and `claim_documents` tables (`polycontext_results` is a legacy table kept for older job IDs).
- `GET /health` is the liveness probe.
- Restarting the service does not delete completed jobs; they remain in PostgreSQL.
- Results are available through `GET /claims/{claim_id}/results`; `GET /polycontext/{job_id}` remains as a compatibility alias.

## Troubleshooting

### `No Mistral API keys found`

`.env` or `.env.local` is missing, or the keys are not configured.

```bash
grep MISTRAL .env

# If empty, copy the template and edit it
cp .env.example .env
nano .env
```

Provide `MISTRAL_API_BASE_URL`, `MISTRAL_MODEL` and at least one key (`MISTRAL_API_KEY` or `MISTRAL_API_KEY_1` … `MISTRAL_API_KEY_20`).

### `API timeout`

Requests are taking too long. Increase timeouts and retry budget in [`shap_config.yaml`](../shap_config.yaml):

```yaml
api_timeout_read: 1800.0
api_timeout_connect: 1800.0
request_delay: 0.5
```

### Memory error with 200+ documents

Too many coalitions are held at once. Reduce samples and parallelism:

```yaml
monte_carlo_combinations: 500
max_workers: 4
```

### `Tempo endpoint unreachable` / `Loki endpoint unreachable`

The network or firewall blocks the telemetry endpoints.

**Option 1 — corporate proxy:**

```bash
# pip-system-certs is pre-installed; if issues persist:
pip install --force-reinstall pip-system-certs
python3 run_shap_batch.py polycontexts.jsonl
```

**Option 2 — disable telemetry:**

```bash
TEMPO_ENDPOINT=http://unreachable:9999 \
LOKI_ENDPOINT=http://unreachable:9999 \
python3 run_shap_batch.py polycontexts.jsonl
```

**Option 3 — SSH tunnel:**

```bash
ssh -L 14318:tempo.example.invalid:443 \
    -L 13100:loki.example.invalid:443 \
    user@jump-host
```

Then point the local endpoints in `.env` at the forwarded ports:

```bash
TEMPO_ENDPOINT=https://localhost:14318/v1/traces
LOKI_ENDPOINT=https://localhost:13100/loki/api/v1/push
```

### `SSL certificate verify failed`

A corporate proxy is presenting a self-signed CA.

```bash
# pip-system-certs is pre-installed; reinstall if needed
pip install --force-reinstall pip-system-certs

# Or point Python at the system certificate bundle
export SSL_CERT_FILE=$(python3 -m certifi)
python3 run_shap_batch.py polycontexts.jsonl
```

### Service cannot reach PostgreSQL

The FastAPI service needs a reachable database.

```bash
# Check the container is running
docker ps --filter name=em-postgres

# Check connectivity and schema
python3 -c "from db import create_tables; create_tables()"
```

Confirm `DATABASE_URL` points at the mapped port (the reference container maps `5433:5432`).

### `python3 main.py` does not load `.env.local`

`main.py` loads `.env` by default. Select the alternate file explicitly:

```bash
PYTHON_ENV=.env.local python3 main.py
```

## Support

1. Check the troubleshooting entries above.
2. Review `.env` / `.env.local`.
3. Test with a small limit (`--limit 1`).
4. Check telemetry:
   - **Traces** — Tempo dashboard or API, service `explainability-monitor`.
   - **Logs** — Loki dashboard or query `{service="explainability-monitor"}`.
   - **Metrics** — Prometheus dashboard or individual `analysis_*`, `shap_*` and `llm_*` queries.
5. Verify API key validity and quota.

For deeper technical details, see [`reference.md`](reference.md) and [`observability.md`](observability.md).
