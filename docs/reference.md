<!-- Generated/modified by AI OpenCode, used model google/gemini-4-neon -->

# Reference

Component map, file reference, implementation status and release information. For the project overview, see [`../README.md`](../README.md).

## Architecture — component structure

```text
explainability-monitor/
├── shap_matrix_analysis.py        # Core SHAP engine (EXACT / ADAPTIVE / MONTE-CARLO)
├── run_shap_batch.py              # Batch runner for JSONL polycontexts
├── shap_batch.sh                  # Shell wrapper for the batch runner
├── main.py                        # FastAPI service (claims, admin start, status, results)
├── db.py                          # PostgreSQL models and session (claim_jobs, claim_documents)
├── exceptions.py                  # Custom exception hierarchy
├── shap_telemetry.py              # Observability (traces, logs, metrics)
├── shap_config.yaml               # Sampling, worker, retry and output settings
├── convert_to_jsonl.py            # Input conversion helper
├── test_api.py                    # API contract check
├── scripts/
│   └── generate_sbom.py           # SBOM and dependency-lock generator
├── input-datasets/
│   ├── polycontext-test-001.json  # One synthetic polycontext
│   └── polycontexts-test-100.jsonl# 100 synthetic polycontexts
├── tests/                         # Automated test suite
├── docs/                          # Init, quick start, usage, operations, reference, observability
├── output/                        # Service results (gitignored)
├── shap_results_batch/            # Batch results (gitignored)
├── requirements.txt / requirements.lock
├── THIRD_PARTY_NOTICES.md         # Third-party licence notices
└── README.md                      # Project reference
```

## Analysis flow

```text
JSON / JSONL / POST /claims (legacy POST /polycontext)
        │
        ▼
claim persisted as initial (documents + rules), no analysis
        │
        ▼
admin start → claim in_progress
        │
        ▼
polycontext extraction (documents, rules, claim metadata)
        │
        ▼
sampling strategy selection by document count
        │
        ▼
per rule: Kernel SHAP over LLM confidence scores
        │
        ├── shap_values JSON
        ├── coalition JSON
        ├── HTML matrix + document pages
        └── telemetry (Tempo / Loki / Prometheus)
```

## File reference

### Main scripts

| File | Purpose | When to use |
|---|---|---|
| [`../shap_matrix_analysis.py`](../shap_matrix_analysis.py) | Core SHAP analysis engine | Single polycontext analysis |
| [`../run_shap_batch.py`](../run_shap_batch.py) | Batch processor (Python) | Programmatic batch processing |
| [`../shap_batch.sh`](../shap_batch.sh) | Batch processor (shell) | Command-line batch processing |
| [`../shap_config.yaml`](../shap_config.yaml) | Configuration file | Configure sampling, workers and output |
| [`../shap_telemetry.py`](../shap_telemetry.py) | Observability module | Traces, logs and metrics (auto-imported) |
| [`../main.py`](../main.py) | FastAPI service | REST API for the claim SHAP workflow (submit, admin start, status, results) |
| [`../db.py`](../db.py) | PostgreSQL models and session | Persist claims (`claim_jobs`, `claim_documents`); legacy `polycontext_results` kept for schema compatibility |
| [`../exceptions.py`](../exceptions.py) | Custom exception hierarchy | API error handling |
| [`../test_api.py`](../test_api.py) | Endpoint test suite | `python3 test_api.py` (quick) or `--full` |

### Support files

| File | Purpose |
|---|---|
| [`../.env.example`](../.env.example) | Configuration template (placeholders, `localhost` telemetry) |
| [`../.env`](../.env) / [`../.env.local`](../.env.local) | Local configuration (gitignored) |
| [`../requirements.txt`](../requirements.txt) | Python dependencies |
| [`../requirements.lock`](../requirements.lock) | Resolved dependency versions |
| [`../input-datasets/polycontext-test-001.json`](../input-datasets/polycontext-test-001.json) | Single synthetic polycontext (unit tests) |
| [`../input-datasets/polycontexts-test-100.jsonl`](../input-datasets/polycontexts-test-100.jsonl) | Batch test dataset (100 synthetic polycontexts) |

> The `.env` and `.env.local` files are intentionally untracked; links resolve only in a configured checkout. Use `.env.example` as the template.

## Implementation status

| Feature | Status | Details |
|---|---|---|
| **EXACT enumeration (≤ 5 docs)** | ✅ Complete | 2^N exhaustive coalitions; exact Shapley values |
| **ADAPTIVE sampling (6–10 docs)** | ✅ Complete | 2 × N² formula-based subset selection; approximate |
| **MONTE-CARLO sampling (> 10 docs)** | ✅ Complete | 1,000 default random coalitions with configurable rounds |
| **Automatic mode selection** | ✅ Complete | Document-count thresholds; 10-document boundary fixed in code |
| **Document-level SHAP** | ✅ Complete | Per-rule Shapley attribution |
| **Multi-key API rotation** | ✅ Complete | Round-robin with retries and exponential backoff |
| **HTML report generation** | ✅ Complete | Interactive matrix with colour-coded SHAP |
| **Batch processing** | ✅ Complete | JSONL input with timestamped output directories |
| **Manual admin start** | ✅ Complete | Claims persist as `initial`; SHAP runs only after `POST /admin/claims/{id}/start` |
| **Claim status / results API** | ✅ Complete | Shared status endpoint plus a dedicated SHAP results endpoint |
| **Parallel execution** | ✅ Complete | Configurable workers with thread-safe key rotation |
| **Distributed tracing** | ✅ Complete | OpenTelemetry spans `shap.analyze_rule` and `llm.call` |
| **Structured logging** | ✅ Complete | Three-tier Loki-oriented format |
| **Metrics collection** | ✅ Complete | Prometheus counters, histograms and gauges |
| **Result caching** | ❌ Not implemented | No cross-run caching or HTML-only regeneration |
| **Sentence-level / token-level SHAP** | ❌ Not implemented | Document-level attribution only |

## Known limitations

| Issue | Impact | Workaround |
|---|---|---|
| SSL certificate issues (corporate proxy) | Telemetry endpoints unreachable | Use `pip-system-certs` or SSH tunnels |
| Tempo/Loki retries block execution | Slow analysis if endpoints are slow | Use shorter timeouts in `BatchSpanProcessor` |
| SHAP analysis is per rule | Large polycontexts with 50+ rules take time | Increase worker parallelism; prioritise rules |
| No cross-run cache in the current batch path | Re-running repeats LLM calls | Retain the JSON coalition output |
| FastAPI service requires PostgreSQL | API deployment needs a database | Use the CLI or batch path for PostgreSQL-free operation |

Attribution describes model-score sensitivity. It does not prove causation, factual or legal correctness, fairness or complete model reasoning.

## Future enhancements

| Feature | Description | Priority |
|---|---|---|
| Sentence-level SHAP | Sub-document granularity using adaptive sampling | Medium |
| Token-level attribution | Fine-grained token contributions | Low |
| Counterfactual explanations | "What-if" scenarios | Medium |
| Grafana dashboards | Pre-built telemetry visualisations | High |
| Metrics alerting | Automatic alerts for error rate/latency thresholds | High |
| Custom scenario library | More specialised evaluation benchmarks | Medium |
| Cross-run caching | Reuse coalition evaluations across runs | Medium |

## Release information

| Item | Value |
|---|---|
| Version | 1.1.2 |
| Licence | Apache License 2.0 ([`../LICENSE`](../LICENSE)) |
| Third-party licences | [`../THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) |
| SBOM | [`sbom.cdx.json`](sbom.cdx.json) (CycloneDX 1.5) |
| Dependency lock | [`../requirements.lock`](../requirements.lock) |
| Telemetry | [`observability.md`](observability.md) |

## See also

- [`../README.md`](../README.md) — project reference (what, how, where).
