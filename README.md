# GNOTHEIA EXPLAINABILITY MONITOR

![GNOTHEIA Explainability Monitor](docs/media/gnotheia-explainability-monitor.svg)

*Document-level post-hoc attribution connects POLYCONTEXT evidence to model-output sensitivity.*

**Document status.** Reviewed against the `explainability-monitor` `main` implementation on 2026-12-08. Sampling thresholds, scoring semantics, telemetry names and API endpoints were cross-checked against the repository. This README is the project reference. Repository release: 1.1.2.

The GNOTHEIA EXPLAINABILITY MONITOR is the **post-hoc explainability component** of GNOTHEIA. It produces human-inspectable evidence about how the source documents in a POLYCONTEXT influence the model's confidence in a rule verdict supplied by a human expert. It does not decide PASSED, FAILED or UNRESOLVABLE, does not prove factual or legal correctness, and does not replace human adjudication.

This README explains **what** the component produces, **how** an analysis runs, and **where** code, data, results and telemetry live. Installation and run instructions are in the [documentation map](#documentation-map).

## Contents

- [What this repository does](#what-this-repository-does)
- [How it works](#how-it-works)
- [Where everything lives](#where-everything-lives)
- [Quick start](#quick-start)
- [Documentation map](#documentation-map)
- [Methodology details](#methodology-details)
- [Interpretation and reproducibility](#interpretation-and-reproducibility)
- [Integration with the model lifecycle](#integration-with-the-model-lifecycle)
- [Production observability](#production-observability)
- [Production deployments](#production-deployments)
- [Implementation status](#implementation-status)
- [Known limitations](#known-limitations)
- [Rule evaluation statuses](#rule-evaluation-statuses)
- [Rules versus documents evaluation](#rules-versus-documents-evaluation)
- [Compliance and governance](#compliance-and-governance)
- [Release and support](#release-and-support)
- [License](#license)
- [Use and responsibility](#use-and-responsibility)
- [Funding](#funding)
- [References](#references)

---

## What this repository does

Post-hoc explainability answers the question: **Which documents drove confidence in this rule's verdict?** Measured precisely, the engine answers: **Which documents changed the LLM confidence in the supplied rule verdict, and by how much?** It is critical for auditable decisions in high-stakes domains such as insurance compliance, where regulatory requirements demand transparency and the ability to trace model outputs back to their source inputs.

The implementation is based on **SHAP (SHapley Additive exPlanations)**, a formal framework derived from cooperative game theory that attributes a model output to its input features using Shapley values. In this monitor the "features" are the source documents in a POLYCONTEXT and the "output" is the model's confidence that a supplied rule verdict is correct.

The current implementation combines:

- a **three-tier sampling strategy** — EXACT for ≤ 5 documents, ADAPTIVE for 6–10 documents, MONTE-CARLO for > 10 documents;
- **document-level Kernel SHAP** with an LLM confidence-scoring function;
- three execution paths — single-file CLI, batch JSONL runner and an asynchronous FastAPI service;
- an **observability code path** — distributed tracing via Tempo, structured logs via Loki, time-series metrics via Prometheus. Delivery to a target telemetry stack requires separate runtime evidence.

Interfaces provided:

- **CLI** — `python3 shap_matrix_analysis.py`;
- **batch** — `run_shap_batch.py` / `shap_batch.sh` over JSONL;
- **REST API** — `main.py` (FastAPI + PostgreSQL).

In scope:

- Document-level attribution of model confidence to the source documents of a POLYCONTEXT.
- Per-rule SHAP values, coalition records and an interactive HTML contribution matrix.
- Batch processing of synthetic JSONL polycontexts with parallel LLM calls and key rotation.
- A REST service for asynchronous analysis with PostgreSQL job tracking.
- Telemetry emission for the analysis lifecycle.

Out of scope:

- Sentence-level and token-level attribution (planned, not implemented).
- A compliance decision. The monitor does not decide PASSED, FAILED or UNRESOLVABLE.
- Proof of causation, factual or legal correctness, fairness or absence of bias.
- A model registry, automated report bundling or rollback.
- Online guardrails. Those belong to separate GNOTHEIA components.

### Why SHAP

1. **Regulatory compliance** — high-stakes domains such as insurance require transparency and auditability. The component provides mechanisms for human oversight, audit logging and explainability.
2. **Auditable assessments** — the method measures changes in the model's confidence that the supplied verdict is correct across coalitions of source documents. Document-level attribution supports inspection; it does not establish causal correctness.
3. **Bias monitoring and fairness** — identifying which documents contribute to a particular output lets reviewers examine potentially discriminatory patterns. It does not identify bias in training data and does not by itself establish fairness.

In essence, SHAP is a technical choice to make document sensitivity inspectable. It supports trust and accountability when combined with human review.

## How it works

### Analysis pipeline

```text
POLYCONTEXT input (documents + rules + expert verdicts)
        │
        ▼
Select sampling strategy (by document count, shap_config.yaml)
        │
        ├── docs ≤ 5   → EXACT       2^N coalitions (32 max)
        ├── docs 6–10  → ADAPTIVE    round(2 × N²) coalitions
        └── docs > 10  → MONTE-CARLO 1,000 coalitions per round, 2 rounds
        │
        ▼
Per rule: build shap.KernelExplainer scoring function
        │
        ▼
LLM scores each coalition in [0.00, 1.00]
        │  └── confidence that the supplied verdict is correct
        ▼
Compute Shapley values (per rule, document-level)
        │
        ▼
Outputs: shap_values JSON, coalition JSON, interactive HTML matrix
        │
        └──► Telemetry: Tempo spans, Loki logs, Prometheus metrics
```

### SHAP-based methodology

Each document within a POLYCONTEXT is treated as a single feature. The engine uses **`shap.KernelExplainer`** to attribute the LLM's confidence back to the documents. The sampling strategy is selected automatically from the document count:

| Document count | Strategy | Samples (per rule) | Error characteristic | Use case |
|---|---|---|---|---|
| ≤ 5 docs | **EXACT** | 2^N (32 max) | Exact Shapley values; no sampling error | Small polycontexts (default) |
| 6–10 docs | **ADAPTIVE** | 2 × N² (72–200) | Approximate; depends on sampled coalitions | Medium polycontexts |
| > 10 docs | **MONTE-CARLO** | 1,000 default, 2 rounds | Approximate; uncertainty generally decreases with sample count | Large polycontexts, 100+ docs |

`monte_carlo_threshold` (default 5), `monte_carlo_combinations` (default 1,000) and `monte_carlo_rounds` (default 2) are configurable in [`shap_config.yaml`](shap_config.yaml). The ADAPTIVE/MONTE-CARLO boundary at 10 documents is fixed in [`shap_matrix_analysis.py`](shap_matrix_analysis.py). `min_samples_per_rule` (default 64) applies to the sampled strategies (ADAPTIVE/MONTE-CARLO); EXACT always enumerates all `2^N` subsets, and `shap.KernelExplainer` caps `nsamples` at that unique-subset count.

Sampling counts are **per rule**. For ADAPTIVE/MONTE-CARLO, total LLM cost scales approximately as `rules × samples per rule × rounds`. For example, with 4 rules:

- **EXACT (5 docs):** `2^5 = 32` coalitions; the empty coalition is scored `0.5` without an LLM call, so `31` LLM calls per rule → `4 × 31 = 124` LLM calls.
- **MONTE-CARLO (> 10 docs):** `4 × 1,000 × 2 = 8,000` LLM calls (2 rounds; approximate).

### Calibrated scoring

The LLM is prompted to return a confidence score in `[0.00, 1.00]` that the supplied verdict is correct, given the documents in the coalition. The prompt includes:

- **`claim_metadata`** — claim/policy context included in every prompt;
- **`rule_text`** — the selected compliance rule;
- **`rule_status`** — the supplied verdict (PASSED/FAILED/UNRESOLVABLE) whose correctness is assessed;
- **coalition documents** — only documents present in the current subset.

The prompt provides these interpretation bands:

| Score | Interpretation in the prompt |
|---|---|
| 0.90–1.00 | Documents provide clear, explicit evidence that the supplied verdict is correct |
| 0.70–0.89 | Documents provide good evidence supporting the supplied verdict |
| 0.50–0.69 | Documents provide weak, ambiguous or partial evidence |
| 0.30–0.49 | Documents provide weak evidence contradicting the supplied verdict |
| 0.00–0.29 | Documents provide clear evidence that the supplied verdict is wrong |

The score is returned by `get_confidence_score()` and clamped to `[0.0, 1.0]`. The empty coalition returns **0.5** without an LLM call. A high score means the evidence is consistent with the supplied verdict; it does **not** mean the verdict is PASSED. A low score means the evidence contradicts or does not support the supplied verdict.

SHAP values are a different quantity: signed per-document contributions, not confidence scores. Interpret them qualitatively (sign = direction, magnitude = influence):

| SHAP value | Interpretation |
|---|---|
| Positive | The document increased confidence in the supplied verdict. |
| Negative | The document decreased confidence in the supplied verdict. |
| Near zero | Little or no meaningful impact; confidence would be similar without the document. |
| Larger magnitude | Stronger influence; the size indicates how much the document moved confidence. |

### Example explanation

**Input:** a claim with documents `[Claim Form]`, `[Police Report]`, `[Invoice]`; supplied verdict `FAILED` for rule `RA-R047`.

The HTML report displays each document as a coloured value derived from its SHAP value:

- **Green positive value** — the document increased the model's confidence in the supplied verdict.
- **Red negative value** — the document decreased confidence in the supplied verdict.
- **Grey near-zero value** — little or no meaningful contribution.

For example, `[Police Report]` at `+0.65` is the primary contributor to confidence in the supplied FAILED verdict; `[Invoice]` at `+0.10` and `[Claim Form]` at `+0.05` are minor supporting contributions. A value of `-0.65` would instead mean the document argued against the supplied verdict.

This visual representation is an inspection aid. It shows which documents drove confidence in the supplied verdict; it does not prove that the verdict is factually or legally correct. It supports rapid expert review, audit trails for regulatory review and identification of data-quality or relevance issues.

### Sample input and output

The tracked sample [`input-datasets/polycontext-test-001.json`](input-datasets/polycontext-test-001.json) is a complete POLYCONTEXT (7 documents, 49 rules). Excerpt (one document and one rule shown):

```json
{
  "id": "PC-20260423-261477134-001",
  "claim": {
    "claimId": "261477134",
    "lossEvent": "Theft",
    "lossSummary": "Theft of building materials from the site (e.g. copper piping) and garden tools from outdoor lockable cabinet. ... (truncated)"
  },
  "policy": {
    "policyId": "PZ-PBI-1658831261",
    "product": "PBI"
  },
  "contextDocuments": [
    {
      "extractedDocumentId": "DOC-261477134-001",
      "extractedDocumentContent": "CLAIM REPORT FORM ... (truncated)",
      "documentType": "claim_report_form",
      "channel": "Hardcopy"
    }
  ],
  "rules": [
    {
      "id": "101004",
      "rule": "It is prohibited that a loss is treated as covered if its cause falls under terrorism, war, civil war, ... pure financial loss.",
      "status": "PASSED"
    }
  ]
}
```

The matching `shap_values` JSON for the first rule:

```json
{
  "polycontext_id": "PC-20260423-261477134-001",
  "timestamp": "20260611_103921",
  "seed": 42,
  "shap_analysis": [
    {
      "rule_id": "101004",
      "rule_text": "It is prohibited that a loss is treated as covered if its cause falls under terrorism, war, civil war, ... pure financial loss.",
      "rule_status": "PASSED",
      "shap_values": [
        {"DOC-261477134-001": 0.1057},
        {"DOC-261477134-002": 0.1107},
        {"DOC-261477134-003": 0.019},
        {"DOC-261477134-004": 0.1107},
        {"DOC-261477134-005": -0.0018},
        {"DOC-261477134-006": 0.0065},
        {"DOC-261477134-007": -0.001}
      ]
    }
  ]
}
```

A rendered report generated from this sample is at [`docs/media/example-shap-matrix.html`](docs/media/example-shap-matrix.html); it shows the first five of the 49 rules to keep the file compact. Full input/output schemas are in [`docs/usage.md` §Input format](docs/usage.md#input-format) and [`docs/usage.md` §Output](docs/usage.md#output).

## Where everything lives

| Path | What lives there |
|---|---|
| [`shap_matrix_analysis.py`](shap_matrix_analysis.py) | Core SHAP engine: EXACT/ADAPTIVE/MONTE-CARLO sampling, confidence scoring, HTML/Markdown/JSON reports |
| [`run_shap_batch.py`](run_shap_batch.py) | Batch processor for JSONL polycontexts (Python) |
| [`shap_batch.sh`](shap_batch.sh) | Batch wrapper for command-line use |
| [`main.py`](main.py) | FastAPI service: claim submission, manual admin start, shared status and SHAP results |
| [`db.py`](db.py) | PostgreSQL models and session for claims (`claim_jobs`, `claim_documents`) |
| [`exceptions.py`](exceptions.py) | Custom exception hierarchy for API error handling |
| [`shap_telemetry.py`](shap_telemetry.py) | Observability module: OpenTelemetry traces, Loki logs, Prometheus metrics |
| [`shap_config.yaml`](shap_config.yaml) | Sampling thresholds, workers, retries, timeouts, seed and output settings |
| [`convert_to_jsonl.py`](convert_to_jsonl.py) | Input conversion helper |
| [`scripts/generate_sbom.py`](scripts/generate_sbom.py) | SBOM and dependency-lock generator |
| [`test_api.py`](test_api.py) | API contract check (manual; requires a running service) |
| [`input-datasets/`](input-datasets/) | Synthetic test polycontexts (`polycontext-test-001.json`, `polycontexts-test-100.jsonl`) |
| `output/` | Generated service results (gitignored) |
| `shap_results_batch/` | Generated batch results (gitignored) |
| [`tests/`](tests/) | Automated test suite (sampling, extraction, serialisation, release hygiene) |
| [`docs/`](docs/) | Init, quick start, usage, operations, reference, observability and the SBOM |
| [`docs/media/gnotheia-explainability-monitor.svg`](docs/media/gnotheia-explainability-monitor.svg) | Component illustration used above |
| [`docs/media/example-shap-matrix.html`](docs/media/example-shap-matrix.html) | Generated sample HTML matrix for `polycontext-test-001.json` (first five rules) |

Data and evidence flow:

- **Input** enters through a polycontext JSON file, a JSONL file, `POST /claims` or the legacy `POST /polycontext` alias.
- **Analysis** runs in-process (CLI/batch) or in the FastAPI background task after an admin starts the claim workflow.
- **Outputs** are written to the chosen output directory or persisted in PostgreSQL for the service.
- **Telemetry** leaves the repository through the configured Tempo, Loki and Prometheus endpoints.
- **Generated run artefacts** (`output/`, `shap_results_batch/`, `shap_results/`) are not tracked.

### API workflow (manual start)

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

The REST service is claim-centric. Submitting a claim only stores it with status `initial`; SHAP analysis never starts automatically. An admin must explicitly start the workflow.

#### Authentication

Admin endpoints (`GET /claims` and `POST /admin/claims/{id}/start`) require an admin token. Set `ADMIN_API_TOKEN` in the service environment and send the same value in the `X-Admin-Token` request header; the comparison is constant-time. Authentication fails closed: when `ADMIN_API_TOKEN` is unset and `ALLOW_INSECURE_ADMIN=true` is not set, admin endpoints return `503`. `ALLOW_INSECURE_ADMIN=true` disables the check for local development only. An optional `X-Admin-User` header is stored in `started_by` for audit.

See [`docs/quickstart.md` §Claim lifecycle](docs/quickstart.md#claim-lifecycle) for the full lifecycle.

#### Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/claims` | Store claim, documents and rules → `202` with status `initial` |
| GET | `/claims` | List claims for the admin panel (requires admin auth) |
| GET | `/claims/{id}/status` | Shared status endpoint for the frontend UI and admin panel |
| POST | `/admin/claims/{id}/start` | Manually start the SHAP workflow (the only way to run it) |
| GET | `/claims/{id}/results` | Fetch SHAP results once the claim is completed |
| POST | `/polycontext` | Legacy alias for `POST /claims`; no longer auto-starts processing |
| GET | `/polycontext/{id}` | Legacy status alias, including the result when completed |

Lifecycle: `initial → in_progress → completed | error`. Starting an in-progress or completed claim returns `409`; a claim in `error` may be started again.

## Quick start

Install and configure first ([`docs/init.md`](docs/init.md)), then run one of the entry points:

```bash
# Single polycontext
python3 shap_matrix_analysis.py input-datasets/polycontext-test-001.json --output-dir results

# Batch, limit for a smoke test
./shap_batch.sh input-datasets/polycontexts-test-100.jsonl --limit 3 --output-dir batch_results

# REST service (requires PostgreSQL)
python3 main.py
```

Full instructions, parameters and workflow examples are in [`docs/quickstart.md`](docs/quickstart.md) and [`docs/usage.md`](docs/usage.md).

## Documentation map

| Document | Purpose |
|---|---|
| [`docs/init.md`](docs/init.md) | Prerequisites, installation, `.env` configuration, PostgreSQL, verification and tests |
| [`docs/quickstart.md`](docs/quickstart.md) | First analysis, entry points, API walkthrough, workflow examples, best practices |
| [`docs/usage.md`](docs/usage.md) | Configuration, input format, output layout, sampling details, SHAP interpretation |
| [`docs/operations.md`](docs/operations.md) | Performance, troubleshooting and support |
| [`docs/reference.md`](docs/reference.md) | Component map, file reference, implementation status, release information |
| [`docs/observability.md`](docs/observability.md) | Traces, logs, metrics and endpoint configuration |
| [`docs/sbom.cdx.json`](docs/sbom.cdx.json) + [`requirements.lock`](requirements.lock) | Dependency inventory |
| [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) | Third-party licence notices |

## Methodology details

### Sampling strategy

**EXACT enumeration (≤ 5 docs):**

- Evaluates all 2^N possible document subsets exhaustively.
- Provides exact Shapley values with zero approximation error.
- Example: 5 documents = 32 coalitions.
- Time is indicative: roughly 1 minute per rule with 8 workers (about 4 minutes for 4 rules).

**ADAPTIVE sampling (6–10 docs):**

- Uses formula-based sampling: `samples = 2 × N × N`.
- Example: 8 documents = 128 combinations.
- Balances cost and stability; sampling precision is not a guaranteed error bound.
- Time is indicative: roughly 2 minutes per rule (about 8 minutes for 4 rules).

**MONTE-CARLO sampling (> 10 docs):**

- Random coalition sampling from an exponentially large space (2^100 ≈ 10^30).
- Number of samples configurable (default 1,000 per rule).
- Supports multi-round averaging for stability (default 2 rounds).
- Approximation uncertainty generally decreases as the sample count increases; the exact magnitude depends on the scoring function and sampled coalitions.
- Time is indicative: roughly 8 minutes per rule (about 32 minutes for 4 rules) with 8 parallel workers.

### Interpreting SHAP values

The contribution matrix contains Shapley values approximately in the range `-1.0` to `+1.0`. Each value is the document's attributed contribution to the model's confidence in the supplied verdict, not a causal effect:

- **Positive SHAP** — the document increased confidence in the supplied verdict.
- **Negative SHAP** — the document decreased confidence in the supplied verdict.
- **Near-zero SHAP** — minimal impact; confidence would be similar with or without the document.
- **Larger magnitude** — a stronger influence; the size of the value indicates how much the document moved confidence.

Unlike the confidence-score bands above, SHAP values describe each document's contribution magnitude and direction (sign); they are not confidence scores. The implementation does not classify SHAP values into fixed magnitude bands; interpret each value in the context of the analysis.

The **sum of all SHAP values** for a rule equals `final_confidence - baseline`, where the baseline is the empty-coalition score (0.5).

### Document–rule contribution matrix

The HTML report displays each document's SHAP value per rule:

```text
Rule          | Doc1    Doc2    Doc3    Doc4    Doc5
--------------|-------------------------------------
RA-R047   | +0.65   +0.10   +0.05   +0.02   -0.02
RA-R005   | +0.30   +0.25   +0.15   +0.12   +0.08
RA-R021   | +0.05   -0.30   +0.40   +0.02   +0.03
RA-R024   | -0.45   -0.20   +0.10   -0.15   -0.10
```

This matrix allows auditors to identify:

- **primary negative contributors** — documents with consistently negative SHAP across rules;
- **positive contributors** — documents with positive SHAP across rules;
- **contested documents** — mixed contribution (positive for some rules, negative for others).

### Inter-rule independence

A single POLYCONTEXT typically contains multiple compliance rules (e.g. 4–10) evaluated together. Each rule operates as its own "game" in the Shapley value framework:

- documents are the "players";
- the model's confidence in the supplied verdict is the "payout";
- SHAP values are computed **per rule**, not across rules.

The same document can therefore support one verdict and contradict another. Cross-rule views — global negative-contribution ranking, evidence overlap and rule-conflict matrix — are **manual/derived analyses** an auditor can produce from the contribution matrix; they are not automated report features. The system does not model inter-rule dependencies.

## Interpretation and reproducibility

Attribution describes model-score sensitivity under the selected scoring function; it does not prove causation, factual or legal correctness, fairness or complete model reasoning. Correlated documents can make contributions difficult to interpret. The claims adjuster retains decision authority; attribution complements model-level evaluation and deterministic checks.

Version the model, prompt, baseline, document grouping, rule-status handling, calibration evidence and sampling configuration with each explanation. This supports reproduction, comparison of model versions and investigation of unstable document sensitivity. Missing telemetry limits monitoring and audit evidence even when analysis continues.

## Integration with the model lifecycle

Post-hoc explainability is not only a final validation step; it is an active tool used throughout model development to debug, refine and build trust.

1. **During supervised fine-tuning (SFT)** — document-level attribution can support investigation of model errors and review of synthetic training examples. It identifies score sensitivity rather than a causal source of error.
2. **During model tuning** — the published GNOTHEIA TRAINER (MODEL TUNING) uses supervised LoRA fine-tuning; GRPO/DPO paths are not part of the verified training path for this method. Attribution remains document-level sensitivity evidence, not root-cause proof.
3. **For regression testing** — a suite of POLYCONTEXT examples is run through the explainability layer for each model version, and the resulting SHAP reports are compared. The reports do not by themselves prove that reasoning improved or degraded.

### Model registry and governance

The repository does **not** implement a model registry, automated explainability-report bundling or rollback. The following are recommended governance practices, not implemented features:

- **Explainability reports** — retain sampled explanation outputs with the model version, prompt and sampling configuration.
- **Audit trail** — retain document-level attribution and the input identifiers needed for review.
- **Rollback capability** — keep the previous model version and its evaluation/explainability evidence available for comparison.

## Production observability

The explainability monitor exposes observability instrumentation. Delivery to a target Tempo/Loki/Prometheus stack requires separate runtime evidence.

**Traces (OpenTelemetry → Tempo):**

- `shap.analyze_rule` — per-rule analysis with sampling mode, sample count and document count;
- `llm.call` — individual LLM calls (operation `confidence_score`) with retry tracking and error recording.

**Logs (three-tier format → Loki):**

- **Tier 1 (stream labels):** low-cardinality (`project`, `service`, `environment`, `level`);
- **Tier 2 (structured metadata):** trace context (`traceId`, `spanId`), `rule_id`, `sampling_mode`, `n_samples`, `model`;
- **Tier 3 (JSON body):** full event context with timestamps, errors and metrics.

**Metrics (Prometheus):**

- `analysis_total` — analyses by status;
- `analysis_duration_seconds` — analysis latency histogram;
- `shap_coalition_samples` — samples per analysis by mode;
- `processing_items_total`, `llm_calls_total`, `errors_total`, `coverage_ratio`, `shap_value`, token metrics;
- series carry `project=gnotheia` and the corresponding `service_name` label.

**Graceful degradation:** endpoints are probed at startup; unreachable services log warnings but do not block execution. This allows local development without external infrastructure; it does not prove production monitoring is operating.

See [`docs/observability.md`](docs/observability.md) for signal details and endpoint configuration.

## Production deployments

**GNOTHEIA Explainability Monitor** (`explainability-monitor`)

- Repository: https://github.com/InnovAIte-Slovakia/WP7-GNOTHEIA-Explainability-Monitor
- Primary components:
  - [`shap_matrix_analysis.py`](shap_matrix_analysis.py) — core SHAP engine with three-tier sampling;
  - [`run_shap_batch.py`](run_shap_batch.py) — batch processor for JSONL polycontexts;
  - [`main.py`](main.py) — FastAPI service with PostgreSQL job tracking;
  - [`shap_telemetry.py`](shap_telemetry.py) — observability module (Tempo, Loki, Prometheus);
  - [`shap_config.yaml`](shap_config.yaml) — sampling strategy configuration.
- Documentation: this README and [`docs/`](docs/).
- Evidence: generated analysis outputs are not tracked in the repository.

## Implementation status

### Explainability Monitor (`shap_matrix_analysis.py`)

| Feature | Status | Details |
|---|---|---|
| **EXACT enumeration (≤ 5 docs)** | ✅ Complete | 2^N exhaustive coalitions; exact Shapley values |
| **ADAPTIVE sampling (6–10 docs)** | ✅ Complete | 2 × N² formula-based subset selection; approximate |
| **MONTE-CARLO sampling (> 10 docs)** | ✅ Complete | 1,000 default random coalitions with configurable rounds |
| **Automatic mode selection** | ✅ Complete | Document-count thresholds; `monte_carlo_threshold` configurable, 10-document boundary fixed in code |
| **Document-level SHAP** | ✅ Complete | Per-rule Shapley attribution |
| **Multi-key API rotation** | ✅ Complete | Round-robin with retries and exponential backoff |
| **HTML report generation** | ✅ Complete | Interactive matrix with colour-coded SHAP |
| **Batch processing** | ✅ Complete | JSONL input with timestamped output directories |
| **Parallel execution** | ✅ Complete | Configurable workers with thread-safe key rotation |
| **Distributed tracing** | ✅ Complete | OpenTelemetry spans `shap.analyze_rule` and `llm.call` |
| **Structured logging** | ✅ Complete | Three-tier Loki-oriented format (labels, metadata, body) |
| **Metrics collection** | ✅ Complete | Prometheus counters, histograms and gauges for the analysis lifecycle |
| **Result caching** | ❌ Not implemented | The batch path writes JSON coalition data but does not implement cross-run caching or HTML-only regeneration |
| **PASSED/FAILED/UNRESOLVABLE** | ✅ Complete | Verdicts supplied to the confidence prompt; the score is confidence, not a status score |

## Known limitations

| Issue | Impact | Workaround |
|---|---|---|
| SSL certificate issues (corporate proxy) | Telemetry endpoints unreachable | Use `pip-system-certs` or SSH tunnels |
| Tempo/Loki retries block execution | Slow analysis if endpoints are slow | Use shorter timeouts in `BatchSpanProcessor` |
| SHAP analysis is per rule | Large polycontexts with 50+ rules take time | Increase worker parallelism for LLM calls; consider rule prioritisation |
| No cross-run cache in the current batch path | Re-running an analysis repeats LLM calls | Retain the JSON coalition output; caching is a future enhancement |
| FastAPI service requires PostgreSQL | API deployment needs a database | Use the CLI or batch path for PostgreSQL-free operation |

Attribution alone does not establish fairness, absence of bias or regulatory compliance. An explanation can make an incorrect model output more understandable without making it correct.

## Rule evaluation statuses

The system evaluates compliance rules against POLYCONTEXT documents using three possible verdicts. The verdict is an input to the confidence-scoring prompt; it is not a score produced by this monitor.

| Status | Definition | Role in this method |
|---|---|---|
| **PASSED** | Rule obligations are fulfilled by evidence in documents | Verdict supplied to the confidence prompt |
| **FAILED** | Rule obligations are violated or not met | Verdict supplied to the confidence prompt |
| **UNRESOLVABLE** | Insufficient evidence to determine compliance, or rule does not apply to this claim type | Verdict supplied to the confidence prompt |

A document with a **positive** SHAP value increased the model's confidence in the supplied verdict; a **negative** value decreased it. The sign does not mean "toward PASSED" or "toward FAILED"; it is relative to whatever verdict was supplied. The implemented prompt uses a fixed 0.00–1.00 confidence scale with contiguous bands (0.90–1.00, 0.70–0.89, 0.50–0.69, 0.30–0.49, 0.00–0.29); it does not use a 0–20 / 80–100 scale.

**When UNRESOLVABLE applies:**

- the rule topic is not mentioned in documents but is a general obligation relevant to the claim type;
- the rule references specific policy conditions not present in this claim;
- documents contain contradictory information about the rule's subject;
- required evidence is missing entirely from the POLYCONTEXT.

This three-status vocabulary is consistent across training, evaluation and explainability.

## Rules versus documents evaluation

The SHAP-based evaluation answers: **"Which documents changed the model's confidence in the supplied rule verdict?"**

1. **Input** — a POLYCONTEXT containing multiple documents (claim form, police report, invoice, policy, etc.) plus a compliance rule and its supplied verdict.
2. **Coalition generation** — the system enumerates or samples document subsets. For 5 documents, exhaustive enumeration gives 2^5 = 32 combinations.
3. **LLM scoring** — for each coalition, the LLM returns a confidence score in `[0, 1]` that the supplied verdict is correct, using only the documents present in that subset.
4. **SHAP attribution** — Shapley values distribute the confidence change across the documents.
5. **Attribution visualisation** — each document displays as a coloured value where intensity is proportional to |SHAP value|; green = increased confidence, red = decreased confidence, grey = no meaningful contribution.

This provides document-level evidence for review. It is not a compliance decision, does not prove factual or legal correctness, and does not replace human adjudication.

## Compliance and governance

The explainability layer addresses emerging EU AI Act governance principles by providing:

- **Human oversight** — evidence for human-in-the-loop review of high-stakes recommendations;
- **Audit logging** — structured logging of model calls, document sets and explanations for traceability;
- **Explainability methods** — document-level Kernel SHAP with an LLM scoring function; sentence- and token-level attribution are not implemented.

The system supports fairness review by identifying which documents contribute to a model output and providing evidence for review of potential discrimination. It does not independently measure fairness, prove the absence of bias or certify regulatory compliance.

All shipped input polycontexts are synthetic; no personal or customer data is included. Governance practices for retention, audit trails and rollback are recommendations, not implemented registry features.

## Release and support

| Item | Value |
|---|---|
| Version | 1.1.2 |
| Licence | Apache License 2.0 ([`LICENSE`](LICENSE)) |
| Third-party licences | [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) |
| SBOM | [`docs/sbom.cdx.json`](docs/sbom.cdx.json) (CycloneDX 1.5) |
| Dependency lock | [`requirements.lock`](requirements.lock) |

Support path: check [`docs/operations.md`](docs/operations.md), review `.env`/`.env.local`, test with a small limit, then inspect Tempo, Loki and Prometheus.

**Disclaimer:** SHAP attributions are evidence for human review. They are not causal proof and do not replace human adjudication.

**Publication and sanitisation:** the LLM gateway and telemetry endpoints are environment-specific. The template [`.env.example`](.env.example) and documentation use placeholders/`localhost` defaults; real values stay only in the untracked `.env` / `.env.local`. Generated analysis results (`output/`, `shap_results_batch/`) are not tracked. All input polycontexts are synthetic.

## License

Unless otherwise indicated, the original project materials in this package are licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).

Third-party materials and externally linked datasets, models and dependencies remain subject to their respective licences and notices.

## Use and responsibility

The materials are provided "AS IS", without warranties or conditions of any kind, to the extent permitted by applicable law. They do not constitute legal advice, certification or assurance of compliance.

Users are responsible for their own due diligence, assessing suitability, validating any adaptations and ensuring that their use complies with applicable laws and third-party rights.

The warranty disclaimer and limitation of liability in Sections 7 and 8 of the Apache License 2.0 apply. This guidance does not modify the licence or impose additional restrictions.

## Funding

Funded by the EU NextGenerationEU through the Recovery and Resilience Plan for Slovakia under the project No. 09I02-03-V01-00029.

## References

- [SHAP Documentation](https://shap.readthedocs.io/)
- [EU AI ACT](https://artificialintelligenceact.eu/)
- [OpenTelemetry](https://opentelemetry.io/) — distributed tracing standard
- [Tempo](https://grafana.com/oss/tempo/) — open-source trace backend
- [Loki](https://grafana.com/oss/loki/) — open-source log aggregation
- [Prometheus](https://prometheus.io/) — open-source time-series metrics

