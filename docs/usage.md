# Usage Guide



This page covers invocation, configuration, input and output formats, and sampling details. For the first run, see [`quickstart.md`](quickstart.md). For performance and troubleshooting, see [`operations.md`](operations.md).

## Invocation

### Single polycontext

```bash
python3 shap_matrix_analysis.py polycontext.json
python3 shap_matrix_analysis.py polycontext.json --output-dir ./my_results
python3 shap_matrix_analysis.py polycontext.json --seed 42
```

| Argument | Default | Meaning |
|---|---|---|
| `input_json` | — | Path to a polycontext JSON file |
| `--output-dir` | `shap_results` | Output directory |
| `--seed` | `42` | LLM seed for reproducibility |

### Batch JSONL

```bash
python3 run_shap_batch.py polycontexts.jsonl
python3 run_shap_batch.py polycontexts.jsonl --limit 5
python3 run_shap_batch.py polycontexts.jsonl --output-dir batch_results --seed 42
```

| Argument | Default | Meaning |
|---|---|---|
| `input_jsonl` | — | Path to a JSONL file (one polycontext per line) |
| `--output-dir` | `shap_results_batch` | Output directory |
| `--limit` | none | Process only the first N records |
| `--seed` | `42` | LLM seed for reproducibility |

The shell wrapper passes all arguments through:

```bash
./shap_batch.sh polycontexts.jsonl --limit 5 --output-dir batch_results
```

## Configuration

All settings live in [`shap_config.yaml`](../shap_config.yaml). Change settings without touching Python code.

```yaml
# Sampling configuration
monte_carlo_threshold: 5          # Use EXACT when docs <= this value
monte_carlo_combinations: 1000    # Max combinations for MONTE-CARLO
monte_carlo_rounds: 2             # Number of rounds to average
min_samples_per_rule: 64          # Minimum samples for sampled strategies (ADAPTIVE/MONTE-CARLO)

# Worker and API settings
max_workers: 8                    # Parallel API calls
request_delay: 0                  # Seconds between API calls (throttling)
max_retries: 5                    # Maximum retries on API failure
initial_retry_delay: 5.0          # Initial exponential-backoff delay (seconds)
api_timeout_read: 900.0           # Read timeout (seconds)
api_timeout_connect: 900.0        # Connect timeout (seconds)
llm_seed: 42                      # Fixed seed for reproducible responses

# Output settings
save_documents_generate_html: false   # Save documents and generate HTML report
```

### Sampling thresholds

| Document count | Strategy | Formula (per rule) |
|---|---|---|
| ≤ 5 | EXACT | 2^N coalitions (32 max) |
| 6–10 | ADAPTIVE | 2 × N² coalitions |
| > 10 | MONTE-CARLO | `monte_carlo_combinations` per round |

Counts are **per rule**. For ADAPTIVE/MONTE-CARLO, total LLM calls scale approximately as `rules × samples per rule × rounds`. With 4 rules:

- **EXACT (5 docs):** `2^5 = 32` coalitions; the empty coalition is scored `0.5` without an LLM call, so `31` LLM calls per rule → `4 × 31 = 124` LLM calls.
- **MONTE-CARLO (> 10 docs):** `4 × 1,000 × 2 = 8,000` LLM calls (2 rounds; approximate).

`min_samples_per_rule` (default 64) applies to the sampled strategies (ADAPTIVE/MONTE-CARLO); EXACT always enumerates all `2^N` subsets, and `shap.KernelExplainer` caps `nsamples` at that unique-subset count. The ADAPTIVE / MONTE-CARLO boundary at 10 documents is fixed in code. `monte_carlo_threshold` controls when exact enumeration stops.

### Advanced configuration

For **faster results** (larger sampling uncertainty):

```yaml
monte_carlo_combinations: 500
monte_carlo_rounds: 1
```

For **higher precision** (slower):

```yaml
monte_carlo_combinations: 2000
monte_carlo_rounds: 3
```

For **rate-limited APIs**:

```yaml
max_workers: 2
request_delay: 2.0
```

For **fast modern APIs**:

```yaml
max_workers: 16
request_delay: 0
```

To **disable telemetry** for offline use, point the endpoints at an unreachable host:

```bash
TEMPO_ENDPOINT=http://unreachable:9999 \
LOKI_ENDPOINT=http://unreachable:9999 \
PROMETHEUS_ENDPOINT=http://unreachable:9999 \
python3 run_shap_batch.py polycontexts.jsonl
```

Telemetry degrades to no-ops and analysis continues without errors.

## Input format

### Polycontext JSON schema

```json
{
  "id": "polycontext-001",
  "claim": {
    "claimId": "CLM-2024-001",
    "claimant": "John Doe",
    "lossEvent": "Property damage",
    "dateOfLoss": "2024-06-01"
  },
  "policy": {
    "policyId": "POL-2024-12345",
    "product": "Home Insurance"
  },
  "contextDocuments": [
    {
      "extractedDocumentId": "DOC001",
      "documentType": "Claim Form",
      "extractedDocumentContent": "Synthetic claim form content.",
      "documentMetadataDates_createdDateTime": "2024-06-01",
      "channel": "Email"
    }
  ],
  "rules": [
    {
      "id": "RA-R001",
      "rule": "Claim must be filed within 30 days of loss event",
      "status": "PASSED"
    }
  ]
}
```

- `contextDocuments` are the SHAP "features"; each entry is one document.
- `rules[].status` is the supplied verdict: `PASSED`, `FAILED` or `UNRESOLVABLE`.
- `claim` and `policy` metadata are included in every scoring prompt.
- JSONL input uses one such object per line.

## Output

### Single analysis

```text
results/
└── shap_values_PC-20260423-261477134-001_20260917_123959.json
```

The compact `shap_values` JSON is the same format as the batch path:

```json
{
  "polycontext_id": "PC-20260423-261477134-001",
  "timestamp": "2026-09-17T12:39:59",
  "seed": 42,
  "shap_analysis": [
    {
      "rule_id": "RA-R001",
      "rule_text": "Claim must be filed within 30 days of loss event",
      "rule_status": "PASSED",
      "shap_values": [
        {"DOC001": 0.42},
        {"DOC002": -0.11}
      ]
    }
  ]
}
```

When `save_documents_generate_html: true`, the run also writes the HTML matrix report, coalition data and per-document pages.

### Batch processing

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

### HTML matrix report

Interactive table showing:

- **Rows:** compliance rules.
- **Columns:** documents.
- **Cells:** SHAP values (document contribution to confidence in the supplied verdict).

Colour coding:

- 🟢 **Green (+):** document increased confidence in the supplied verdict.
- 🔴 **Red (−):** document decreased confidence in the supplied verdict.
- ⚪ **Gray (≈0):** minimal impact.

Features:

- Click document IDs to view full content.
- Click rule IDs to view rule text.
- Hover for exact values.
- A coalition analysis section below the matrix.

### Coalition data (JSON)

Per-coalition detail:

```json
{
  "rule_id": "RA-R001",
  "coalitions": {
    "(0, 1, 0, 1, 0)": {
      "llm_confidence": 0.75,
      "evaluation_index": 5,
      "round": 1
    }
  }
}
```

### Document pages

Individual HTML pages per document containing:

- full document content;
- metadata (type, creation date, channel);
- a link back to the main matrix.

## Sampling strategy details

### EXACT mode (docs ≤ 5)

```text
docs = 5
coalitions = 2^5 = 32 per rule (all subsets)
LLM calls = 31 per rule (empty coalition scored 0.5 without an LLM call)
Error: 0% (exact Shapley values)
```

Small polycontexts; mathematically exact, fast and deterministic.

### ADAPTIVE mode (docs 6–10)

```text
docs = 8
samples = 2 × 8 × 8 = 128 per rule
Coalitions: formula-based random sampling
Uncertainty: approximate; depends on the sampled coalitions and scoring function
```

Medium polycontexts; balances speed and stability. Sampling precision is not a guaranteed error bound.

### MONTE-CARLO mode (docs > 10)

```text
docs = 100
samples = 1,000 per round per rule
Coalitions: random sampling from 2^100 ≈ 10^30
Uncertainty: approximate; generally decreases as the sample count increases
```

Large polycontexts (64+ documents); scales to any document count.

Sampling counts are **per rule**. For 4 rules: EXACT (5 docs) → `4 × 31 = 124` calls (32 coalitions; the empty coalition is scored `0.5` without an LLM call); MONTE-CARLO (> 10 docs) → `4 × 1,000 × 2 = 8,000` calls (approximately).

How it works:

1. Randomly sample coalitions (each is a binary inclusion mask).
2. The LLM scores each coalition.
3. SHAP's weighted regression estimates per-document contribution.
4. Repeat for `monte_carlo_rounds` rounds and average the results for stability.

Why it works: each document has equal probability of inclusion; sampling uncertainty generally decreases with more samples; 1,000 samples covers the coalition space statistically.

## Understanding SHAP values

The contribution matrix contains Shapley values approximately in the range `-1.0` to `+1.0`. Each value is the document's attributed contribution to the model's confidence that the supplied rule verdict is correct, not a causal effect.

- **Positive SHAP** — the document increased confidence in the supplied verdict.
- **Negative SHAP** — the document decreased confidence in the supplied verdict.
- **Near-zero SHAP** — confidence would be similar with or without the document; typically irrelevant to the rule.
- **Larger magnitude** — a stronger influence on confidence; the size of the value indicates how much the document moved confidence.

Unlike a confidence score (0.00–1.00, where higher means stronger evidence for the supplied verdict), a SHAP value is a signed per-document contribution: its sign gives direction and its magnitude gives influence. The implementation does not classify SHAP values into fixed magnitude bands; interpret each value in the context of the analysis.

For a rule, the **sum of all SHAP values** equals `final_confidence - baseline`, where the baseline is the empty-coalition score (0.5). The sign is relative to the supplied verdict, not "toward PASSED" or "toward FAILED".

Example:

```text
RA-R021: +0.05  -0.30  +0.40  +0.02  +0.03  -> final confidence 0.85
RA-R024: -0.45  -0.20  +0.10  -0.15  -0.10  -> final confidence 0.15
```

For R021, Doc3 (+0.40) is the primary contributor; Doc2 (−0.30) decreased confidence but was outweighed. For R024, Doc1 (−0.45) is the primary contributor to low confidence, reinforced by Doc2 (−0.20).

## Where results are referenced

Project scope, methodology and known limitations live in [`../README.md`](../README.md).
