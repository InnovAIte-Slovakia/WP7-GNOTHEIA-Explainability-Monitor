#!/usr/bin/env python3
# 
# ==============================================================================
# BATCH SHAP MATRIX ANALYSIS — Process JSONL file with multiple polycontexts
# ==============================================================================
#
# USAGE:
#   python3 run_shap_batch.py <input_jsonl> [--output-dir output_dir] [--limit N]
#
# INPUT:
#   JSONL file with one polycontext per line
#
# OUTPUT:
#   Individual HTML reports for each polycontext in output_dir/
#
# ==============================================================================

import argparse
import json
import sys
from pathlib import Path
from datetime import datetime

# Import the main analysis function from shap_matrix_analysis
sys.path.insert(0, str(Path(__file__).parent))
import shap_matrix_analysis
from shap_matrix_analysis import (
    extract_polycontext,
    analyse_rule,
    build_html_table,
    save_coalition_data,
    serialize_shap_values,
    _load_api_keys,
    _safe_filename_component,
    RoundRobinKeyPool,
    API_BASE_URL,
    SAVE_DOCUMENTS_GENERATE_HTML,
)

# Telemetry imports (optional)
try:
    from shap_telemetry import (
        log_info,
        record_analysis_metadata,
    )
    TELEMETRY_ENABLED = True
except ImportError:
    TELEMETRY_ENABLED = False
    def noop(*args, **kwargs):
        pass
    log_info = noop
    record_analysis_metadata = noop


def process_jsonl_batch(jsonl_file, output_dir, limit=None, seed=42):
    """
    Process all polycontexts from JSONL file.
    
    Structure:
        output_dir/
        ├── shap_results_batch_TIMESTAMP/
        │   ├── polycontext_ID_TIMESTAMP/
        │   │   ├── shap_matrix_*.html
        │   │   ├── shap_coalitions_*.json
        │   │   ├── shap_values_*.json (final SHAP values)
        │   │   └── documents/
        │   └── [other polycontexts...]
    
    Args:
        jsonl_file: Path to JSONL file
        output_dir: Base directory for batch results
        limit: Max number of records to process (None = all)
        seed: Seed for LLM reproducibility (default: 42)
    """
    
    jsonl_path = Path(jsonl_file)
    if not jsonl_path.exists():
        print(f"Error: File not found: {jsonl_file}")
        return 1

    # Propagate the requested seed into the analysis module global.
    shap_matrix_analysis.LLM_SEED = seed
    
    # Create timestamped batch directory
    batch_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    batch_dir = Path(output_dir) / f"shap_results_batch_{batch_timestamp}"
    batch_dir.mkdir(parents=True, exist_ok=True)
    
    # Load API keys and create pool
    keys = _load_api_keys()
    pool = RoundRobinKeyPool(keys, API_BASE_URL)
    
    print("=" * 70)
    print("  BATCH SHAP MATRIX ANALYSIS — Processing JSONL File")
    print("=" * 70)
    print(f"Input:       {jsonl_path.absolute()}")
    print(f"Batch dir:   {batch_dir.absolute()}")
    print(f"Seed:        {seed}")
    
    # Count records
    total_records = 0
    with open(jsonl_file, "r", encoding="utf-8") as f:
        total_records = sum(1 for _ in f)
    
    if limit:
        total_records = min(total_records, limit)
    
    print(f"Records:     {total_records}")
    print("=" * 70)
    
    processed = 0
    errors = 0
    
    # Log batch start
    if TELEMETRY_ENABLED:
        log_info(
            "Starting batch SHAP analysis",
            batch_dir=str(batch_dir),
            total_records=total_records,
            seed=seed,
        )
    
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if limit and line_num > limit:
                break
            
            try:
                # Parse polycontext record
                polycontext = json.loads(line.strip())
                polycontext_id = polycontext.get("id", f"polycontext-{line_num}")
                
                print(f"\n[{line_num}/{total_records}] Processing: {polycontext_id}")
                
                try:
                    documents, rules, claim_metadata = extract_polycontext(polycontext)

                    if not rules:
                        print("  ⚠ No rules found, skipping")
                        if TELEMETRY_ENABLED:
                            log_info(
                                "Polycontext skipped (no rules)",
                                polycontext_id=polycontext_id,
                                line_num=line_num,
                            )
                        continue

                    print(f"  Documents: {len(documents)}, Rules: {len(rules)}")

                    # Record metadata
                    if TELEMETRY_ENABLED:
                        from shap_matrix_analysis import MONTE_CARLO_THRESHOLD, MONTE_CARLO_COMBINATIONS
                        n_docs = len(documents)
                        if n_docs <= MONTE_CARLO_THRESHOLD:
                            sampling_mode = "EXACT"
                            n_samples = 2 ** n_docs
                        elif n_docs <= 10:
                            sampling_mode = "ADAPTIVE"
                            n_samples = 2 * n_docs * n_docs
                        else:
                            sampling_mode = "MONTE_CARLO"
                            n_samples = MONTE_CARLO_COMBINATIONS
                        record_analysis_metadata(n_docs, len(rules), sampling_mode, n_samples)

                    # Analyze each rule
                    all_results = []
                    for idx, rule in enumerate(rules, 1):
                        print(f"  [{idx}/{len(rules)}] {rule['id']}")
                        result = analyse_rule(rule, documents, pool, claim_metadata)
                        all_results.append(result)

                    # Create polycontext-specific directory
                    pc_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    # Sanitize polycontext ID for folder and file names
                    safe_pc_id = _safe_filename_component(
                        polycontext_id, "polycontext"
                    )
                    pc_dir = batch_dir / f"{safe_pc_id}_{pc_timestamp}"
                    pc_dir.mkdir(parents=True, exist_ok=True)

                    # Save final SHAP values as separate JSON (always save)
                    shap_values_data = serialize_shap_values(
                        all_results,
                        polycontext_id=polycontext_id,
                        seed=seed,
                        timestamp=pc_timestamp,
                    )
                    json_shap_filename = f"shap_values_{safe_pc_id}_{pc_timestamp}.json"
                    json_shap_file = pc_dir / json_shap_filename
                    with open(json_shap_file, "w", encoding="utf-8") as out:
                        json.dump(shap_values_data, out, indent=2, ensure_ascii=False)
                    print(f"  ✓ SHAP values: {json_shap_filename}")

                    if SAVE_DOCUMENTS_GENERATE_HTML:
                        html_content = build_html_table(all_results, documents, rules, pc_dir)

                        html_filename = f"shap_matrix_{safe_pc_id}_{pc_timestamp}.html"
                        html_file = pc_dir / html_filename
                        with open(html_file, "w", encoding="utf-8") as out:
                            out.write(html_content)
                        print(f"  ✓ HTML: {html_filename}")

                        json_coalitions_filename = f"shap_coalitions_{safe_pc_id}_{pc_timestamp}.json"
                        json_coalitions_file = pc_dir / json_coalitions_filename
                        save_coalition_data(all_results, documents, json_coalitions_file)
                        print(f"  ✓ Coalition data: {json_coalitions_filename}")
                        print("  ✓ Documents folder created")

                    processed += 1

                except Exception as e:
                    print(f"  ✗ Error: {str(e)}")
                    errors += 1

            except Exception as e:
                print(f"  ✗ Error: {str(e)}")
                errors += 1

    print("\n" + "=" * 70)
    print(f"  Summary: {processed} processed, {errors} errors")
    print(f"  Batch directory: {batch_dir.absolute()}")
    print("=" * 70)
    print("\nFolder Structure:")
    print(f"  {batch_dir.name}/")
    print(f"  ├── polycontext_1_{batch_timestamp}/")
    print("  │   ├── shap_matrix_*.html")
    print("  │   ├── shap_coalitions_*.json")
    print("  │   ├── shap_values_*.json")
    print("  │   └── documents/")
    print(f"  ├── polycontext_2_{batch_timestamp}/")
    print("  └── ...")
    print("=" * 70)

    return 1 if errors else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Batch process JSONL file with SHAP matrix analysis"
    )
    parser.add_argument("input_jsonl", help="Path to JSONL file with polycontexts")
    parser.add_argument("--output-dir", default="shap_results_batch",
                       help="Output directory for HTML reports (default: shap_results_batch)")
    parser.add_argument("--limit", type=int, default=None,
                       help="Limit number of records to process (default: all)")
    parser.add_argument("--seed", type=int, default=42,
                       help="Seed for LLM reproducibility (default: 42)")
    
    args = parser.parse_args()
    raise SystemExit(
        process_jsonl_batch(args.input_jsonl, args.output_dir, args.limit, args.seed)
    )
