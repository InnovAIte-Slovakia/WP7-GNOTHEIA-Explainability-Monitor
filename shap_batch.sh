#!/bin/bash
# ==============================================================================
# SHAP Batch Processing Wrapper
# ==============================================================================
# 
# USAGE:
#   ./shap_batch.sh <input_jsonl> [--output-dir DIR] [--limit N]
#
# EXAMPLES:
#   ./shap_batch.sh input-datasets/polycontexts-test-100.jsonl
#   ./shap_batch.sh input-datasets/polycontexts-test-100.jsonl --limit 5
#   ./shap_batch.sh input-datasets/polycontexts-test-100.jsonl --output-dir shap_results_batch
#
# ==============================================================================

set -u  # Treat unset variables as errors; preserve the exit-code branch below

# Get script directory
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Check if input file is provided
if [ $# -eq 0 ]; then
    echo "Error: No input file specified"
    echo ""
    echo "Usage: ./shap_batch.sh <input_jsonl> [--output-dir DIR] [--limit N]"
    echo ""
    echo "Examples:"
    echo "  ./shap_batch.sh input-datasets/polycontexts-test-100.jsonl"
    echo "  ./shap_batch.sh input-datasets/polycontexts-test-100.jsonl --limit 5"
    echo "  ./shap_batch.sh input-datasets/polycontexts-test-100.jsonl --output-dir shap_results_batch"
    echo ""
    exit 1
fi

# Check if Python 3 is available
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed or not in PATH"
    exit 1
fi

# Check if required files exist
if [ ! -f "$SCRIPT_DIR/run_shap_batch.py" ]; then
    echo "Error: run_shap_batch.py not found in $SCRIPT_DIR"
    exit 1
fi

if [ ! -f "$SCRIPT_DIR/shap_matrix_analysis.py" ]; then
    echo "Error: shap_matrix_analysis.py not found in $SCRIPT_DIR"
    exit 1
fi

echo "========================================================================"
echo "  SHAP Batch Processing"
echo "========================================================================"
echo "Input file: $1"
echo "Script dir: $SCRIPT_DIR"
echo ""

# Run the batch processor from the caller's working directory so relative
# input and --output-dir paths keep their meaning.
python3 "$SCRIPT_DIR/run_shap_batch.py" "$@"
exit_code=$?

if [ $exit_code -eq 0 ]; then
    echo ""
    echo "========================================================================"
    echo "  ✓ Batch processing completed successfully"
    echo "========================================================================"
else
    echo ""
    echo "========================================================================"
    echo "  ✗ Batch processing failed with exit code $exit_code"
    echo "========================================================================"
    exit $exit_code
fi
