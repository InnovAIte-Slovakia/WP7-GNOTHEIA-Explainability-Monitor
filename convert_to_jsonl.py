#!/usr/bin/env python3
"""
Convert a directory of polycontext JSON files into a JSONL dataset.

Each input file must contain one polycontext object. The output has one
polycontext per line and can be consumed by ``run_shap_batch.py``.

Usage:
  python3 convert_to_jsonl.py <input_dir> [--output FILE] [--limit N]

Examples:
  python3 convert_to_jsonl.py ./polycontexts
  python3 convert_to_jsonl.py ./polycontexts --output input-datasets/custom.jsonl
  python3 convert_to_jsonl.py ./polycontexts --limit 20
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert polycontext JSON files to JSONL."
    )
    parser.add_argument(
        "input_dir",
        help="Directory containing polycontext .json files",
    )
    parser.add_argument(
        "--output",
        default="input-datasets/polycontexts.jsonl",
        help="Output JSONL path (default: input-datasets/polycontexts.jsonl)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100,
        help="Maximum number of files to convert (default: 100)",
    )
    args = parser.parse_args()

    source_dir = Path(args.input_dir)
    if not source_dir.is_dir():
        print(f"Error: input directory not found: {source_dir}", file=sys.stderr)
        return 1

    json_files = sorted(source_dir.glob("*.json"))
    if not json_files:
        print(f"Error: no .json files found in: {source_dir}", file=sys.stderr)
        return 1

    if args.limit > 0:
        json_files = json_files[: args.limit]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    converted = 0
    skipped = 0

    with output_path.open("w", encoding="utf-8") as out:
        for json_file in json_files:
            try:
                with json_file.open(encoding="utf-8") as handle:
                    data = json.load(handle)
                out.write(json.dumps(data) + "\n")
                converted += 1
            except json.JSONDecodeError as exc:
                print(f"Skipped {json_file}: invalid JSON - {exc}", file=sys.stderr)
                skipped += 1
            except OSError as exc:
                print(f"Skipped {json_file}: {exc}", file=sys.stderr)
                skipped += 1

    size_mb = output_path.stat().st_size / 1024 / 1024
    print(f"Converted: {converted} file(s)")
    print(f"Skipped:   {skipped} file(s)")
    print(f"Output:    {output_path} ({size_mb:.2f} MB)")
    print()
    print("Next step:")
    print(f"  python3 run_shap_batch.py {output_path} --limit 5")
    return 0


if __name__ == "__main__":
    sys.exit(main())
