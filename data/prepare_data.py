#!/usr/bin/env python3
"""Download and prepare a FineWeb subset for training.

Usage:
    python data/prepare_data.py --output data/corpus.jsonl --n-docs 100000
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="Prepare training data")
    parser.add_argument("--output", type=str, default="data/corpus.jsonl")
    parser.add_argument("--n-docs", type=int, default=100000)
    parser.add_argument("--dataset", type=str, default="HuggingFaceFW/fineweb-edu")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--subset", type=str, default="sample-10BT")
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from datasets import load_dataset
    except ImportError:
        print("Install datasets: pip install datasets")
        return

    print(f"Loading {args.dataset} ({args.subset})...")
    ds = load_dataset(
        args.dataset,
        name=args.subset,
        split=args.split,
        streaming=True,
    )

    print(f"Writing {args.n_docs:,} documents to {output_path}...")
    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for doc in ds:
            text = doc.get("text", "")
            if len(text) < 100:
                continue
            f.write(json.dumps({"text": text}) + "\n")
            count += 1
            if count % 10000 == 0:
                print(f"  {count:,}/{args.n_docs:,}")
            if count >= args.n_docs:
                break

    print(f"Done. {count:,} documents written to {output_path}")


if __name__ == "__main__":
    main()
