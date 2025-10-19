import argparse
import json
import logging
import os

from vertex_pipelines_utils.utils import get_logger


def load_jsonl(path: str):
    """Load and parse a JSONL file (ignores blank lines)."""
    with open(path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    records = [json.loads(line) for line in lines]
    return records


def save_jsonl(records, path: str):
    """Save a list of JSON objects to a JSONL file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    logging.info(f"Saved {len(records)} records to {path}")


def main():
    parser = argparse.ArgumentParser(description="Extract JSONL dataset")
    parser.add_argument(
        "--training_set",
        type=str,
        required=True,
        help="Output dataset path (Vertex output)",
    )
    args = parser.parse_args()

    logger = get_logger()

    # Load toy dataset - replace with your actual data source
    toy_dataset_path = "/opt/app/data/examples/train.jsonl"
    records = load_jsonl(toy_dataset_path)
    logger.info(f"Loaded {len(records)} records from toy dataset")

    save_jsonl(records, args.training_set)
    logger.info("Extraction complete.")


if __name__ == "__main__":
    main()
