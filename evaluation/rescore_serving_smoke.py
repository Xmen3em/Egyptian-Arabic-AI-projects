"""Score saved serving-smoke answers against the current reviewed labels, without running the model."""

import argparse
import json
from pathlib import Path

from evaluation.run_serving_smoke import (
    file_sha256, label_sources, load_labels, print_scores, refuse_existing, summarize, write_new_json,
)


# Identity the original run stamped on every record; carried over, never recomputed.
RUN_IDENTITY = (
    "model_revision", "constrained_decoding", "prompt_candidate", "parser_version", "config_hash",
    "model_manifest_sha256", "runtime_config_sha256", "smoke_prompts_sha256",
)


def rescore(records_path: Path, output_path: Path) -> dict:
    refuse_existing(output_path)
    records = [json.loads(line) for line in records_path.read_text(encoding="utf-8").splitlines()]
    report = {
        "kind": "serving_smoke_rescore_no_model_generation",
        "records_file": {"name": records_path.name, "sha256": file_sha256(records_path)},
        **{key: records[0][key] for key in RUN_IDENTITY},
        "prompt_sha256": {record["task"]: record["prompt_sha256"] for record in records},
        "label_sources": label_sources(),
        **summarize(records, load_labels()),
        "note": "Saved answers scored against reviewed labels; not a held-out set, a benchmark, or evidence of task adequacy.",
    }
    write_new_json(output_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path, help="JSONL written by evaluation.run_serving_smoke")
    parser.add_argument("--output", required=True, type=Path, help="new summary JSON path")
    args = parser.parse_args()
    print_scores(rescore(args.records, args.output))
    print(f"written: {args.output}")


if __name__ == "__main__":
    main()
