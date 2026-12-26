"""Upload the reviewed train and validation tickets to a private Hugging Face dataset repo, and nothing else.

Uses the login of `hf auth login`. The printed commit is the data version that a training job must name.
"""

import argparse
from collections.abc import Sequence
import json
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi

from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records


FIELDS = ("scenario_id", "surface_id", "script", "split", "text", "routing", "urgency")
SPLITS = (Split.TRAIN, Split.VALIDATION)
CARD = """---
language: ar
pretty_name: Egyptian Arabic ticket triage, development splits
---

# Egyptian Arabic ticket triage: train and validation

Synthetic e-commerce support tickets with a route and an urgency, dataset version 3.0.0 of a private project.
{train} train and {validation} validation tickets, one per scenario. No real customer wrote any of them. A language
model drafted most of them, and one person reviewed all labels.

Settings are chosen on train only. Validation is labelled once by the final models. The test and external splits are
locked and are **not** here; never add them.
"""


def split_files(records: Sequence[ScenarioRecord]) -> dict[str, str]:
    """The content of each file to upload. Any ticket of another split stops everything."""
    if locked := sorted({record.split.value for record in records} - {split.value for split in SPLITS}):
        raise ValueError(f"refusing to upload: the dataset holds tickets of the locked split(s) {locked}")
    return {
        f"{split.value}.jsonl": "".join(
            json.dumps({field: getattr(record, field) for field in FIELDS}, ensure_ascii=False) + "\n"
            for record in eligible_records(records, split))
        for split in SPLITS
    }


def upload(data: Path, repo: str, api: HfApi) -> str:
    """Upload both files in one commit and return its hash."""
    files = split_files(load_records(data))
    files["README.md"] = CARD.format(**{split.value: files[f"{split.value}.jsonl"].count("\n") for split in SPLITS})
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    if not api.repo_info(repo, repo_type="dataset").private:
        raise SystemExit(f"refusing to upload: {repo} exists and is not private")
    operations = [CommitOperationAdd(name, content.encode("utf-8")) for name, content in files.items()]
    return api.create_commit(repo, operations, repo_type="dataset", commit_message="Train and validation of dataset 3.0.0").oid


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=Path("data/development-v3.json"))
    parser.add_argument("--repo", required=True, help="Private dataset repo, for example NAME/egy-ticket-dev. It is created if needed.")
    args = parser.parse_args(argv)
    print(f"data_revision={upload(args.data, args.repo, HfApi())}")


if __name__ == "__main__":
    main()
