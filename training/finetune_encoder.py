# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "torch==2.15.0",
#   "transformers==5.24.1",
#   "huggingface_hub==2.5.0",
#   "scikit-learn==1.9.1",
#   "numpy==2.5.5",
#   "pyyaml==6.0.4",
# ]
# ///
"""Fine-tune an Arabic encoder for routing and urgency. Runs as a Hugging Face Job; docs/commands.md has the command.

Settings are chosen with grouped folds of train. Only then does each encoder train on all train tickets with its own best
settings, once per final seed, and label the tickets of `label_split`. This script never computes a validation score. The
job sees only this file and its config, so it cannot import the project.
"""

import argparse
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import fmean
import time
from typing import NamedTuple
import unicodedata

from huggingface_hub import HfApi, snapshot_download
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
import yaml


TASKS = ("routing", "urgency")
ALLOWED_SPLITS = ("train", "validation")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TATWEEL = "\N{ARABIC TATWEEL}"


@dataclass(frozen=True)
class Plan:
    """One config file, configs/encoder-*.yaml."""

    version: str
    encoders: list[dict]
    learning_rates: list[float]
    epochs: list[int]
    batch_size: int
    weight_decay: float
    warmup_share: float
    max_tokens: int
    folds: int
    fold_seeds: list[int]
    final_seeds: list[int]
    use_every_nth_ticket: int
    label_split: str


class Setting(NamedTuple):
    encoder: dict
    learning_rate: float
    epochs: int


class Task(NamedTuple):
    name: str
    labels: list[str]


def load_plan(path: Path) -> Plan:
    return Plan(**yaml.safe_load(path.read_text(encoding="utf-8")))


def read_tickets(folder: Path, split: str) -> list[dict]:
    if split not in ALLOWED_SPLITS:
        raise ValueError(f"this job may read only train and validation, not {split}")
    tickets = [json.loads(line) for line in (folder / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()]
    if any(ticket["split"] != split for ticket in tickets):
        raise ValueError(f"{split}.jsonl holds a ticket of another split")
    return tickets


def clean(text: str) -> str:
    """Without tatweel and vowel marks. Both encoders turn a word that has one into an unknown token."""
    return "".join(letter for letter in text if letter != TATWEEL and unicodedata.category(letter) != "Mn")


def folds(tickets: Sequence[dict], count: int, seed: int) -> Iterator[tuple[Sequence[int], Sequence[int]]]:
    """Every ticket of a scenario stays on one side. The same folds as clf-v1 for the same seed."""
    groups = [ticket["scenario_id"] for ticket in tickets]
    return GroupKFold(count, shuffle=True, random_state=seed).split(groups, groups=groups)


def encode(tokenizer, texts: Sequence[str], max_tokens: int):
    batch = tokenizer([clean(text) for text in texts], padding=True, return_tensors="pt")
    if batch["input_ids"].shape[1] > max_tokens:
        raise ValueError(f"a ticket has more than {max_tokens} tokens, and would have to be cut")
    return batch


def fine_tune(setting: Setting, tickets: Sequence[dict], task: Task, seed: int, plan: Plan):
    """The trained model, its tokenizer, and how long the work took."""
    started = time.perf_counter()
    transformers.set_seed(seed)
    source = {"pretrained_model_name_or_path": setting.encoder["name"], "revision": setting.encoder["revision"]}
    tokenizer = AutoTokenizer.from_pretrained(**source)
    model = AutoModelForSequenceClassification.from_pretrained(
        **source, dtype=torch.float32, num_labels=len(task.labels), id2label=dict(enumerate(task.labels)),
        label2id={label: index for index, label in enumerate(task.labels)},
    ).to(DEVICE).train()
    loaded = time.perf_counter()

    inputs = encode(tokenizer, [ticket["text"] for ticket in tickets], plan.max_tokens).to(DEVICE)
    targets = torch.tensor([task.labels.index(ticket[task.name]) for ticket in tickets], device=DEVICE)
    # Balanced, as in clf-v1. A small fold can lack a label; its weight is then never used.
    counts = torch.bincount(targets, minlength=len(task.labels)).clamp(min=1)
    loss_of = torch.nn.CrossEntropyLoss(weight=len(tickets) / (len(task.labels) * counts))
    steps = setting.epochs * ceil(len(tickets) / plan.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=setting.learning_rate, weight_decay=plan.weight_decay)
    schedule = get_linear_schedule_with_warmup(optimizer, int(plan.warmup_share * steps), steps)
    for _ in range(setting.epochs):
        for rows in torch.randperm(len(tickets), device=DEVICE).split(plan.batch_size):
            loss = loss_of(model(**{name: values[rows] for name, values in inputs.items()}).logits, targets[rows])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
    last_loss = loss.item()  # waits for the GPU, so the time below is complete
    return model.eval(), tokenizer, {
        "encoder": setting.encoder["name"], "task": task.name, "seed": seed, "steps": steps, "last_loss": last_loss,
        "load_seconds": loaded - started, "train_seconds": time.perf_counter() - loaded,
    }


@torch.inference_mode()
def answer(model, tokenizer, texts: Sequence[str], max_tokens: int) -> list[str]:
    logits = model(**encode(tokenizer, texts, max_tokens).to(model.device)).logits
    return [model.config.id2label[index] for index in logits.argmax(dim=-1).tolist()]


def score_on_folds(setting: Setting, train: Sequence[dict], task: Task, plan: Plan, fits: list[dict]) -> dict:
    """Mean macro-F1 of the held-out answers over the repeats. Adds one row per training to ``fits``."""
    gold, repeats = [ticket[task.name] for ticket in train], []
    for seed in plan.fold_seeds:
        predicted = [""] * len(train)
        for fit, held_out in folds(train, plan.folds, seed):
            model, tokenizer, timing = fine_tune(setting, [train[index] for index in fit], task, seed, plan)
            fits.append(timing)
            for index, label in zip(held_out, answer(model, tokenizer, [train[i]["text"] for i in held_out], plan.max_tokens), strict=True):
                predicted[index] = label
        repeats.append(float(f1_score(gold, predicted, labels=task.labels, average="macro", zero_division=0)))
    row = {"encoder": setting.encoder["name"], "learning_rate": setting.learning_rate, "epochs": setting.epochs,
           "macro_f1": fmean(repeats), "macro_f1_per_repeat": repeats}
    print(task.name, json.dumps(row), flush=True)
    return row


def best(rows: Sequence[dict]) -> dict:
    return max(rows, key=lambda row: row["macro_f1"])


def choose(grid: dict[str, list[dict]], encoders: Sequence[str]) -> dict:
    """The encoder with the best mean over both tasks, and every encoder's best setting for each task."""
    settings = {name: {task: best([row for row in rows if row["encoder"] == name]) for task, rows in grid.items()} for name in encoders}
    chosen = max(encoders, key=lambda name: fmean(row["macro_f1"] for row in settings[name].values()))
    return {"encoder": chosen, "settings": settings}


def model_card(plan: Plan, encoder: dict, settings: dict[str, dict], train_count: int) -> str:
    license_lines = "\n".join(f"{key}: {encoder[key]}" for key in ("license", "license_name", "license_link") if key in encoder)
    license_source = f" Source: <{encoder['license_link']}>." if "license_link" in encoder else ""
    smoke = "\n> **This is a smoke test, not a usable model.** It saw a few tickets, to check that the job works.\n" if plan.label_split == "train" else ""
    table = "\n".join(f"| {task} | {row['learning_rate']} | {row['epochs']} | {row['macro_f1']:.3f} |" for task, row in settings.items())
    return f"""---
language: ar
library_name: transformers
pipeline_tag: text-classification
base_model: {encoder["name"]}
{license_lines}
---

# Egyptian Arabic ticket triage encoder
{smoke}
Two classifiers for short Egyptian Arabic e-commerce tickets, in the folders `routing` and `urgency`. Both start from
[{encoder["name"]}](https://huggingface.co/{encoder["name"]}) at commit `{encoder["revision"]}`.

## Training

{train_count} synthetic, single-reviewer train tickets. Settings were chosen with GroupKFold by scenario on train only.

| Task | Learning rate | Epochs | Macro-F1 on held-out train folds |
|---|---|---|---|
{table}

The saved models use seed {plan.final_seeds[0]}, fixed before training. `predictions.jsonl` has the answers of every
final seed, and `report.json` has the full grid, the package versions and the times.

## Use and limits

- Remove tatweel and vowel marks from the text first, as `clean` in the training script does.
- The tickets are synthetic, and one language model wrote most of them. Scores on real messages are unknown.
- Do not decide anything about a real customer with it. It is a private research model.

## License

This model is made from {encoder["name"]}, so the terms of that model apply to it. {encoder["license_terms"]}{license_source}
"""


def final_models(encoder: dict, settings: dict[str, dict], train: Sequence[dict], to_label: Sequence[dict], tasks: Sequence[Task],
                 plan: Plan, folder: Path, fits: list[dict]) -> None:
    """Train on all train tickets once per final seed. Saves the first seed's models and every seed's answers."""
    answers = []
    for task in tasks:
        setting = Setting(encoder, settings[task.name]["learning_rate"], settings[task.name]["epochs"])
        for seed in plan.final_seeds:
            model, tokenizer, timing = fine_tune(setting, train, task, seed, plan)
            fits.append(timing)
            labels = answer(model, tokenizer, [ticket["text"] for ticket in to_label], plan.max_tokens)
            answers += [{"seed": seed, "task": task.name, "surface_id": ticket["surface_id"], "predicted_label": label}
                        for ticket, label in zip(to_label, labels, strict=True)]
            if seed == plan.final_seeds[0]:
                model.save_pretrained(folder / task.name)
                tokenizer.save_pretrained(folder / task.name)
    (folder / "predictions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in answers), encoding="utf-8", newline="\n")
    (folder / "README.md").write_text(model_card(plan, encoder, settings, len(train)), encoding="utf-8", newline="\n")


def run(plan: Plan, data: Path, output: Path) -> None:
    """Write one folder per encoder, named by its short name."""
    started, fits = time.perf_counter(), []
    train = read_tickets(data, "train")[::plan.use_every_nth_ticket]
    tasks = [Task(name, sorted({ticket[name] for ticket in train})) for name in TASKS]
    grid = {
        task.name: [score_on_folds(Setting(encoder, rate, epochs), train, task, plan, fits)
                    for encoder in plan.encoders for rate in plan.learning_rates for epochs in plan.epochs]
        for task in tasks
    }
    chosen = choose(grid, [encoder["name"] for encoder in plan.encoders])
    print("chosen", json.dumps(chosen), flush=True)

    to_label = read_tickets(data, plan.label_split)[::plan.use_every_nth_ticket]
    for encoder in plan.encoders:
        final_models(encoder, chosen["settings"][encoder["name"]], train, to_label, tasks, plan, output / encoder["short_name"], fits)
    report = json.dumps({
        "kind": "encoder_training_no_validation_score", "plan": asdict(plan), "chosen": chosen, "grid": grid, "fits": fits,
        "n_train_tickets": len(train), "train_labels": {task.name: Counter(ticket[task.name] for ticket in train) for task in tasks},
        "labelled_split": plan.label_split, "n_labelled_tickets": len(to_label), "seconds": time.perf_counter() - started,
        "sha256": {path.name: sha256(path.read_bytes()).hexdigest() for path in (Path(__file__), *sorted(data.glob("*.jsonl")))},
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "device": torch.cuda.get_device_name() if DEVICE == "cuda" else "cpu"},
    }, indent=2) + "\n"
    for encoder in plan.encoders:
        (output / encoder["short_name"] / "report.json").write_text(report, encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--data-repo", required=True)
    parser.add_argument("--data-revision", required=True, help="Commit printed by training.upload_data.")
    parser.add_argument("--model-repo", required=True, help="Start of the private model repos' names. Each encoder's short name is added, and the repos are created if needed.")
    args = parser.parse_args()
    transformers.logging.set_verbosity_error()
    plan, api = load_plan(args.config), HfApi()
    # Checked before the paid work, not after it. The driver of a t4-small machine is not documented.
    if DEVICE != "cuda":
        raise SystemExit("no usable GPU: torch cannot see one, so this job would only waste money")
    repos = {encoder["short_name"]: f"{args.model_repo}-{encoder['short_name']}" for encoder in plan.encoders}
    for repo in repos.values():
        api.create_repo(repo, private=True, exist_ok=True)
        if not api.model_info(repo).private:
            raise SystemExit(f"refusing to train: {repo} exists and is not private")

    files = [f"{split}.jsonl" for split in ALLOWED_SPLITS if split in ("train", plan.label_split)]
    data = Path(snapshot_download(args.data_repo, repo_type="dataset", revision=args.data_revision, allow_patterns=files))
    output = Path("trained")
    run(plan, data, output)
    for short_name, repo in repos.items():
        commit = api.upload_folder(repo_id=repo, folder_path=output / short_name, commit_message=f"Encoder plan {plan.version}, data {args.data_revision[:8]}")
        print(f"{short_name} model_revision={commit.oid}", flush=True)


if __name__ == "__main__":
    main()
