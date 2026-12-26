"""Choose the human-review cut-offs on train folds, then report the frozen rule once on validation.

`choose` reads train tickets only and freezes the cut-offs with the keyword list. `report` runs the
frozen rule, exactly as the server loads it, on validation and refuses to run again once its report
exists. The rule, target and grid are fixed in docs/evidence.md.
"""

import argparse
from collections import Counter
from collections.abc import Sequence
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from typing import NamedTuple

import numpy as np
import yaml

from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.baselines import KeywordBaseline
from egy_ticket_serving.evaluation.classifier import ClassifierConfig, Settings, fit_classifier, train_folds
from egy_ticket_serving.frozen_classifier import load_frozen_classifier
from egy_ticket_serving.review_rule import load_review_rule


DATA = Path("data/development-v3.json")
CONFIG = Path("configs/classifier-v1.yaml")
SELECTION = Path("artifacts/public/classifier-selection-v1.json")
CONTRACT = Path("configs/evaluation-v1.yaml")
TARGET = 0.9
STEP = 0.01


class FoldTicket(NamedTuple):
    """What the rule sees for one held-out train ticket, and whether it is really HIGH."""

    is_high: bool
    predicted_high: bool
    keyword_high: bool
    top_probability: float
    gap: float


def keyword_model(train: Sequence[ScenarioRecord]) -> dict:
    baseline = KeywordBaseline()
    baseline.fit(train)
    return {
        "label_order": list(baseline.label_order["urgency"]),
        "keywords": {label: sorted(words) for label, words in sorted(baseline.keywords["urgency"].items())},
    }


def fold_tickets(train: Sequence[ScenarioRecord]) -> list[list[FoldTicket]]:
    """Each repeat holds every train ticket once, seen by models that were not fitted on it."""
    if any(record.split is not Split.TRAIN for record in train):
        raise ValueError("cut-offs are chosen from train records only")
    config = ClassifierConfig.model_validate(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    raw = json.loads(SELECTION.read_text(encoding="utf-8"))["chosen_settings"]["urgency"]
    settings = Settings(raw["family"], tuple(raw["ngram_range"]), raw["C"])
    folds, repeats = list(train_folds(train, config)), []
    for start in range(0, len(folds), config.folds):
        seen: dict[int, FoldTicket] = {}
        for fit, held_out in folds[start:start + config.folds]:
            fitting, held = [train[index] for index in fit], [train[index] for index in held_out]
            classifier, baseline = fit_classifier(fitting, "urgency", settings, config), KeywordBaseline()
            baseline.fit(fitting)
            table = classifier.predict_proba([record.text for record in held])
            for index, record, row, keyword in zip(held_out, held, table, baseline.predict_labels(held, "urgency"), strict=True):
                second, top = np.sort(row)[-2:]
                seen[index] = FoldTicket(
                    record.urgency.value == "HIGH", classifier.classes_[row.argmax()] == "HIGH", keyword == "HIGH",
                    float(top), float(top - second))
        repeats.append([seen[index] for index in range(len(train))])
    return repeats


def choose_cutoffs(repeats: Sequence[Sequence[FoldTicket]], target: float = TARGET) -> dict:
    """Fewest flags that reach the target; then more HIGH covered; then the lowest cut-offs."""
    high, predicted, keyword, top, gap = (np.array(column) for column in zip(*(t for repeat in repeats for t in repeat)))
    needed = ceil(target * high.sum() - 1e-9)
    always = predicted.astype(bool) | keyword.astype(bool)
    steps = [round(index * STEP, 10) for index in range(round(1 / STEP) + 1)]
    options = []
    for probability in steps:
        by_probability = always | (top < probability)
        for smallest_gap in steps:
            flagged = by_probability | (gap < smallest_gap)
            covered = int((flagged & high.astype(bool)).sum())
            if covered >= needed:
                options.append((int(flagged.sum()), -covered, probability, smallest_gap))
    flags, covered, probability, smallest_gap = min(options)
    return {
        "minimum_top_probability": probability, "minimum_gap": smallest_gap,
        "high_total": int(high.sum()), "high_covered": -covered, "tickets": len(high), "flagged": flags,
    }


def choose(args: argparse.Namespace) -> None:
    train = eligible_records(load_records(DATA), Split.TRAIN)
    repeats = fold_tickets(train)
    chosen = choose_cutoffs(repeats)
    alone = choose_cutoffs(repeats, target=0)
    rule = {
        "format": 1, "name": "review-rule-v1", "minimum_top_probability": chosen["minimum_top_probability"],
        "minimum_gap": chosen["minimum_gap"], "keyword_list": keyword_model(train),
    }
    content = (json.dumps(rule, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    inputs = {path.as_posix(): sha256(path.read_bytes()).hexdigest() for path in (DATA, CONFIG, SELECTION)}
    with args.rule.open("xb") as output:
        output.write(content)
    _write_new(args.manifest, {
        "name": "review-rule-v1", "rule_file": args.rule.as_posix(), "rule_sha256": sha256(content).hexdigest(),
        "uses": "urgency scores of clf-v1", "train_scenarios": len(train), "source_sha256": inputs,
    })
    _write_new(args.output, {
        "kind": "train_folds_only", "target_high_covered": TARGET, "step": STEP, "repeats": len(repeats),
        "chosen": chosen, "without_cutoffs": alone,
        "per_repeat": [
            {"high_covered": sum(_flagged(t, chosen) for t in repeat if t.is_high), "high_total": sum(t.is_high for t in repeat),
             "flagged": sum(_flagged(t, chosen) for t in repeat), "tickets": len(repeat)} for repeat in repeats],
        "sha256": inputs,
    })
    print(f"minimum_top_probability={chosen['minimum_top_probability']} minimum_gap={chosen['minimum_gap']}")
    for name, result in (("without cut-offs", alone), ("chosen", chosen)):
        print(f"{name}: high covered {result['high_covered'] / result['high_total']:.3f}, all tickets flagged {result['flagged'] / result['tickets']:.3f}")


def _flagged(ticket: FoldTicket, cutoffs: dict) -> bool:
    return (ticket.predicted_high or ticket.keyword_high or ticket.top_probability < cutoffs["minimum_top_probability"]
            or ticket.gap < cutoffs["minimum_gap"])


def _write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(value, output, ensure_ascii=False, indent=2)
        output.write("\n")


def _share(flags: Sequence[bool], picked: Sequence[bool], resamples: int, seed: int) -> dict:
    """Share of the picked tickets that are flagged, with a bootstrap interval over all scenarios."""
    flagged, chosen = np.array(flags, dtype=bool), np.array(picked, dtype=bool)
    draws = np.random.default_rng(seed).integers(0, len(flagged), (resamples, len(flagged)))
    totals = chosen[draws].sum(axis=1)
    values = (flagged & chosen)[draws].sum(axis=1)[totals > 0] / totals[totals > 0]
    return {"count": int((flagged & chosen).sum()), "of": int(chosen.sum()), "share": float((flagged & chosen).sum() / chosen.sum()),
            "ci95": [float(value) for value in np.quantile(values, [0.025, 0.975])]}


def report(args: argparse.Namespace) -> None:
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    resamples, seed = contract["bootstrap_resamples"], contract["bootstrap_seed"]
    classifier, rule = load_frozen_classifier(), load_review_rule()
    validation = eligible_records(load_records(DATA), Split.VALIDATION)
    rows = []
    for record in validation:
        scores = classifier.scores(record.text, "urgency")
        triggers = rule.triggers(record.text, scores)
        rows.append({"scenario_id": record.scenario_id, "gold_urgency": record.urgency.value, "gold_needs_review": record.needs_review,
                     "predicted_urgency": max(scores, key=scores.get), "needs_review": bool(triggers), "review_triggers": triggers})
    flags, high = [row["needs_review"] for row in rows], [row["gold_urgency"] == "HIGH" for row in rows]
    covered = _share(flags, high, resamples, seed)
    result = {
        "kind": "validation_not_frozen_test", "target_high_covered": TARGET, "target_met": covered["share"] >= TARGET,
        "high_caught_or_flagged": covered, "all_tickets_flagged": _share(flags, [True] * len(rows), resamples, seed),
        "high_predicted_high": sum(row["predicted_urgency"] == "HIGH" and is_high for row, is_high in zip(rows, high, strict=True)),
        "policy_review_tickets_flagged": _share(flags, [row["gold_needs_review"] for row in rows], resamples, seed),
        "tickets_per_trigger": dict(Counter(trigger for row in rows for trigger in row["review_triggers"])),
        "cutoffs": {"minimum_top_probability": rule.minimum_top_probability, "minimum_gap": rule.minimum_gap},
        "frozen_sha256": {"classifier": classifier.manifest["model_sha256"], "rule": rule.manifest["rule_sha256"]},
        "bootstrap": {"unit": "scenario_id", "resamples": resamples, "seed": seed},
        "data_sha256": sha256(DATA.read_bytes()).hexdigest(),
    }
    _write_new(args.output, result)
    with args.flags.open("x", encoding="utf-8", newline="\n") as output:
        output.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(json.dumps(result, indent=1))


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    choosing = commands.add_parser("choose", help="Choose and freeze the cut-offs from train folds.")
    choosing.add_argument("--rule", required=True, type=Path)
    choosing.add_argument("--manifest", required=True, type=Path)
    reporting = commands.add_parser("report", help="Report the frozen rule once on validation.")
    reporting.add_argument("--flags", required=True, type=Path, help="New per-ticket file.")
    for command in (choosing, reporting):
        command.add_argument("--output", required=True, type=Path, help="New report; existing files are refused.")
    args = parser.parse_args(argv)
    outputs = [args.output, *([args.rule, args.manifest] if args.command == "choose" else [args.flags])]
    if existing := [str(path) for path in outputs if path.exists()]:
        parser.error(f"refusing to run again: {existing} already exist")
    (choose if args.command == "choose" else report)(args)


if __name__ == "__main__":
    main()
