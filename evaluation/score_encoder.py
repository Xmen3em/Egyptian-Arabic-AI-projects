"""Compare the encoder's validation answers with the frozen clf-v1, by the rule fixed in docs/evidence.md (P1-08).

The answers of all seeds are pooled, so recall is the mean over seeds. Run it once: an existing report is refused.
"""

import argparse
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import yaml

from egy_ticket_serving.contracts.dataset import ScenarioRecord, Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.metrics import Prediction, quality_metrics
from evaluation.quality_audit import bootstrap, paired_difference
from evaluation.run_classifier import METRICS


def meets_success_rule(differences: dict[str, dict]) -> bool:
    """HIGH recall is above clf-v1 in the whole 95% interval, and urgency macro-F1 is not clearly below it."""
    return differences["high_recall"]["ci95"][0] > 0 and differences["urgency_macro_f1"]["ci95"][1] >= 0


def _json_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _clf_v1(path: Path, validation: Sequence[ScenarioRecord]) -> dict[str, list[Prediction]]:
    rows = [Prediction.model_validate({key: value for key, value in row.items() if key != "model"}) for row in _json_lines(path)]
    by_task = {task: [row for row in rows if row.task == task] for task in ("routing", "urgency")}
    for task, predictions in by_task.items():
        if {row.surface_id: row.gold_label for row in predictions} != {record.surface_id: getattr(record, task).value for record in validation}:
            raise ValueError(f"clf-v1/{task} is not scored on the same tickets and labels")
    return by_task


def _encoder(answers: Sequence[dict], validation: Sequence[ScenarioRecord]) -> dict[int, dict[str, list[Prediction]]]:
    by_seed = {}
    for seed in sorted({answer["seed"] for answer in answers}):
        by_seed[seed] = {}
        for task in ("routing", "urgency"):
            rows = [answer for answer in answers if answer["seed"] == seed and answer["task"] == task]
            labels = {row["surface_id"]: row["predicted_label"] for row in rows}
            if len(rows) != len(validation) or labels.keys() != {record.surface_id for record in validation}:
                raise ValueError(f"seed {seed}/{task} does not answer every validation ticket exactly once")
            by_seed[seed][task] = [
                Prediction(
                    scenario_id=record.scenario_id, surface_id=record.surface_id, script=record.script, task=task,
                    predicted_label=labels[record.surface_id], gold_label=getattr(record, task).value,
                    needs_review=record.needs_review, predicted_needs_review=False, review_reason=record.review_reason.value)
                for record in validation
            ]
    return by_seed


def _high_precision(predictions: Sequence[Prediction]) -> float:
    return quality_metrics(predictions)["per_class"]["HIGH"]["precision"]


def _call(job: tuple) -> dict:
    function, *arguments = job
    return function(*arguments)


def compare(
    answers: Sequence[dict], records: Sequence[ScenarioRecord], clf_answers: Path, *, resamples: int, bootstrap_seed: int, run: Callable = map
) -> dict:
    validation = eligible_records(records, Split.VALIDATION)
    clf_v1, by_seed = _clf_v1(clf_answers, validation), _encoder(answers, validation)
    encoder = {task: [row for tasks in by_seed.values() for row in tasks[task]] for task in ("routing", "urgency")}
    jobs = [
        *((bootstrap, encoder[task], statistic, resamples, bootstrap_seed) for task, statistic in METRICS.values()),
        *((bootstrap, clf_v1[task], statistic, resamples, bootstrap_seed) for task, statistic in METRICS.values()),
        *((paired_difference, encoder[task], clf_v1[task], statistic, resamples, bootstrap_seed) for task, statistic in METRICS.values()),
    ]
    results = iter(list(run(_call, jobs)))
    scores = {name: {metric: next(results) for metric in METRICS} for name in ("encoder", "clf_v1", "differences")}
    return {
        "kind": "validation_not_frozen_test", "success": meets_success_rule(scores["differences"]), **scores,
        "high_precision": {"encoder": _high_precision(encoder["urgency"]), "clf_v1": _high_precision(clf_v1["urgency"])},
        "per_seed": {
            seed: {**{metric: statistic(tasks[task]) for metric, (task, statistic) in METRICS.items()}, "high_precision": _high_precision(tasks["urgency"])}
            for seed, tasks in by_seed.items()
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--answers", required=True, type=Path, help="predictions.jsonl of the full run.")
    parser.add_argument("--data", type=Path, default=Path("data/development-v3.json"))
    parser.add_argument("--clf-answers", type=Path, default=Path("artifacts/public/classifier-validation-v1.jsonl"))
    parser.add_argument("--evaluation-contract", type=Path, default=Path("configs/evaluation-v1.yaml"))
    parser.add_argument("--output", required=True, type=Path, help="New report; an existing file is refused.")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to run again: {args.output} exists")
    contract = yaml.safe_load(args.evaluation_contract.read_text(encoding="utf-8"))
    with ProcessPoolExecutor() as pool:
        report = compare(
            _json_lines(args.answers), load_records(args.data), args.clf_answers,
            resamples=contract["bootstrap_resamples"], bootstrap_seed=contract["bootstrap_seed"], run=pool.map)
    report["sha256"] = {path.as_posix(): sha256(path.read_bytes()).hexdigest() for path in (args.answers, args.data, args.clf_answers, args.evaluation_contract)}
    with args.output.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(report, output, ensure_ascii=False, indent=2)
        output.write("\n")
    for metric in METRICS:
        print(metric, {name: (round(report[name][metric]["point"], 3), [round(value, 3) for value in report[name][metric]["ci95"]])
                       for name in ("encoder", "clf_v1", "differences")})
    print(f"success={report['success']}")


if __name__ == "__main__":
    main()
