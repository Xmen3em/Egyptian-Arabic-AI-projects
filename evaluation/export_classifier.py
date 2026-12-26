"""Export clf-v1 to one plain JSON file, once, for the server to load.

clf-v1 was published as code, data and settings, not as a model file. This command fits it one
last time from those frozen inputs and refuses to write anything unless:

- the data, grid, and selection are the exact files behind the published comparison; and
- the fitted model repeats all published validation predictions.
"""

import argparse
from collections.abc import Sequence
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

import yaml

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.evaluation.classifier import TASK_LABELS, ClassifierConfig, Settings, fit_classifier
from egy_ticket_serving.frozen_classifier import FrozenClassifier


DATA = Path("data/development-v3.json")
CONFIG = Path("configs/classifier-v1.yaml")
SELECTION = Path("artifacts/public/classifier-selection-v1.json")
COMPARISON = Path("artifacts/public/classifier-comparison-v1.json")
PREDICTIONS = Path("artifacts/public/classifier-validation-v1.jsonl")
SOURCE = {"tag": "clf-v1", "commit": "a6b9901dbf1cd6dec5412097a222067b71d170ff"}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, type=Path, help="New model file; an existing file is refused.")
    parser.add_argument("--manifest", required=True, type=Path, help="New manifest; an existing file is refused.")
    args = parser.parse_args(argv)
    if existing := [str(path) for path in (args.model, args.manifest) if path.exists()]:
        parser.error(f"refusing to overwrite {existing}")

    published = json.loads(COMPARISON.read_text(encoding="utf-8"))["sha256"]
    for path in (DATA, CONFIG, SELECTION):
        if sha256(path.read_bytes()).hexdigest() != published[path.as_posix()]:
            raise SystemExit(f"{path} is not the file behind the published clf-v1 scores")
    config = ClassifierConfig.model_validate(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))
    chosen = json.loads(SELECTION.read_text(encoding="utf-8"))["chosen_settings"]
    records = load_records(DATA)
    train, validation = eligible_records(records, Split.TRAIN), eligible_records(records, Split.VALIDATION)
    tasks = {}
    for task in TASK_LABELS:
        settings = Settings(chosen[task]["family"], tuple(chosen[task]["ngram_range"]), chosen[task]["C"])
        fitted = fit_classifier(train, task, settings, config)
        features, classifier = fitted.named_steps["features"], fitted.named_steps["classifier"]
        tasks[task] = {
            "classes": classifier.classes_.tolist(), "ngram_range": list(settings.ngram_range),
            "intercept": classifier.intercept_.tolist(), "ngrams": features.get_feature_names_out().tolist(),
            "idf": features.idf_.tolist(), "weights": classifier.coef_.T.tolist(),
        }
    raw = {"format": 1, "name": "clf-v1", "analyzer": "char_wb", "tasks": tasks}

    model = FrozenClassifier(raw, {})
    rows = [json.loads(line) for line in PREDICTIONS.read_text(encoding="utf-8").splitlines()]
    texts = {record.scenario_id: record.text for record in validation}
    if wrong := sum(model.predict(texts[row["scenario_id"]], row["task"]) != row["predicted_label"] for row in rows):
        raise SystemExit(f"{wrong} of {len(rows)} predictions differ from the published ones; nothing was written")

    content = (json.dumps(raw, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
    with args.model.open("xb") as output:
        output.write(content)
    manifest = {
        "name": "clf-v1", "model_file": args.model.as_posix(), "model_sha256": sha256(content).hexdigest(),
        "source": SOURCE, "train_scenarios": len(train), "predicts": list(TASK_LABELS), "predicts_human_review": False,
        "source_sha256": {path.as_posix(): published[path.as_posix()] for path in (DATA, CONFIG, SELECTION)},
        "exported_with": {"scikit-learn": version("scikit-learn")},
    }
    with args.manifest.open("x", encoding="utf-8", newline="\n") as output:
        json.dump(manifest, output, indent=2)
        output.write("\n")
    print(f"published predictions repeated: {len(rows)}/{len(rows)} model_bytes={len(content)} sha256={manifest['model_sha256']}")


if __name__ == "__main__":
    main()
