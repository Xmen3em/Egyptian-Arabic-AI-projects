"""The exported clf-v1 model: same answers as the published offline predictions, and no silent change."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import eligible_records, load_records
from egy_ticket_serving.frozen_classifier import FrozenClassifier, load_frozen_classifier


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "clf-v1-manifest.json"
PREDICTIONS = ROOT / "artifacts" / "public" / "classifier-validation-v1.jsonl"


def offline_labels():
    rows = [json.loads(line) for line in PREDICTIONS.read_text(encoding="utf-8").splitlines()]
    return {(row["task"], row["scenario_id"]): row["predicted_label"] for row in rows}


def test_exported_model_gives_every_published_validation_label():
    model, expected = load_frozen_classifier(MANIFEST), offline_labels()
    validation = eligible_records(load_records(ROOT / "data" / "development-v3.json"), Split.VALIDATION)
    answers = {(task, record.scenario_id): model.predict(record.text, task)
               for record in validation for task in ("routing", "urgency")}
    assert len(answers) == 298
    assert answers == expected


def test_scores_match_scikit_learn_on_text_the_model_never_saw():
    from egy_ticket_serving.evaluation.classifier import ClassifierConfig, Settings, fit_classifier
    import yaml
    config = ClassifierConfig.model_validate(yaml.safe_load((ROOT / "configs/classifier-v1.yaml").read_text(encoding="utf-8")))
    selection = json.loads((ROOT / "artifacts/public/classifier-selection-v1.json").read_text(encoding="utf-8"))
    train = eligible_records(load_records(ROOT / "data" / "development-v3.json"), Split.TRAIN)
    texts = ["أ", "؟!", "   فيه   مسافات\tكتير\nوسطر ", "ORDER #12 متأخر!!", "zzz qqq", "😀 شكرا", "الشحنـــة"]
    model = load_frozen_classifier(MANIFEST)
    for task in ("routing", "urgency"):
        raw = selection["chosen_settings"][task]
        fitted = fit_classifier(train, task, Settings(raw["family"], tuple(raw["ngram_range"]), raw["C"]), config)
        for text, expected in zip(texts, fitted.decision_function(texts), strict=True):
            assert model.scores(text, task) == pytest.approx(dict(zip(fitted.classes_, expected)), abs=1e-9)


def test_missing_model_file_is_named_with_the_two_ways_to_fix_it(tmp_path):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8")) | {"model_file": "missing-model.json"}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing-model.json.*restore it from Git.*label_model: prompt-v1"):
        load_frozen_classifier(path, root=tmp_path)


def test_changed_model_file_is_refused(tmp_path):
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    changed = (ROOT / manifest["model_file"]).read_text(encoding="utf-8").replace('"HIGH"', '"LOW"', 1)
    (tmp_path / "model.json").write_text(changed, encoding="utf-8", newline="\n")
    (tmp_path / "manifest.json").write_text(json.dumps(manifest | {"model_file": "model.json"}), encoding="utf-8")
    with pytest.raises(ValueError, match="does not match its pinned SHA-256"):
        load_frozen_classifier(tmp_path / "manifest.json", root=tmp_path)


def test_loading_and_predicting_needs_no_training_library():
    code = (
        "import sys; from pathlib import Path; from egy_ticket_serving.frozen_classifier import load_frozen_classifier; "
        "print(load_frozen_classifier(Path('configs/clf-v1-manifest.json')).predict('test', 'urgency')); "
        "print(sorted({'sklearn', 'scipy', 'numpy', 'torch', 'transformers'} & set(sys.modules)))"
    )
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True)
    assert result.stdout.splitlines()[-1] == "[]"


def test_unknown_task_is_refused():
    assert isinstance(load_frozen_classifier(MANIFEST), FrozenClassifier)
    with pytest.raises(KeyError):
        load_frozen_classifier(MANIFEST).predict("text", "review")
