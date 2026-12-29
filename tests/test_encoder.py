"""The encoder job: what is uploaded, what the job may read, how it chooses, and what counts as a win.

The end-to-end test trains a tiny random BERT, so it checks the steps and says nothing about quality.
"""

from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from transformers import AutoModelForSequenceClassification, AutoTokenizer, BertConfig, BertModel, BertTokenizerFast
import yaml

from egy_ticket_serving.contracts.dataset import Split
from egy_ticket_serving.datasets.manifest import dump_records, eligible_records, load_records
from egy_ticket_serving.evaluation.classifier import train_folds
from evaluation.score_encoder import compare, meets_success_rule
from training import finetune_encoder as job
from training.upload_data import split_files, upload


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "development-v3.json"
CLF_ANSWERS = ROOT / "artifacts" / "public" / "classifier-validation-v1.jsonl"


@pytest.fixture(scope="module")
def records():
    return load_records(DATA)


@pytest.fixture
def uploaded(records, tmp_path):
    folder = tmp_path / "uploaded"
    folder.mkdir()
    for name, content in split_files(records).items():
        (folder / name).write_text(content, encoding="utf-8", newline="\n")
    return folder


@pytest.fixture
def tiny_encoders(tmp_path):
    letters = sorted({letter for record in load_records(DATA) for letter in job.clean(record.text).lower() if letter.strip()})
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *letters, *(f"##{letter}" for letter in letters)]
    config = BertConfig(vocab_size=len(vocabulary), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=16)
    encoders = []
    for short_name in ("one", "two"):
        folder = tmp_path / f"tiny-encoder-{short_name}"
        folder.mkdir()
        (folder / "vocab.txt").write_text("\n".join(vocabulary), encoding="utf-8", newline="\n")
        BertTokenizerFast(vocab=str(folder / "vocab.txt")).save_pretrained(folder)
        BertModel(config).save_pretrained(folder)
        encoders.append({"name": folder.as_posix(), "short_name": short_name, "revision": None, "license": "mit", "license_terms": "MIT."})
    return encoders


def tiny_plan(encoders, **changes):
    plan = job.load_plan(ROOT / "configs" / "encoder-smoke-v1.yaml")
    return replace(plan, encoders=encoders, epochs=[1], use_every_nth_ticket=10, **changes)


def test_upload_holds_every_train_and_validation_ticket_and_nothing_else(records):
    files = split_files(records)
    assert files.keys() == {"train.jsonl", "validation.jsonl"}
    for split, count in ((Split.TRAIN, 233), (Split.VALIDATION, 149)):
        rows = [json.loads(line) for line in files[f"{split.value}.jsonl"].splitlines()]
        assert {row["surface_id"] for row in rows} == {record.surface_id for record in eligible_records(records, split)}
        assert len(rows) == count and {row["split"] for row in rows} == {split.value}


@pytest.mark.parametrize("locked", [Split.TEST, Split.EXTERNAL])
def test_upload_refuses_a_dataset_with_a_locked_ticket(records, locked):
    with pytest.raises(ValueError, match=locked.value):
        split_files([*records[:-1], records[-1].model_copy(update={"split": locked})])


@pytest.mark.parametrize("locked", [Split.TEST, Split.EXTERNAL])
def test_upload_command_never_reaches_hugging_face_with_a_locked_ticket(records, locked, tmp_path):
    path = tmp_path / "data.json"
    path.write_text(dump_records([*records[:-1], records[-1].model_copy(update={"split": locked})]), encoding="utf-8")
    with pytest.raises(ValueError, match=locked.value):
        upload(path, "someone/tickets", api=None)


def test_upload_refuses_a_public_repo():
    calls = []
    api = SimpleNamespace(
        create_repo=lambda *_, **options: calls.append(options), create_commit=lambda *_, **__: calls.append("uploaded"),
        repo_info=lambda *_, **__: SimpleNamespace(private=False))
    with pytest.raises(SystemExit, match="not private"):
        upload(DATA, "someone/tickets", api=api)
    assert [call["private"] for call in calls] == [True]


@pytest.mark.parametrize("split", ["test", "external"])
def test_job_refuses_to_read_a_locked_split(uploaded, split):
    with pytest.raises(ValueError, match="only train and validation"):
        job.read_tickets(uploaded, split)


def test_job_refuses_a_locked_ticket_inside_an_allowed_file(uploaded):
    path = uploaded / "train.jsonl"
    path.write_text(path.read_text(encoding="utf-8").replace('"split": "train"', '"split": "test"', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="holds a ticket of another split"):
        job.read_tickets(uploaded, "train")


def test_job_uses_the_same_folds_as_clf_v1(records, uploaded):
    train = eligible_records(records, Split.TRAIN)
    clf_v1 = list(train_folds(train, SimpleNamespace(folds=5, fold_seeds=[1, 2, 3])))
    tickets = job.read_tickets(uploaded, "train")
    assert [(list(fit), list(held_out)) for seed in (1, 2, 3) for fit, held_out in job.folds(tickets, 5, seed)] == clf_v1


def test_cleaning_removes_tatweel_and_vowel_marks_only():
    assert job.clean("الـ order أصلًا قُيدت، el 7esab?") == "ال order أصلا قيدت، el 7esab?"


def test_best_setting_has_the_highest_mean_and_the_first_listed_one_breaks_a_tie():
    rows = [{"encoder": "a", "epochs": 5, "macro_f1": 0.5}, {"encoder": "a", "epochs": 10, "macro_f1": 0.6}, {"encoder": "a", "epochs": 15, "macro_f1": 0.6}]
    assert job.best(rows)["epochs"] == 10


def test_encoder_is_chosen_by_its_mean_over_both_tasks_and_each_keeps_its_own_best_settings():
    grid = {
        "routing": [{"encoder": "a", "macro_f1": 0.9}, {"encoder": "b", "macro_f1": 0.6}],
        "urgency": [{"encoder": "a", "macro_f1": 0.3}, {"encoder": "b", "macro_f1": 0.7}],
    }
    assert job.choose(grid, ["a", "b"]) == {"encoder": "b", "settings": {
        "a": {"routing": grid["routing"][0], "urgency": grid["urgency"][0]},
        "b": {"routing": grid["routing"][1], "urgency": grid["urgency"][1]},
    }}


@pytest.mark.parametrize("config", ["encoder-v1.yaml", "encoder-smoke-v1.yaml"])
def test_every_model_card_states_the_license_of_its_own_base_model(config):
    plan = job.load_plan(ROOT / "configs" / config)
    settings = {task: {"learning_rate": 2e-5, "epochs": 5, "macro_f1": 0.5} for task in job.TASKS}
    cards = {encoder["name"]: job.model_card(plan, encoder, settings, 233) for encoder in plan.encoders}
    details = {name: yaml.safe_load(card.split("---")[1]) for name, card in cards.items()}
    assert {name: detail["base_model"] for name, detail in details.items()} == {name: name for name in cards}
    assert details["CAMeL-Lab/bert-base-arabic-camelbert-da"]["license"] == "apache-2.0"
    marbert = details["UBC-NLP/MARBERTv2"]
    assert (marbert["license"], marbert["license_name"]) == ("other", "research-only")
    assert marbert["license_link"] in cards["UBC-NLP/MARBERTv2"].split("---", 2)[2]


def answers_in(folder):
    return [json.loads(line) for line in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines()]


def test_smoke_job_gives_each_encoder_a_final_model_without_the_validation_file(uploaded, tiny_encoders, tmp_path):
    (uploaded / "validation.jsonl").unlink()
    output = tmp_path / "model"
    job.run(tiny_plan(tiny_encoders), uploaded, output)

    tickets = job.read_tickets(uploaded, "train")[::10]
    assert {folder.name for folder in output.iterdir()} == {"one", "two"}
    for encoder in tiny_encoders:
        folder = output / encoder["short_name"]
        answers = answers_in(folder)
        assert len(answers) == len(tickets) * 2
        assert not any("text" in answer or "gold_label" in answer for answer in answers)
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        assert len(report["fits"]) == 2 * (2 * 2 + 2)  # for each encoder and task: two folds and one final training
        card = (folder / "README.md").read_text(encoding="utf-8")
        assert "not a usable model" in card and encoder["name"] in card
        for task in job.TASKS:
            model = AutoModelForSequenceClassification.from_pretrained(folder / task).eval()
            reloaded = job.answer(model, AutoTokenizer.from_pretrained(folder / task), [ticket["text"] for ticket in tickets], 128)
            assert reloaded == [answer["predicted_label"] for answer in answers if answer["task"] == task]


def test_full_job_labels_validation_once_per_seed_and_trains_on_no_validation_ticket(uploaded, tiny_encoders, tmp_path, monkeypatch):
    trained_on = set()
    fine_tune = job.fine_tune

    def watched(encoder, tickets, *arguments):
        trained_on.update(ticket["split"] for ticket in tickets)
        return fine_tune(encoder, tickets, *arguments)

    monkeypatch.setattr(job, "fine_tune", watched)
    output = tmp_path / "model"
    job.run(tiny_plan(tiny_encoders, label_split="validation", final_seeds=[11, 12]), uploaded, output)
    expected = sorted((seed, task, ticket["surface_id"]) for seed in (11, 12) for task in job.TASKS
                      for ticket in job.read_tickets(uploaded, "validation")[::10])
    for encoder in tiny_encoders:
        assert sorted((answer["seed"], answer["task"], answer["surface_id"]) for answer in answers_in(output / encoder["short_name"])) == expected
    assert trained_on == {"train"}


def interval(low, high):
    return {"ci95": [low, high]}


@pytest.mark.parametrize(("high_recall", "urgency_macro_f1", "wins"), [
    (interval(0.01, 0.3), interval(-0.1, 0.1), True),
    (interval(0.0, 0.3), interval(0.0, 0.1), False),
    (interval(-0.1, 0.3), interval(0.0, 0.1), False),
    (interval(0.1, 0.3), interval(-0.4, -0.2), False),
])
def test_encoder_wins_only_when_the_whole_high_recall_interval_is_above_zero(high_recall, urgency_macro_f1, wins):
    assert meets_success_rule({"high_recall": high_recall, "urgency_macro_f1": urgency_macro_f1}) is wins


def answers_like_clf_v1(seeds, change=lambda seed, row: row["predicted_label"]):
    rows = [json.loads(line) for line in CLF_ANSWERS.read_text(encoding="utf-8").splitlines()]
    return [{"seed": seed, "task": row["task"], "surface_id": row["surface_id"], "predicted_label": change(seed, row)}
            for seed in seeds for row in rows]


def test_the_same_answers_as_clf_v1_are_no_win(records):
    report = compare(answers_like_clf_v1([11, 12]), records, CLF_ANSWERS, resamples=50, bootstrap_seed=2026)
    assert report["success"] is False
    assert report["encoder"]["high_recall"]["point"] == pytest.approx(24 / 34)
    assert report["differences"]["high_recall"] == {"point": 0, "ci95": [0, 0], "resamples_with_defined_value": 50}


def test_recall_is_the_mean_over_seeds_and_not_the_best_seed(records):
    def one_perfect_seed(seed, row):
        return row["gold_label"] if seed == 11 else row["predicted_label"]

    report = compare(answers_like_clf_v1([11, 12], one_perfect_seed), records, CLF_ANSWERS, resamples=50, bootstrap_seed=2026)
    assert report["encoder"]["high_recall"]["point"] == pytest.approx((1 + 24 / 34) / 2)
    assert {seed: values["high_recall"] for seed, values in report["per_seed"].items()} == {11: 1.0, 12: pytest.approx(24 / 34)}


def test_scoring_refuses_a_missing_answer(records):
    with pytest.raises(ValueError, match="every validation ticket"):
        compare(answers_like_clf_v1([11, 12])[:-1], records, CLF_ANSWERS, resamples=50, bootstrap_seed=2026)


@pytest.mark.parametrize(("encoder", "high_found_per_seed"), [("marbertv2", [24, 31, 29, 24, 29]), ("camelbert-da", [25, 23, 22, 22, 25])])
def test_published_result_is_no_win_and_repeats_from_the_published_answers(records, encoder, high_found_per_seed):
    public = ROOT / "artifacts" / "public"
    answers_file = public / f"encoder-validation-{encoder}-v1.jsonl"
    report = json.loads((public / f"encoder-comparison-{encoder}-v1.json").read_text(encoding="utf-8"))
    high = {record.surface_id for record in eligible_records(records, Split.VALIDATION) if record.urgency.value == "HIGH"}
    answers = [json.loads(line) for line in answers_file.read_text(encoding="utf-8").splitlines()]
    found = [
        sum(row["surface_id"] in high and row["predicted_label"] == "HIGH" for row in answers if row["task"] == "urgency" and row["seed"] == seed)
        for seed in range(11, 16)
    ]
    assert found == high_found_per_seed
    assert report["encoder"]["high_recall"]["point"] == pytest.approx(sum(found) / (5 * len(high)))
    assert report["success"] is False
    assert report["sha256"][answers_file.relative_to(ROOT).as_posix()] == sha256(answers_file.read_bytes()).hexdigest()
