"""The 20 smoke prompts through the production app: scoring, recording, and the published v3 run."""

from hashlib import sha256
import json
from pathlib import Path

import pytest

from egy_ticket_serving.contracts.policy import PolicyCase, load_policy_cases
from evaluation import run_serving_smoke as serving_smoke
from tests.test_worker import WorkerModel, WorkerTokenizer


ROOT = Path(__file__).resolve().parents[1]


def policy_case(case_id, text, routing, urgency, status="reviewed", coverage=()):
    return PolicyCase(
        case_id=case_id, text=text, routing=routing, urgency=urgency, needs_review=False, review_reason="",
        rationale="fixture", coverage=list(coverage), review_status=status,
        reviewer_id="reviewer" if status == "reviewed" else None,
    )


def record(record_id, task, text, label):
    key = "route" if task == "routing" else "urgency"
    parsed = {key: label, "needs_review": False, "review_reason": ""} if label else None
    return {"id": record_id, "task": task, "text": text, "parsed": parsed, "error": None if label else "invalid_json"}


def test_scoring_uses_only_reviewed_labels_and_keeps_invalid_outputs_in_the_denominator():
    policy = [
        policy_case("one", "charged twice", "BILLING", "HIGH", coverage=["canonical"]),
        policy_case("two", "late parcel", "DELIVERY", "NORMAL"),
        policy_case("three", "wrong size", "RETURNS", "NORMAL"),
        policy_case("four", "draft ticket", "PRODUCT", "LOW", status="draft"),
    ]
    records = [
        record("a", "routing", "charged twice", "BILLING"),  # correct
        record("b", "routing", "late parcel", "OTHER"),  # wrong
        record("c", "routing", "wrong size", None),  # invalid output: still counted
        record("d", "routing", "draft ticket", "PRODUCT"),  # draft label: never scored
        record("e", "routing", "no such case", "OTHER"),  # no label
        record("f", "urgency", "charged twice", "LOW"),  # wrong
    ]

    summary = serving_smoke.summarize(records, policy)

    assert summary["records"] == 6
    assert summary["valid_json"] == 5
    assert summary["accuracy"] == {
        "routing": {"correct": 1, "labelled": 3, "unlabelled": 2},
        "urgency": {"correct": 0, "labelled": 1, "unlabelled": 0},
    }
    assert summary["canonical_example"]["routing"]["correct"] is True
    assert summary["canonical_example"]["urgency"]["correct"] is False
    assert summary["canonical_example"]["correct"] is False


class LoadableWorkerModel(WorkerModel):
    def to(self, device):
        return self

    def eval(self):
        return self


@pytest.fixture
def stub_model_files(monkeypatch):
    """Fake only the pinned weights and tokenizer; config, worker, app and SSE stay real."""
    import egy_ticket_serving.server.app as app_module

    monkeypatch.setattr(app_module, "verify_pinned_files", lambda manifest, config: None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: WorkerTokenizer())
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda *args, **kwargs: LoadableWorkerModel())


def test_run_records_every_prompt_with_the_identity_the_service_reports(stub_model_files, tmp_path):
    output, summary_path = tmp_path / "smoke.jsonl", tmp_path / "summary.json"

    serving_smoke.run(output, summary_path)

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert [row["id"] for row in rows] == [f"smoke_{index:02d}" for index in range(1, 21)]
    # The stub always answers with BILLING routing JSON, so every urgency answer is invalid.
    assert (summary["records"], summary["valid_json"]) == (20, 10)
    assert {row["error"] for row in rows if row["task"] == "urgency"} == {"invalid_json"}
    # Three of the ten routing prompts are labelled BILLING.
    assert summary["accuracy"]["routing"] == {"correct": 3, "labelled": 10, "unlabelled": 0}
    assert summary["accuracy"]["urgency"] == {"correct": 0, "labelled": 10, "unlabelled": 0}
    # Production settings: constrained, zero-shot, 8-row worker; nothing pinned to single-row.
    assert summary["service"]["versions"]["constrained_decoding"] is True
    assert summary["service"]["readiness"]["max_batch_size"] == 8
    assert {row["prompt_candidate"] for row in rows} == {"zero_shot"}
    assert {row["parser_version"] for row in rows} == {"review-reason-v2"}


def test_rejected_request_is_recorded_as_a_failure_not_dropped(stub_model_files, monkeypatch, tmp_path):
    from evaluation.smoke import SmokeCase

    cases = [SmokeCase(id="bad", task="routing", text="   "), SmokeCase(id="good", task="routing", text="ticket")]
    monkeypatch.setattr(serving_smoke, "load_cases", lambda: cases)

    serving_smoke.run(tmp_path / "smoke.jsonl", tmp_path / "summary.json")

    rows = [json.loads(line) for line in (tmp_path / "smoke.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["id"] for row in rows] == ["bad", "good"]
    assert "422" in rows[0]["error"] and rows[0]["parsed"] is None
    assert rows[1]["parsed"]["route"] == "BILLING"
    summary = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert (summary["records"], summary["valid_json"], summary["request_errors"]) == (2, 1, 1)


@pytest.mark.parametrize("existing", ["smoke.jsonl", "summary.json"])
def test_published_files_are_never_overwritten(existing, tmp_path):
    published = tmp_path / existing
    published.write_text("published evidence\n", encoding="utf-8")

    # No stub model here: the refusal has to come before anything is loaded.
    with pytest.raises(FileExistsError, match=existing):
        serving_smoke.run(tmp_path / "smoke.jsonl", tmp_path / "summary.json")

    assert published.read_text(encoding="utf-8") == "published evidence\n"
    assert [path.name for path in tmp_path.iterdir()] == [existing]


PUBLIC = ROOT / "artifacts/public"


def load_rows(name):
    return [json.loads(line) for line in (PUBLIC / name).read_text(encoding="utf-8").splitlines()]


def test_published_v3_counts_match_its_raw_records():
    rows = load_rows("smoke-v3.jsonl")
    summary = json.loads((PUBLIC / "smoke-v3-summary.json").read_text(encoding="utf-8"))
    prompts = json.loads((ROOT / "evaluation/smoke_prompts.json").read_text(encoding="utf-8"))

    # Recounted from raw model text, not from the runner's own parsed/valid fields.
    assert [(row["id"], row["task"], row["text"]) for row in rows] == [
        (prompt["id"], prompt["task"], prompt["text"]) for prompt in prompts
    ]
    answers = {row["id"]: json.loads(row["raw_text"]) for row in rows}
    assert len(answers) == summary["records"] == summary["valid_json"] == 20
    assert summary["invalid_json"] == summary["request_errors"] == 0

    # Canonical duplicate charge: policy says BILLING / HIGH, no review.
    assert answers["smoke_01"] == {"route": "DELIVERY", "needs_review": True, "review_reason": "multiple_intents"}
    assert answers["smoke_02"] == {"urgency": "LOW", "needs_review": False, "review_reason": ""}
    assert summary["canonical_example"]["correct"] is False

    # The six prompts whose exact text is a reviewed policy case.
    routing = {"smoke_01": "BILLING", "smoke_11": "BILLING", "smoke_17": "OTHER"}
    urgency = {"smoke_02": "HIGH", "smoke_12": "HIGH", "smoke_18": "LOW"}
    assert sum(answers[key]["route"] == label for key, label in routing.items()) == 0
    assert sum(answers[key]["urgency"] == label for key, label in urgency.items()) == 1
    assert summary["accuracy"] == {
        "routing": {"correct": 0, "labelled": 3, "unlabelled": 7},
        "urgency": {"correct": 1, "labelled": 3, "unlabelled": 7},
    }
    # That one correct urgency answer is a constant: every urgency prompt got LOW.
    assert {answers[row["id"]]["urgency"] for row in rows if row["task"] == "urgency"} == {"LOW"}


def test_published_v3_identity_matches_the_pinned_files():
    rows = load_rows("smoke-v3.jsonl")
    summary = json.loads((PUBLIC / "smoke-v3-summary.json").read_text(encoding="utf-8"))
    versions = summary["service"]["versions"]

    def digest(path):
        return sha256((ROOT / path).read_bytes()).hexdigest()

    assert summary["records_file"] == {"name": "smoke-v3.jsonl", "sha256": digest("artifacts/public/smoke-v3.jsonl")}
    assert summary["hashes"]["model_manifest_sha256"] == digest("configs/model-manifest.json")
    assert summary["hashes"]["smoke_prompts_sha256"] == digest("evaluation/smoke_prompts.json")
    assert (versions["prompt_candidate"], versions["constrained_decoding"]) == ("zero_shot", True)
    for row in rows:
        assert row["prompt_sha256"] == versions["prompt_sha256"][row["task"]]
        assert row["config_hash"] == versions["config_hash"]
        assert {key: row[key] for key in summary["hashes"]} == summary["hashes"]


def test_server_answers_match_the_transformers_generate_run():
    served, generated = load_rows("smoke-v3.jsonl"), load_rows("smoke-v2.jsonl")
    assert {row["id"]: row["raw_text"] for row in served} == {row["id"]: row["raw_text"] for row in generated}


def test_every_smoke_prompt_has_exactly_one_reviewed_label():
    policy = load_policy_cases(ROOT / "data/policy_cases.json")
    smoke_labels = load_policy_cases(ROOT / "data/smoke-labels-v1.json")
    prompts = json.loads((ROOT / "evaluation/smoke_prompts.json").read_text(encoding="utf-8"))

    assert len(smoke_labels) == 7
    assert {case.text for case in smoke_labels} == {prompt["text"] for prompt in prompts} - {case.text for case in policy}
    assert {(case.review_status, case.reviewer_id) for case in smoke_labels} == {("reviewed", "initial_user")}


# Expected labels written out by hand from the reviewed cases, in smoke_prompts.json order.
ROUTING = dict(zip([f"smoke_{n:02d}" for n in range(1, 21, 2)], [
    "BILLING", "DELIVERY", "RETURNS", "PRODUCT", "DELIVERY", "BILLING", "BILLING", "PRODUCT", "OTHER", "OTHER",
]))
URGENCY = dict(zip([f"smoke_{n:02d}" for n in range(2, 21, 2)], [
    "HIGH", "NORMAL", "NORMAL", "LOW", "LOW", "HIGH", "LOW", "HIGH", "LOW", "LOW",
]))


def test_published_rescore_matches_a_recount_from_raw_answers():
    rows = load_rows("smoke-v3.jsonl")
    report = json.loads((PUBLIC / "smoke-v3-summary-v2.json").read_text(encoding="utf-8"))
    answers = {row["id"]: json.loads(row["raw_text"]) for row in rows}

    assert sum(answers[key]["route"] == label for key, label in ROUTING.items()) == 4
    assert sum(answers[key]["urgency"] == label for key, label in URGENCY.items()) == 5
    assert report["accuracy"] == {
        "routing": {"correct": 4, "labelled": 10, "unlabelled": 0},
        "urgency": {"correct": 5, "labelled": 10, "unlabelled": 0},
    }
    assert {outcome["id"]: outcome["expected"] for outcome in report["outcomes"]} == ROUTING | URGENCY
    # LOW is the only urgency answer, so 5/10 is what a constant scores and every HIGH is missed.
    high = [outcome for outcome in report["outcomes"] if outcome["expected"] == "HIGH"]
    assert [outcome["correct"] for outcome in high] == [False, False, False]
    assert report["records_file"] == {
        "name": "smoke-v3.jsonl", "sha256": sha256((PUBLIC / "smoke-v3.jsonl").read_bytes()).hexdigest(),
    }
    assert report["canonical_example"]["correct"] is False


def test_rescoring_reads_saved_answers_and_never_overwrites(tmp_path):
    from evaluation.rescore_serving_smoke import rescore

    output = tmp_path / "rescore.json"
    records = PUBLIC / "smoke-v3.jsonl"
    rescore(records, output)
    written = output.read_bytes()
    report = json.loads(written)
    assert report["records"] == 20
    assert report["model_revision"] == "7ae557604adf67be50417f59c2c2f167def9a775"
    with pytest.raises(FileExistsError, match="rescore.json"):
        rescore(records, output)
    assert output.read_bytes() == written
