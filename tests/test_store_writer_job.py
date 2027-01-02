"""The paid job that lets a language model write drafts, and the files that go to it and come back.

The model here is tiny and random, so these tests check the steps and say nothing about quality.
"""

import json
from pathlib import Path
import re

import pytest
import torch
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from egy_ticket_serving.assistant.prompt import load_writer_prompts, messages_sha256
from egy_ticket_serving.config import get_settings, override_settings
from evaluation import store_job_files as files
from evaluation import store_writer_job as job
from evaluation.run_store_writer import load_lines
from evaluation.store_tickets import SMALL_JOB, load_choice, load_store_tickets


ROOT = Path(__file__).resolve().parents[1]
GOOD = json.dumps({
    "summary": "العميل بيسأل عن الأوردر.", "reply": "أهلًا بحضرتك. زميل هيراجع الموضوع ويرد على حضرتك.",
    "policy_ids": [], "missing_information": []}, ensure_ascii=False)


@pytest.fixture(scope="module")
def requests(tmp_path_factory):
    """The file of the small job, as the command writes it."""
    path = tmp_path_factory.mktemp("requests") / "requests.jsonl"
    files.main(["prepare", "--tickets", str(SMALL_JOB), "--runs", *files.RUNS, "--output", str(path)])
    return path


@pytest.fixture(scope="module")
def rows(requests):
    return job.read_requests(requests)


@pytest.fixture(scope="module")
def tokenizer():
    model = get_settings().model
    return AutoTokenizer.from_pretrained(model.model_id, revision=model.revision, local_files_only=True)


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=151936, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)).eval()


# What goes to the job

def test_the_file_of_the_small_job_holds_each_ticket_once_for_each_run(rows):
    chosen = load_choice(load_store_tickets(), SMALL_JOB).ids
    assert [(row["run"], row["ticket_id"]) for row in rows] == [(run, ticket) for run in files.RUNS for ticket in chosen]
    assert list(files.RUNS) == ["rules-plain", "examples-plain", "rules-json", "examples-json"]


def test_a_request_holds_the_prompt_and_everything_that_replay_asks_back(rows):
    prompts = load_writer_prompts()
    for row in rows:
        prompt, way = row["run"].split("-")
        assert [message["role"] for message in row["messages"]] == ["system", "user"]
        assert (prompts.examples_title in row["messages"][0]["content"]) == (prompt == "examples")
        assert row["messages_sha256"] == messages_sha256(row["messages"]) and re.fullmatch("[0-9a-f]{64}", row["input_sha256"])
        assert (row["schema"] is not None) == (way == "json")
        assert row["max_new_tokens"] == get_settings().assistant.max_writer_tokens


def test_all_93_tickets_are_prepared_when_no_choice_is_given(tmp_path):
    path = tmp_path / "all.jsonl"
    with override_settings(assistant={"max_writer_tokens": 99}):
        files.main(["prepare", "--runs", "rules-plain", "--output", str(path)])
    rows = job.read_requests(path)
    assert len(rows) == 93 and {row["max_new_tokens"] for row in rows} == {99}


# The job itself

def test_the_job_pins_every_package_and_uses_the_versions_that_were_tried_here():
    header = (ROOT / "evaluation/store_writer_job.py").read_text(encoding="utf-8").split("# ///")[1]
    pinned = dict(re.findall(r'"([a-z_]+)==([\d.]+)"', header))
    assert pinned.keys() == {"torch", "transformers", "huggingface_hub", "xgrammar"} and header.count("==") == 4
    lock = (ROOT / "requirements-model.lock").read_text(encoding="utf-8")
    assert f"torch=={pinned['torch']} " in lock and f"transformers=={pinned['transformers']} " in lock
    assert "egy_ticket_serving" not in (ROOT / "evaluation/store_writer_job.py").read_text(encoding="utf-8")


def test_the_models_are_pinned_with_both_end_tokens():
    qwen = job.MODELS["Qwen/Qwen3.5-4B"]
    assert (qwen.revision, qwen.end_tokens) == ("851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", (248046, 248044))
    small, pinned = job.MODELS["Qwen/Qwen2.5-0.5B-Instruct"], get_settings().model
    assert (small.revision, small.end_tokens) == (pinned.revision, pinned.eos_token_ids)


def test_a_reply_that_reaches_the_longest_length_is_marked_as_cut_off(tiny, tokenizer, rows):
    reply = job.Writer(tiny, tokenizer, end_tokens=(151645, 151643)).write(rows[0] | {"max_new_tokens": 5})
    assert reply["cut_off"] is True and reply["new_tokens"] == 5 and isinstance(reply["raw"], str)
    assert reply["prompt_tokens"] > 1000 and reply["seconds"] > 0


def test_a_reply_ends_at_any_of_the_end_tokens_and_does_not_show_it(tiny, tokenizer, rows):
    request = rows[0] | {"max_new_tokens": 3}
    inputs = tokenizer.apply_chat_template(request["messages"], add_generation_prompt=True, return_tensors="pt", return_dict=True)
    with torch.inference_mode():
        first = tiny(**inputs).logits[0, -1].argmax().item()  # what this model writes first
    for end_tokens in ((first, 1), (1, first)):
        reply = job.Writer(tiny, tokenizer, end_tokens).write(request)
        assert reply["cut_off"] is False and reply["new_tokens"] == 1 and reply["end_token"] == first


def test_the_settings_that_come_with_a_model_do_not_change_the_replies(tiny, tokenizer, rows):
    tiny.generation_config.repetition_penalty = 9.0
    writer = job.Writer(tiny, tokenizer, end_tokens=(151645, 151643))
    assert writer.model.generation_config.repetition_penalty in (None, 1.0) and writer.model.generation_config.do_sample is False


def answers(rows, write, seconds_left=lambda: 1000):
    printed = []
    job.answer_all(rows, write, printed.append, seconds_left)
    return printed


def good_reply(request):
    return {"raw": GOOD, "cut_off": False, "seconds": 2.0, "prompt_tokens": 1500, "new_tokens": 100, "end_token": 248046}


def test_one_failed_ticket_does_not_stop_the_others_and_its_error_is_written_down(rows):
    def write(request):
        if request["ticket_id"] == rows[1]["ticket_id"]:
            raise RuntimeError("out of memory")
        return good_reply(request)

    printed = answers(rows[:3], write)
    assert [row["ticket_id"] for row in printed] == [row["ticket_id"] for row in rows[:3]]
    assert printed[1]["error"] == "RuntimeError: out of memory" and "raw" not in printed[1]
    assert printed[0]["raw"] == printed[2]["raw"] == GOOD and "error" not in printed[0]
    assert all(row["input_sha256"] == asked["input_sha256"] and row["run"] == asked["run"] for row, asked in zip(printed, rows))


def test_no_new_reply_starts_when_the_time_is_over_and_the_rest_is_written_down(rows):
    left = iter([100, -1, -2])
    printed = answers(rows[:3], good_reply, lambda: next(left))
    assert "raw" in printed[0] and all("time" in row["error"] for row in printed[1:])


# What comes back

def log_of(rows, write=good_reply, **start):
    """What the job prints, with other lines around it, as in the log of a real job."""
    lines = ["Installed 40 packages in 1.2s", job.marked({"kind": "start", "model": "stand-in", "load_seconds": 9.5} | start)]
    job.answer_all(rows, write, lambda row: lines.append("2027-01-02T10:00:00Z " + job.marked({"kind": "reply"} | row)), lambda: 1000)
    lines += [job.marked({"kind": "end", "peak_memory_gb": 9.1}), "bye"]
    return "\n".join(lines) + "\n"


def read(tmp_path, log, requests, *more):
    path, folder = tmp_path / "job.log", tmp_path / "read"
    path.write_text(log, encoding="utf-8")
    files.main(["read", "--log", str(path), "--requests", str(requests), "--folder", str(folder), *more])
    return folder


def test_a_log_holds_only_plain_letters_and_gives_back_the_same_arabic(rows):
    line = job.marked({"kind": "reply", "raw": "أهلًا\n\u2028بحضرتك"})
    assert line.isascii() and "\n" not in line
    [back] = files.read_log("noise\n" + line)
    assert back["raw"] == "أهلًا\n\u2028بحضرتك"


def test_the_log_becomes_one_file_for_each_run_that_replay_can_read(tmp_path, rows, requests):
    folder = read(tmp_path, log_of(rows), requests)
    assert {path.name for path in folder.iterdir()} == {"job.json", *(f"{run}.jsonl" for run in files.RUNS)}
    from evaluation import run_store_writer
    lines, report = tmp_path / "lines.jsonl", tmp_path / "report.json"
    run_store_writer.main([
        "replay", "--writer", "stand-in", "--raw", str(folder / "rules-json.jsonl"), "--output", str(lines), "--report", str(report)])
    chosen = {row["ticket_id"] for row in rows}
    assert {line.ticket_id for line in load_lines(lines) if line.raw} == chosen
    assert json.loads((folder / "job.json").read_text(encoding="utf-8"))["start"]["load_seconds"] == 9.5


@pytest.mark.parametrize("change, problem", [
    (lambda log: log + log.splitlines()[2] + "\n", "twice"),
    (lambda log: log.replace("SV-011", "SV-001", 1), "not asked"),
    (lambda log: log.replace('"kind": "start"', '"kind": "begin"'), "start"),
])
def test_a_log_that_does_not_fit_the_requests_is_refused(tmp_path, rows, requests, change, problem):
    with pytest.raises(ValueError, match=problem):
        read(tmp_path, change(log_of(rows)), requests)
    assert not (tmp_path / "read").exists()


def report_of(tmp_path, log, requests, *more):
    folder = read(tmp_path, log, requests, *more)
    lines, report = tmp_path / "lines.jsonl", tmp_path / "report.json"
    files.main(["report", "--folder", str(folder), "--lines", str(lines), "--report", str(report)])
    return [json.loads(line) for line in lines.read_text(encoding="utf-8").splitlines()], json.loads(report.read_text(encoding="utf-8"))


def test_the_report_counts_each_run_alone_and_keeps_what_failed(tmp_path, rows, requests):
    first, second, third, fourth = [row["ticket_id"] for row in rows[:4]]
    bad = {
        first: {"raw": "I cannot help."}, second: {"raw": GOOD[:30], "cut_off": True},
        third: {"raw": GOOD.replace("زميل", "خلال 90 يوم زميل")}}

    def write(request):
        if request["run"] == "rules-plain" and request["ticket_id"] == fourth:
            raise MemoryError("none left")
        changed = bad.get(request["ticket_id"], {}) if request["run"] == "rules-plain" else {}
        return good_reply(request) | changed

    lines, report = report_of(tmp_path, log_of(rows, write), requests)
    plain = report["runs"]["rules-plain"]
    assert plain["drafts"] == {
        "asked": 12, "job_failed": 1, "passed": 8, "refused": 3, "saw_danger": 0, "cut_off": 1, "valid_format": 9}
    assert plain["refused_by_reason"] == {"format": 2, "no_source in reply": 1}
    assert report["runs"]["examples-json"]["drafts"]["passed"] == 12
    assert plain["seconds"] == {"median": 2.0, "longest": 2.0, "total": 22.0} and plain["new_tokens"]["total"] == 1100
    assert len(lines) == 48 and report["tickets"]["unread_drafts"] == 12
    assert "nothing about quality" in report["warning"]
    assert report == files.build_report(lines, report["job"])


def test_the_report_has_the_cost_by_the_list_price_and_what_the_limits_need(tmp_path, rows, requests):
    _, report = report_of(tmp_path, log_of(rows), requests, "--paid", "job-1", "l4x1", "414", "0.80")
    # Every started minute counts, so 414 seconds are 7 minutes.
    assert report["job"]["paid"] == {
        "job_id": "job-1", "flavor": "l4x1", "running_seconds": 414, "billed_minutes": 7, "usd_per_hour": 0.8, "usd": 0.0933,
        "usd_is": "computed from the list price, not an invoice"}
    draft = json.loads(GOOD)
    assert report["runs"]["rules-plain"]["longest_characters"] == {"reply": len(draft["reply"]), "summary": len(draft["summary"])}
    assert report["runs"]["rules-plain"]["tokens_per_second"] == 50


def test_a_trial_that_cost_nothing_says_so(tmp_path, rows, requests):
    _, report = report_of(tmp_path, log_of(rows, lambda request: good_reply(request) | {"raw": "?"}), requests)
    assert report["job"]["paid"] is None and report["runs"]["rules-plain"]["longest_characters"] is None


def test_a_reply_that_never_came_back_is_a_failed_job(tmp_path, rows, requests):
    _, report = report_of(tmp_path, log_of(rows[:20]), requests)  # the job was stopped
    assert report["runs"]["rules-plain"]["drafts"]["job_failed"] == 0
    assert report["runs"]["examples-plain"]["drafts"]["job_failed"] == 4
    assert report["runs"]["rules-json"]["drafts"]["job_failed"] == 12 and report["runs"]["rules-json"]["seconds"] is None


def test_an_existing_file_is_never_overwritten(tmp_path, rows, requests):
    existing = tmp_path / "file"
    existing.write_text("old", encoding="utf-8")
    log = tmp_path / "job.log"
    log.write_text(log_of(rows), encoding="utf-8")
    for arguments in (
        ["prepare", "--runs", "rules-plain", "--output", str(existing)],
        ["read", "--log", str(log), "--requests", str(requests), "--folder", str(existing)],
        ["count", "--output", str(existing)],
    ):
        with pytest.raises(SystemExit) as refused:
            files.main(arguments)
        assert refused.value.code == 2 and existing.read_text(encoding="utf-8") == "old"


def test_the_published_report_of_the_small_job_can_be_counted_again():
    lines = [json.loads(line) for line in (ROOT / "artifacts/public/store-small-job-v1.jsonl").read_text(encoding="utf-8").splitlines()]
    published = json.loads((ROOT / "artifacts/public/store-small-job-v1.json").read_text(encoding="utf-8"))
    assert published == files.build_report(lines, published["job"])
    assert published["tickets"]["ids"] == list(load_choice(load_store_tickets(), SMALL_JOB).ids)


# The length of a prompt

def test_the_tokens_of_every_prompt_are_counted_for_each_model():
    def count(messages):
        return sum(len(message["content"]) for message in messages)

    report = files.count_tokens({"one": count, "two": lambda messages: 2048})
    assert report["inputs"] == 93
    for prompt in ("rules", "examples"):
        one, two = (report["models"][name][prompt] for name in ("one", "two"))
        assert one["shortest"] < one["median"] < one["longest"] and two["longest"] == 2048
        assert two["prompts_longer_than_nile_chat_training"] == 0 and one["prompts_longer_than_nile_chat_training"] == 93
    assert report["models"]["one"]["examples"]["shortest"] > report["models"]["one"]["rules"]["shortest"]
