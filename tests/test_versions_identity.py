"""Additive /v1/versions identity fields: presence, types, stability, sensitivity."""

from pathlib import Path
import re
import subprocess
import sys
import zlib
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from egy_ticket_serving.config import Settings, get_settings, override_settings
from egy_ticket_serving.engine import constraints
from egy_ticket_serving.runtime import load_runtime_config
from egy_ticket_serving.server import identity
from egy_ticket_serving.server.app import create_app
from egy_ticket_serving.server.worker import GenerationWorker
from tests.test_worker import WorkerModel, WorkerTokenizer


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "configs/runtime-v1.yaml"
PROMPTS = ROOT / "configs/prompts-v1.yaml"
SHA256 = re.compile(r"^[0-9a-f]{64}$")
PRE_EXISTING_FIELDS = {
    "runtime_version", "policy_version", "model_id", "model_revision", "adapter_id", "prompt_logging",
    "prompt_candidate", "routing_system_sha256", "urgency_system_sha256", "prompt_sha256",
    "parser_version", "max_prompt_tokens", "max_output_tokens", "attn_implementation",
    "torch_num_threads", "torch_version", "transformers_version",
}


class CharTokenizer(WorkerTokenizer):
    """One distinct token per canonical output keeps the trie within the 24-token cap."""

    def encode(self, text, add_special_tokens=False):
        return [zlib.crc32(text.encode("utf-8")) % 150000]

    def get_vocab(self):
        return {"a": 0, "b": 1}


def versions(worker, runtime_path=RUNTIME):
    with TestClient(create_app(worker, runtime_path, PROMPTS)) as client:
        return client.get("/v1/versions").json()


def runtime_worker(tokenizer=None, **runtime_updates):
    runtime = load_runtime_config(RUNTIME).model_copy(update=runtime_updates)
    return GenerationWorker(WorkerModel(), tokenizer or CharTokenizer(), runtime)


def test_new_fields_are_present_with_the_right_types_and_old_fields_are_kept():
    body = versions(runtime_worker())
    assert PRE_EXISTING_FIELDS <= set(body)
    assert body["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct" and body["max_output_tokens"] == 24
    assert SHA256.match(body["config_hash"])
    assert body["constrained_decoding"] is True
    assert SHA256.match(body["few_shot_demonstrations_hash"])
    assert set(body["trie_identity"]) == {"routing", "urgency"}
    assert body["trie_identity"]["routing"]["allowed_outputs"] == 25
    assert body["trie_identity"]["urgency"]["allowed_outputs"] == 15
    assert all(SHA256.match(entry["sha256"]) for entry in body["trie_identity"].values())
    tokenizer = body["tokenizer_identity"]
    assert tokenizer["name"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert tokenizer["revision"] == get_settings().model.revision
    assert SHA256.match(tokenizer["vocab_sha256"])


def test_unconstrained_runtime_reports_no_trie(tmp_path):
    runtime_path = tmp_path / "runtime.yaml"
    runtime_path.write_text(RUNTIME.read_text(encoding="utf-8").replace("constrained_decoding: true", "constrained_decoding: false"), encoding="utf-8")
    body = versions(runtime_worker(constrained_decoding=False), runtime_path)
    assert body["constrained_decoding"] is False
    assert body["trie_identity"] is None


def test_config_hash_is_stable_across_processes():
    script = (
        "from pathlib import Path;"
        "from egy_ticket_serving.runtime import load_runtime_config;"
        "from egy_ticket_serving.server.identity import config_hash;"
        f"print(config_hash(load_runtime_config(Path({str(RUNTIME)!r}))))"
    )
    runs = [subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=True).stdout.strip() for _ in range(2)]
    assert runs[0] == runs[1] == identity.config_hash(load_runtime_config(RUNTIME))


def _leaf_changes():
    defaults = Settings().model_dump()
    for section, values in defaults.items():
        for name, value in values.items():
            if isinstance(value, bool):
                changed = not value
            elif isinstance(value, (int, float)):
                changed = value + 1
            elif isinstance(value, tuple):
                changed = (*value, 7)
            elif name == "revision":
                changed = "0" * 40
            elif name == "prompt_candidate":
                changed = "few_shot"
            else:
                continue  # Literal-constrained strings (dtype/device) have no other valid value
            yield section, name, changed


@pytest.mark.parametrize(("section", "name", "changed"), list(_leaf_changes()))
def test_config_hash_changes_when_any_config_value_changes(section, name, changed):
    runtime = load_runtime_config(RUNTIME)
    baseline = identity.config_hash(runtime)
    with override_settings(**{section: {name: changed}}):
        assert identity.config_hash(runtime) != baseline


def test_config_hash_changes_with_runtime_choices():
    runtime = load_runtime_config(RUNTIME)
    changed = runtime.model_copy(update={"constrained_decoding": False})
    assert identity.config_hash(changed) != identity.config_hash(runtime)


def demonstration(scenario_id, text):
    from egy_ticket_serving.contracts.policy import ReviewReason, RoutingLabel, UrgencyLabel
    return SimpleNamespace(
        scenario_id=scenario_id, text=text, routing=RoutingLabel.BILLING, urgency=UrgencyLabel.LOW,
        needs_review=False, review_reason=ReviewReason.NONE,
    )


def test_demonstrations_hash_tracks_the_text_and_ids_in_the_prompt():
    def digest(demonstrations, candidate="few_shot"):
        runtime = load_runtime_config(RUNTIME).model_copy(update={"prompt_candidate": candidate})
        worker = GenerationWorker(WorkerModel(), CharTokenizer(), runtime, demonstrations=demonstrations)
        return identity.few_shot_demonstrations_hash(worker)

    base = [demonstration("dev_train_001", "ticket one"), demonstration("dev_train_002", "ticket two")]
    assert digest(base) == digest(list(base))
    assert digest(base) != digest([base[0], demonstration("dev_train_002", "ticket TWO")])
    assert digest(base) != digest([base[0], demonstration("dev_train_009", "ticket two")])
    assert digest(base, "zero_shot") == digest([], "zero_shot") != digest(base)


def test_trie_identity_changes_when_the_allowed_output_set_changes(monkeypatch):
    before = identity.trie_identity(runtime_worker())
    original = constraints.canonical_outputs
    monkeypatch.setattr(constraints, "canonical_outputs", lambda task: original(task)[:-1])
    after = identity.trie_identity(runtime_worker())
    assert after["routing"]["allowed_outputs"] == before["routing"]["allowed_outputs"] - 1
    assert after["routing"]["sha256"] != before["routing"]["sha256"]
    assert after["urgency"]["sha256"] != before["urgency"]["sha256"]
