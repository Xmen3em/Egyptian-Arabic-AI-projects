"""One override in config.py must reach app, constraints, smoke, and worker."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest
import torch

from egy_ticket_serving.config import Settings, get_settings, override_settings
from egy_ticket_serving.engine.constraints import CanonicalOutputTrie, canonical_outputs
from egy_ticket_serving.runtime import load_runtime_config
from egy_ticket_serving.server import app as app_module
from egy_ticket_serving.server.app import create_app
from egy_ticket_serving.server.worker import GenerationWorker
from evaluation import check_streaming, smoke
from tests.test_smoke import StubModel, StubTokenizer, cases as smoke_cases, config as smoke_config
from tests.test_worker import WorkerModel, WorkerTokenizer, request


ROOT = Path(__file__).resolve().parents[1]


class CharTokenizer:
    """Encodes canonical JSON one character per token (ids are code points)."""

    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


def terminal_allowed_ids(trie, vocabulary=200):
    text = canonical_outputs("routing")[0]
    ids = torch.tensor([[1] + [ord(char) for char in text]])
    scores = torch.zeros((1, vocabulary))
    masked = trie.processor(1)(ids, scores)
    return {index for index in range(vocabulary) if masked[0, index] == 0}


def test_defaults_hold_the_pinned_values():
    settings = get_settings()
    assert settings.model.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert settings.model.revision == "7ae557604adf67be50417f59c2c2f167def9a775"
    assert settings.model.eos_token_ids == (151645, 151643)
    assert settings.serving.max_output_tokens == 24
    assert settings.constrained_max_new_tokens == 24
    worker = settings.worker
    assert (worker.queue_capacity, worker.max_prompt_tokens, worker.max_input_characters, worker.max_output_tokens) == (32, 768, 500, 64)
    assert settings.evaluation.max_prompt_tokens == 768
    assert settings.evaluation.cache_experiment_max_prompt_tokens == 256


def test_batching_ships_at_batch_size_8():
    # Tripwire: production decodes up to 8 requests together. Changing this default is a
    # deliberate decision that must come with new benchmark and parity evidence.
    assert get_settings().serving.max_batch_size == 8
    runtime = load_runtime_config(ROOT / "configs/runtime-v1.yaml")
    assert runtime.max_batch_rows == 8
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer(), runtime)
    try:
        assert stream.max_batch_rows == 8
    finally:
        stream.close()
    # A worker built without a RuntimeConfig (tests, tools) reads WorkerDefaults, not the
    # production ServingSettings, so it stays single-row on purpose. Production always passes one.
    assert get_settings().worker.max_batch_rows == 1
    bare = GenerationWorker(WorkerModel(), WorkerTokenizer())
    try:
        assert bare.max_batch_rows == 1
    finally:
        bare.close()


def test_eos_override_reaches_constraints_worker_smoke_and_app(monkeypatch):
    with override_settings(model={"eos_token_ids": (7, 8)}):
        # constraints: a finished canonical output may only be followed by the overridden EOS ids
        assert terminal_allowed_ids(CanonicalOutputTrie(CharTokenizer(), "routing")) == {7, 8}

        # worker: generating token 7 now ends the request as EOS
        stream = GenerationWorker(WorkerModel(token=7), WorkerTokenizer())
        try:
            request_id = stream.submit(request())
            events = list(stream.events(request_id))
        finally:
            stream.close()
        assert events[-1].event == "completed" and events[-1].stop_reason == "eos"
        assert events[-1].generated_tokens == 0

        # smoke: generate receives the overridden EOS list
        model = StubModel([torch.tensor([[1, 2, 12, 11]])])
        smoke.run_smoke(model, StubTokenizer(), smoke_cases(), smoke_config())
        assert model.kwargs[0]["eos_token_id"] == [7, 8]

        # app: the pinned-model preflight is asked for the overridden EOS list
        seen = {}

        class Stop(Exception):
            pass

        def capture(config, manifest_path):
            seen.update(config)
            raise Stop

        monkeypatch.setattr(app_module, "preflight_model", capture)
        with pytest.raises(Stop):
            app_module.load_runtime_worker(ROOT / "configs/runtime-v1.yaml")
        assert seen["eos_token_id"] == [7, 8]
    assert get_settings().model.eos_token_ids == (151645, 151643)


def test_cap_override_reaches_runtime_worker_app_and_smoke():
    with override_settings(serving={"max_output_tokens": 30}):
        runtime = load_runtime_config(ROOT / "configs/runtime-v1.yaml")
        assert runtime.max_output_tokens == 30
        stream = GenerationWorker(WorkerModel(), WorkerTokenizer(), runtime)
        assert stream.max_output_tokens == 30
        with TestClient(create_app(stream, ROOT / "configs/runtime-v1.yaml", ROOT / "configs/prompts-v1.yaml")) as client:
            assert client.get("/v1/versions").json()["max_output_tokens"] == 30
        assert check_streaming.smoke_case()["max_output_tokens"] == 30
        assert get_settings().constrained_max_new_tokens == 30
    assert load_runtime_config(ROOT / "configs/runtime-v1.yaml").max_output_tokens == 24


def test_request_omitting_max_output_tokens_succeeds_under_production_config():
    import json
    runtime = load_runtime_config(ROOT / "configs/runtime-v1.yaml")
    assert runtime.max_output_tokens == 24
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer(), runtime)
    with TestClient(create_app(stream, ROOT / "configs/runtime-v1.yaml", ROOT / "configs/prompts-v1.yaml")) as client:
        response = client.post("/v1/triage:stream", json={"request_id": "omitted", "text": "ticket", "task": "routing"})
    assert response.status_code == 200, response.text
    events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
    assert events[-1]["event"] == "completed"


def test_omitted_budget_also_clears_the_constrained_minimum():
    from transformers import AutoTokenizer
    from egy_ticket_serving.contracts.api import TriageRequest
    model = get_settings().model
    tokenizer = AutoTokenizer.from_pretrained(model.model_id, revision=model.revision, local_files_only=True, trust_remote_code=False)
    stream = GenerationWorker(WorkerModel(), tokenizer, load_runtime_config(ROOT / "configs/runtime-v1.yaml"), trie_factory=CanonicalOutputTrie)
    try:
        default = TriageRequest(text="ticket", task="routing")
        assert stream.minimum_constrained_tokens <= default.max_output_tokens == stream.max_output_tokens == 24
        stream.submit(default)
    finally:
        stream.close()


@pytest.mark.parametrize("cap", [1, 20, 24, 30, 64])
def test_request_default_is_the_cap_and_cannot_be_set_separately(cap):
    from egy_ticket_serving.contracts.api import TriageRequest
    with override_settings(serving={"max_output_tokens": cap}):
        assert get_settings().serving.request_default_max_output_tokens == cap
        assert TriageRequest(text="ticket", task="routing").max_output_tokens == cap
    with pytest.raises(ValueError):
        with override_settings(serving={"request_default_max_output_tokens": cap + 8}):
            pass


def test_worker_defaults_come_from_config_and_reject_unknown_settings():
    with override_settings(worker={"max_output_tokens": 9, "queue_capacity": 3}):
        stream = GenerationWorker(WorkerModel(), WorkerTokenizer())
        assert stream.max_output_tokens == 9
        assert stream.max_batch_tokens == 768 + 3 * 9
    with pytest.raises(TypeError, match="unknown worker settings"):
        GenerationWorker(WorkerModel(), WorkerTokenizer(), max_output_token=1)
    with pytest.raises(ValueError, match="not both"):
        GenerationWorker(WorkerModel(), WorkerTokenizer(), load_runtime_config(ROOT / "configs/runtime-v1.yaml"), max_output_tokens=1)


def test_eval_configs_validate_against_config_instead_of_literals():
    from evaluation.cache_mechanics import load_experiment_config
    from evaluation.run_prompt_baselines import load_prompt_config

    assert load_prompt_config(ROOT / "configs/prompts-v1.yaml").max_prompt_tokens == 768
    assert load_experiment_config(ROOT / "configs/cache-mechanics-v1.yaml").max_prompt_tokens == 256
    with override_settings(evaluation={"max_prompt_tokens": 700}):
        with pytest.raises(ValueError, match="max_prompt_tokens"):
            load_prompt_config(ROOT / "configs/prompts-v1.yaml")
    with override_settings(evaluation={"cache_experiment_max_prompt_tokens": 128}):
        with pytest.raises(ValueError, match="max_prompt_tokens"):
            load_experiment_config(ROOT / "configs/cache-mechanics-v1.yaml")


def test_settings_reject_invalid_values():
    with pytest.raises(ValueError):
        Settings.model_validate({"serving": {"max_output_tokens": 0}})
