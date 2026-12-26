"""Every canonical output, including the 19-token longest, streams completely at the production cap."""

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.engine.constraints import canonical_outputs
from evaluation.check_streaming_paths import ScriptedModel, run_scripted_outputs


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def tokenizer():
    from transformers import AutoTokenizer
    pinned = get_settings().model
    return AutoTokenizer.from_pretrained(pinned.model_id, revision=pinned.revision, local_files_only=True, trust_remote_code=False)


def test_every_allowed_output_streams_valid_and_untruncated_at_the_production_cap(tokenizer):
    records = run_scripted_outputs(tokenizer, ROOT / "configs/runtime-v1.yaml", ROOT / "configs/prompts-v1.yaml")
    assert len(records) == len(canonical_outputs("routing")) + len(canonical_outputs("urgency")) == 40
    assert get_settings().serving.max_output_tokens == 24
    for record in records:
        assert record["terminal"] == "completed", record
        assert record["valid_json"] is True, record
        assert record["stop_reason"] == "eos", record
        assert record["raw_text"] == record["target"]
        assert record["streamed_text"] == record["target"]
        assert record["generated_tokens"] == record["target_tokens"]
    assert max(record["target_tokens"] for record in records) == 19
    assert sum(record["target_tokens"] == 19 for record in records) >= 1


def test_scripted_model_cannot_bypass_the_constraint(tokenizer):
    """A model preferring an off-trie token is still forced onto a canonical output."""
    target = canonical_outputs("routing")[0]
    model = ScriptedModel(tokenizer.encode(target, add_special_tokens=False), prefer_invalid=True)
    records = run_scripted_outputs(tokenizer, ROOT / "configs/runtime-v1.yaml", ROOT / "configs/prompts-v1.yaml", only=[("routing", target)], model=model)
    assert records[0]["valid_json"] is True
    assert records[0]["raw_text"] in canonical_outputs("routing")


def test_streaming_paths_runner_pins_one_row_in_both_passes(monkeypatch, tokenizer):
    # Smoke v5 was measured single-row; re-running either pass must not inherit the serving
    # default of 8 rows, and the pin must not trip create_app's runtime equality guard.
    import evaluation.check_streaming_paths as paths
    import egy_ticket_serving.server.app as app_module

    class LoadableScriptedModel(ScriptedModel):
        def to(self, device):
            return self

        def eval(self):
            return self

    monkeypatch.setattr(app_module, "verify_pinned_files", lambda manifest, config: None)
    monkeypatch.setattr("transformers.AutoModelForCausalLM.from_pretrained", lambda *args, **kwargs: LoadableScriptedModel([]))
    built = []

    class RecordingClient(paths.TestClient):
        def __init__(self, app, *args, **kwargs):
            built.append(app)
            super().__init__(app, *args, **kwargs)

    monkeypatch.setattr(paths, "TestClient", RecordingClient)
    runtime_path, prompts_path = ROOT / "configs/runtime-v1.yaml", ROOT / "configs/prompts-v1.yaml"
    paths.run_real_validation(ROOT / "data/development-v1.draft.json", runtime_path, prompts_path)
    target = canonical_outputs("routing")[0]
    paths.run_scripted_outputs(tokenizer, runtime_path, prompts_path, only=[("routing", target)])

    assert len(built) == 2
    for app in built:
        assert app.state.worker.max_batch_rows == 1
        assert app.state.runtime.max_batch_rows == 8
