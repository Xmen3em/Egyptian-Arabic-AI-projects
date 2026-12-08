from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient
from transformers.cache_utils import DynamicCache

from egy_ticket_serving.contracts.api import AdmissionError
from egy_ticket_serving.engine.batch import BatchState
from egy_ticket_serving.engine.cache import CacheState, select_cache_rows
from egy_ticket_serving.runtime import load_runtime_config
from egy_ticket_serving.server.app import create_app
from egy_ticket_serving.server.worker import GenerationWorker
from tests.test_cached_generation import CachedStub, TinyConfig
from tests.test_worker import BlockingWorkerModel, WorkerModel, WorkerTokenizer, request


def model_row(request_id="one", **updates):
    return request(request_id, **updates), torch.tensor([[11, 12]]), torch.ones((1, 2), dtype=torch.long)


def test_one_row_scheduler_tracks_shared_cache_phases_and_retirement():
    model = CachedStub(tokens=[20, 21, 151645])
    batch = BatchState(max_batch_rows=1, max_batch_tokens=64)
    batch.admit(*model_row())
    assert batch.logical_lengths == {"one": 2}
    batch.prefill(model)
    assert batch.cache_state.cache is batch.cache
    assert batch.prefill_seconds > 0
    batch.step(model)
    assert batch.sample() == 20
    assert batch.emit() == 20
    batch.step(model)
    assert batch.sample() == 21
    assert batch.emit() == 21
    assert batch.logical_lengths == {"one": 4}
    batch.step(model)
    assert batch.sample() == "eos"
    assert model.calls[1]["position_ids"].tolist() == [[2]]
    assert model.calls[2]["position_ids"].tolist() == [[3]]
    assert model.calls[1]["cache"] is batch.cache
    assert model.calls[2]["cache"] is batch.cache
    batch.retire("one")
    batch.compact()
    assert batch.active_request_ids == []
    assert batch.logical_lengths == {}
    assert batch.cache is None
    assert batch.cache_state is None


def test_scheduler_rejects_a_second_active_row_before_any_forward():
    batch = BatchState(max_batch_rows=1, max_batch_tokens=64)
    batch.admit(*model_row())
    with pytest.raises(RuntimeError, match="second active row"):
        batch.admit(*model_row("two"))


def test_retirement_selects_surviving_cache_mask_position_and_logits(monkeypatch):
    batch = BatchState(max_batch_rows=2, max_batch_tokens=64)
    batch.admit(*model_row())
    batch.admit(*model_row("two"))
    cache = DynamicCache(config=TinyConfig())
    cache.update(torch.arange(16).reshape(2, 1, 2, 4).float(), torch.ones((2, 1, 2, 4)), 0)
    batch.cache = cache
    batch.cache_state = CacheState(
        cache, torch.tensor([[0, 1], [1, 1]]), torch.tensor([0, 1]),
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
    )
    batch.next_logits = batch.cache_state.next_logits
    selected = []

    def record_selection(actual_cache, indices):
        selected.append(indices.tolist())
        select_cache_rows(actual_cache, indices)

    monkeypatch.setattr("egy_ticket_serving.engine.batch.select_cache_rows", record_selection)
    batch.retire("one")
    assert selected == [[1]]
    assert batch.active_request_ids == ["two"]
    assert batch.cache.layers[0].keys[0, 0, 0].tolist() == [8, 9, 10, 11]
    assert batch.cache_state.attention_mask.tolist() == [[1, 1]]
    assert batch.cache_state.next_position.tolist() == [1]
    assert batch.next_logits.tolist() == [[3.0, 4.0]]
    batch.retire("two")
    batch.compact()
    assert batch.cache is None
    assert batch.cache_state is None


def test_two_admitted_rows_are_not_executed_in_this_pass():
    model = CachedStub()
    batch = BatchState(max_batch_rows=2, max_batch_tokens=64)
    batch.admit(*model_row())
    batch.admit(*model_row("two"))
    with pytest.raises(ValueError, match="exactly one new row"):
        batch.prefill(model)
    assert model.calls == []


def test_context_budget_rejects_single_and_cumulative_overcommit():
    batch = BatchState(max_batch_rows=2, max_batch_tokens=10)
    with pytest.raises(AdmissionError) as exc:
        batch.admit(*model_row(max_output_tokens=9))
    assert exc.value.code == "context_budget_exceeded"
    batch.admit(*model_row(max_output_tokens=3))
    assert batch.occupied_tokens == 2
    assert batch.reserved_tokens == 5
    with pytest.raises(AdmissionError) as exc:
        batch.admit(*model_row("two", max_output_tokens=6))
    assert exc.value.code == "context_budget_exceeded"
    assert batch.active_request_ids == ["one"]


def test_worker_reserves_prompt_and_requested_output_across_pending_requests():
    stream = GenerationWorker(BlockingWorkerModel(), WorkerTokenizer(), max_batch_tokens=10)
    stream.submit(request("one", max_output_tokens=4))
    iterator = stream.events("one")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    with pytest.raises(AdmissionError) as exc:
        stream.submit(request("two", max_output_tokens=5))
    assert exc.value.code == "context_budget_exceeded"
    assert len(stream.model.calls) <= 1
    stream.model.release.set()
    assert [event.event for event in iterator][-1] == "completed"
    stream.close()


def test_pending_cancellation_and_queue_rollback_release_token_reservations():
    stream = GenerationWorker(BlockingWorkerModel(), WorkerTokenizer(), queue_capacity=1, max_batch_tokens=18)
    stream.submit(request("one"))
    iterator = stream.events("one")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    stream.submit(request("two"))
    assert stream.cancel("two") is True
    assert stream.reserved_batch_tokens == 6
    assert stream.queue_depth == 0
    stream.submit(request("three"))
    with pytest.raises(AdmissionError) as exc:
        stream.submit(request("four"))
    assert exc.value.code == "queue_full"
    assert stream.reserved_batch_tokens == 12
    stream.model.release.set()
    stream.close()
    assert stream.reserved_batch_tokens == 0


def test_model_failure_retires_the_scheduler_and_releases_reservation():
    class FailedModel(WorkerModel):
        def __call__(self, **kwargs):
            raise RuntimeError("controlled forward failure")

    stream = GenerationWorker(FailedModel(), WorkerTokenizer(), max_batch_tokens=64)
    stream.submit(request())
    assert list(stream.events("one"))[-1].event == "error"
    assert stream.reserved_batch_tokens == 0
    assert stream.active_request_id is None
    stream.close()


def test_configured_active_slots_cannot_enable_multiple_rows():
    # Pin one row explicitly: the shipped default is 8 (tests/test_config.py guards it), and
    # active_slots (at most 4) can only exceed max_batch_rows when rows are set below it.
    runtime = load_runtime_config(Path("configs/runtime-v1.yaml")).model_copy(update={"max_batch_rows": 1})
    assert runtime.max_batch_tokens == 1536
    with pytest.raises(ValueError, match="active_slots"):
        GenerationWorker(WorkerModel(), WorkerTokenizer(), runtime=runtime.model_copy(update={"active_slots": 2}))


def test_context_budget_rejection_uses_the_admission_error_envelope():
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer(), max_batch_tokens=5)
    with TestClient(create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))) as client:
        response = client.post("/v1/triage:stream", json={
            "request_id": "too_large", "text": "ticket", "task": "routing", "max_output_tokens": 4,
        })
        assert response.status_code == 429
        assert response.json()["error"]["code"] == "context_budget_exceeded"
        assert client.get("/readyz").json()["max_batch_tokens"] == 5
    stream.close()


def test_readiness_exposes_queue_and_single_row_scheduler_counters():
    stream = GenerationWorker(BlockingWorkerModel(), WorkerTokenizer(), max_batch_tokens=64)
    with TestClient(create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))) as client:
        response = client.get("/readyz")
        assert response.status_code == 200
        assert response.json() == {
            "ready": True, "max_batch_size": 1, "active_requests": 0, "queue_depth": 0,
            "max_batch_tokens": 64, "configured_active_slots": 1,
        }
        stream.submit(request("one"))
        assert stream.model.started.wait(timeout=5)
        stream.submit(request("two"))
        response = client.get("/readyz").json()
        assert response["queue_depth"] == 1
        assert response["active_requests"] == 1
        stream.model.release.set()
    stream.close()


def test_readiness_reports_the_effective_batch_size_not_the_configured_slots():
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer(), max_batch_rows=8, max_batch_tokens=64)
    with TestClient(create_app(stream, Path("configs/runtime-v1.yaml"), Path("configs/prompts-v1.yaml"))) as client:
        payload = client.get("/readyz").json()
    assert payload["max_batch_size"] == 8
    assert payload["configured_active_slots"] == 1
    assert "active_slots" not in payload
