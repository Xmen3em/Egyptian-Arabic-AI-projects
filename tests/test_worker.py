from types import SimpleNamespace
from threading import Event
import threading

import pytest
import torch
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

from egy_ticket_serving.contracts.api import TriageRequest
from egy_ticket_serving.server.worker import GenerationWorker


class WorkerTokenizer:
    chat_template = "{{ messages|map(attribute='content')|join('\n') }}\nassistant:"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        from jinja2 import Template
        return Template(self.chat_template).render(messages=messages)

    def __call__(self, prompt, return_tensors, add_special_tokens, truncation):
        return {"input_ids": torch.tensor([[11, 12]]), "attention_mask": torch.tensor([[1, 1]])}

    def decode(self, token_ids, skip_special_tokens):
        return {20: '{"route":"BILLING","needs_review":false,"review_reason":""}', 21: 'not json'}.get(token_ids[0], "")


class WorkerModel:
    config = Qwen2Config(
        hidden_size=8, intermediate_size=16, num_hidden_layers=1,
        num_attention_heads=1, num_key_value_heads=1, vocab_size=151700,
    )

    def __init__(self, token=20):
        self.token = token
        self.calls = []
        self.worker_thread = None

    def __call__(self, **kwargs):
        from transformers.cache_utils import DynamicCache

        if self.worker_thread is None:
            self.worker_thread = threading.get_ident()
        assert threading.get_ident() == self.worker_thread
        self.calls.append(kwargs)
        cache = kwargs["cache"] or DynamicCache(config=self.config)
        length = kwargs["input_ids"].shape[1]
        cache.update(torch.zeros((1, 1, length, 8)), torch.zeros((1, 1, length, 8)), 0)
        logits = torch.full((1, 1, 151700), -1000.0)
        token = self.token if length == 2 else 151645
        logits[0, 0, token] = 1000.0
        return SimpleNamespace(logits=logits, cache=cache)


def request(request_id="one", **updates):
    return TriageRequest.model_validate({
        "request_id": request_id, "text": "synthetic ticket", "task": "routing",
        "adapter_id": "base", "max_output_tokens": 4, "policy_version": "1.0.0",
        **updates,
    })


def worker(model=None, capacity=1):
    return GenerationWorker(model or WorkerModel(), WorkerTokenizer(), queue_capacity=capacity)


def test_stream_has_one_terminal_event_and_valid_task_json():
    stream = worker()
    request_id = stream.submit(request())
    events = list(stream.events(request_id))
    assert request_id == "one"
    assert [event.event for event in events] == ["accepted", "prefill_started", "token", "completed"]
    assert events[2].token_id == 20
    assert events[2].sequence == 0
    assert events[2].text.startswith('{"route"')
    assert events[-1].valid_json is True
    assert events[-1].parsed["route"] == "BILLING"
    assert events[-1].generated_tokens == 1
    assert events[-1].stop_reason == "eos"
    stream.close()


def test_invalid_model_json_completes_instead_of_transport_error():
    stream = worker(WorkerModel(token=21))
    stream.submit(request())
    events = list(stream.events("one"))
    assert events[-1].event == "completed"
    assert events[-1].valid_json is False
    assert events[-1].parsed is None
    assert events[-1].raw_text == "not json"
    stream.close()


def test_cancel_before_worker_starts_has_no_model_call():
    stream = worker()
    stream.submit(request())
    assert stream.cancel("one") is True
    events = list(stream.events("one"))
    assert events[-1].event == "cancelled"
    assert stream.model.calls == []
    stream.close()


def test_cancel_after_first_token_stops_before_another_forward():
    model = BlockingWorkerModel()
    stream = worker(model)
    stream.submit(request())
    event_iterator = stream.events("one")
    assert next(event_iterator).event == "accepted"
    assert next(event_iterator).event == "prefill_started"
    assert model.started.wait(timeout=5)
    model.release.set()
    assert next(event_iterator).event == "token"
    assert stream.cancel("one") is True
    assert next(event_iterator).event == "cancelled"
    assert len(model.calls) <= 2
    assert all(event.event != "token" for event in event_iterator)
    stream.close()


def test_model_failure_emits_error_and_releases_active_request():
    class FailedModel(WorkerModel):
        def __call__(self, **kwargs):
            raise RuntimeError("controlled forward failure")

    stream = worker(FailedModel())
    stream.submit(request())
    events = list(stream.events("one"))
    assert events[-1].event == "error"
    assert events[-1].error_code == "model_error"
    assert events[-1].message == "RuntimeError: controlled forward failure"
    assert stream.active_request_id is None
    stream.close()


def test_duplicate_active_id_and_full_queue_are_rejected_before_forward():
    stream = worker(BlockingWorkerModel(), capacity=1)
    stream.submit(request())
    assert stream.model.started.wait(timeout=5)
    with pytest.raises(ValueError, match="duplicate"):
        stream.submit(request())
    stream.submit(request("two"))
    with pytest.raises(ValueError, match="queue is full"):
        stream.submit(request("three"))
    assert len(stream.model.calls) == 0
    stream.model.release.set()
    stream.close()


def test_shutdown_cancels_pending_work_without_another_forward():
    stream = worker(BlockingWorkerModel())
    stream.submit(request())
    assert stream.model.started.wait(timeout=5)
    stream.submit(request("two"))
    stream.model.release.set()
    stream.close()
    assert len(stream.model.calls) == 1
    assert not stream.is_alive


def test_late_cancellation_cannot_emit_completed():
    from threading import Event

    class SecondForwardBlockingModel(WorkerModel):
        def __init__(self):
            super().__init__()
            self.started = Event()
            self.release = Event()

        def __call__(self, **kwargs):
            if len(self.calls) == 1:
                self.started.set()
                assert self.release.wait(timeout=5)
            return super().__call__(**kwargs)


    model = SecondForwardBlockingModel()
    stream = worker(model)
    stream.submit(request())
    iterator = stream.events("one")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    assert next(iterator).event == "token"
    assert model.started.wait(timeout=5)
    assert stream.cancel("one") is True
    model.release.set()
    assert [event.event for event in iterator] == ["cancelled"]
    assert stream.active_request_id is None
    stream.close()


class BlockingWorkerModel(WorkerModel):
    def __init__(self):
        super().__init__()
        from threading import Event
        self.started = Event()
        self.release = Event()

    def __call__(self, **kwargs):
        if not self.calls:
            self.started.set()
            assert self.release.wait(timeout=5)
        return super().__call__(**kwargs)
