from types import SimpleNamespace
from threading import Event
import threading

import pytest
import torch
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

from egy_ticket_serving.contracts.api import AdmissionError, TriageRequest
from egy_ticket_serving.server.worker import GenerationWorker


class WorkerTokenizer:
    chat_template = "{{ messages|map(attribute='content')|join('\n') }}\nassistant:"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        from jinja2 import Template
        return Template(self.chat_template).render(messages=messages)

    def __call__(self, prompt, return_tensors, add_special_tokens, truncation):
        return {"input_ids": torch.tensor([[11, 12]]), "attention_mask": torch.tensor([[1, 1]])}

    def encode(self, text, add_special_tokens=False):
        return [20]

    def decode(self, token_ids, skip_special_tokens):
        return {20: '{"route":"BILLING","needs_review":false,"review_reason":""}', 21: 'not json'}.get(token_ids[0], "") if token_ids else ""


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
    request_id = stream.submit(request(request_id=None))
    events = list(stream.events(request_id))
    assert request_id
    assert all(event.request_id == request_id for event in events)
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
    # The worker thread must take this (re-entrant) lock before it can mark a request
    # started, so holding it across submit and cancel fixes the order without timing.
    with stream._lock:
        stream.submit(request())
        assert stream.cancel("one") is True
    events = list(stream.events("one"))
    assert [event.event for event in events] == ["accepted", "cancelled"]
    assert stream.model.calls == []
    stream.close()


def test_cancel_after_first_token_stops_before_another_forward():
    model = SecondForwardBlockingModel()
    stream = worker(model)
    stream.submit(request())
    event_iterator = stream.events("one")
    assert next(event_iterator).event == "accepted"
    assert next(event_iterator).event == "prefill_started"
    assert model.started.wait(timeout=5)
    token_event = next(event_iterator)
    assert token_event.event == "token"
    assert stream.cancel("one") is True
    model.release.set()
    assert next(event_iterator).event == "cancelled"
    assert len(model.calls) <= 3
    assert all(event.event != "token" for event in event_iterator)
    stream.close()


class SecondForwardBlockingModel(WorkerModel):
    def __init__(self):
        super().__init__()
        self.started = Event()
        self.release = Event()

    def __call__(self, **kwargs):
        if len(self.calls) == 2:
            self.started.set()
            assert self.release.wait(timeout=5)
        output = super().__call__(**kwargs)
        if len(self.calls) == 1:
            output.logits.fill_(-1000)
            output.logits[0, 0, 20] = 1000
        elif len(self.calls) == 2:
            output.logits.fill_(-1000)
            output.logits[0, 0, 21] = 1000
        return output


def test_closing_blocked_stream_wakes_reader_and_releases_events():
    from threading import Thread

    stream = worker(BlockingWorkerModel())
    stream.submit(request())
    iterator = stream.events("one")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    assert stream.model.started.wait(timeout=5)
    reader = Thread(target=lambda: list(iterator))
    reader.start()
    stream.close_stream("one")
    reader.join(timeout=1)
    assert not reader.is_alive()
    stream.model.release.set()
    stream.close()


def test_close_wait_timeout_keeps_wakeup_for_slow_reader():
    stream = worker(BlockingWorkerModel())
    stream.submit(request())
    iterator = stream.events("one")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    assert stream.model.started.wait(timeout=1)
    state = stream._requests["one"]
    stream.close_stream("one")
    reader = threading.Thread(target=lambda: list(iterator))
    reader.start()
    reader.join(timeout=1)
    assert not reader.is_alive()
    stream.model.release.set()
    stream.close()


def test_unresolved_unicode_prefix_does_not_duplicate_streamed_text():
    prefixes = {
        (): "",
        (20,): "A",
        (20, 21): "A�",
        (20, 21, 22): "A world",
    }

    class SequenceModel(WorkerModel):
        def __init__(self):
            super().__init__()
            self.emitted = 0

        def __call__(self, **kwargs):
            output = super().__call__(**kwargs)
            token = (20, 21, 22)[self.emitted] if self.emitted < 3 else 151645
            self.emitted += 1
            output.logits.fill_(-1000)
            output.logits[0, 0, token] = 1000
            return output

    tokenizer = WorkerTokenizer()
    tokenizer.decode = lambda ids, skip_special_tokens: prefixes[tuple(ids)]
    stream = GenerationWorker(SequenceModel(), tokenizer)
    stream.submit(request(max_output_tokens=4))
    events = list(stream.events("one"))
    token_events = [event for event in events if event.event == "token"]
    assert "".join(event.text for event in token_events) == "A world", events
    assert events[-1].raw_text == "A world"
    stream.close()


def test_real_tokenizer_prefixes_reproduce_spaces_and_arabic():
    from transformers import AutoTokenizer
    from egy_ticket_serving.config import get_settings
    MODEL_ID, MODEL_REVISION = get_settings().model.model_id, get_settings().model.revision

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False,
        local_files_only=True,
    )
    raw_text = ' {"route":"BILLING","needs_review":false,"review_reason":""}'
    token_ids = tokenizer.encode(raw_text, add_special_tokens=False)

    class RealTokenizerModel(WorkerModel):
        def __init__(self):
            super().__init__()
            self.emitted = 0

        def __call__(self, **kwargs):
            output = super().__call__(**kwargs)
            token = token_ids[self.emitted] if self.emitted < len(token_ids) else 151645
            self.emitted += 1
            output.logits.fill_(-1000)
            output.logits[0, 0, token] = 1000
            return output

    stream = GenerationWorker(RealTokenizerModel(), tokenizer, max_prompt_tokens=256)
    stream.submit(request(max_output_tokens=len(token_ids) + 1))
    events = list(stream.events("one"))
    streamed_text = "".join(event.text or "" for event in events if event.event == "token")
    assert streamed_text == raw_text, [
        (event.event, event.token_id, event.text, event.raw_text, event.message)
        for event in events
    ]
    assert events[-1].raw_text == raw_text
    assert events[-1].valid_json is True
    stream.close()


def test_abandoned_reader_cancels_without_making_worker_emit_after_reclaim():
    stream = worker(BlockingWorkerModel())
    stream.submit(request())
    iterator = stream.events("one")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    assert stream.model.started.wait(timeout=1)
    stream.close_stream("one")
    stream.model.release.set()
    state = stream._requests["one"]
    assert state.settled.wait(timeout=1)
    assert state.response.event == "cancelled", state.response.message
    stream.close()
    assert state.events.empty()
    assert state.input_ids is None


def test_shutdown_releases_consumed_request_tensors():
    stream = worker()
    stream.submit(request())
    assert list(stream.events("one"))[-1].event == "completed"
    stream.close()
    state = stream._requests["one"]
    assert state.input_ids is None
    assert state.attention_mask is None
    assert state.events.empty()


def test_unconsumed_cancelled_request_does_not_evict_reused_id():
    stream = worker()
    stream.submit(request())
    assert stream.cancel("one") is True
    stream.submit(request("two"))
    iterator = stream.events("two")
    assert next(iterator).event == "accepted"
    stream.close_stream("one")
    assert next(iterator).event == "prefill_started"
    assert [event.event for event in iterator][-1] == "completed"
    stream.close()


def test_dead_worker_becomes_unavailable_and_settles_active_request():
    stream = worker()

    def interrupted_loop():
        raise RuntimeError("controlled loop failure")

    stream._serve_requests = interrupted_loop
    stream.submit(request())
    events = list(stream.events("one"))
    assert events[-1].event == "error"
    assert events[-1].error_code == "worker_stopped"
    assert not stream.is_alive
    with pytest.raises(ValueError, match="shutting down"):
        stream.submit(request("two"))
    stream.close()


def test_direct_worker_submission_enforces_prompt_cap():
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer(), max_prompt_tokens=1)
    with pytest.raises(ValueError, match="1 tokens"):
        stream.submit(request())
    assert stream.model.calls == []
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


def test_full_queue_rejects_third_request_and_cancelled_pending_request_skips_decode():
    stream = worker(BlockingWorkerModel(), capacity=1)
    drainer = None
    try:
        stream.submit(request("one"))
        assert stream.model.started.wait(timeout=5)
        stream.submit(request("two"))
        with pytest.raises(AdmissionError) as exc:
            stream.submit(request("three"))
        assert exc.value.code == "queue_full"
        assert len(stream.model.calls) == 0
        assert stream.cancel("two") is True
        events = list(stream.events("two"))
        assert [event.event for event in events] == ["accepted", "cancelled"]
        drainer = threading.Thread(target=stream._pending.join)
        drainer.start()
    finally:
        stream.model.release.set()
        if drainer is not None:
            drainer.join(timeout=1)
        stream.close()
    assert drainer is not None and not drainer.is_alive()
    assert stream._requests["two"].started_at is None
    assert [call["input_ids"].tolist() for call in stream.model.calls] == [[[11, 12]], [[20]]]
    assert [call["attention_mask"].tolist() for call in stream.model.calls] == [[[1, 1]], [[1, 1, 1]]]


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
    model = SecondForwardBlockingModel()
    stream = worker(model)
    stream.submit(request())
    iterator = stream.events("one")
    assert next(iterator).event == "accepted"
    assert next(iterator).event == "prefill_started"
    next_event = next(iterator)
    assert next_event.event == "token", next_event.message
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
