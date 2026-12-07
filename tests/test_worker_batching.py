"""Static batching in the worker: routing of results, isolation, cancellation, and the size-1 switch."""

from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.api import TriageRequest
from egy_ticket_serving.server.worker import GenerationWorker
from tests.test_worker import WorkerTokenizer


VOCABULARY = 151700


class LengthTokenizer(WorkerTokenizer):
    """Prompt tokens depend on the ticket text, so rows have different lengths."""

    def __call__(self, prompt, return_tensors, add_special_tokens, truncation):
        ticket = prompt.rsplit("\n", 2)[-2]
        ids = [100 + (ord(char) % 50) for char in ticket]
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}

    def decode(self, token_ids, skip_special_tokens):
        return "".join(f"<{token_id}>" for token_id in token_ids)


class RowEchoModel:
    """Each row emits ``answer(last prompt token)`` then EOS; can block or fail on demand."""

    config = Qwen2Config(hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                         num_attention_heads=1, num_key_value_heads=1, vocab_size=VOCABULARY)

    def __init__(self, poison_token=None, gate=None):
        self.poison_token = poison_token
        self.gate = gate
        self.prefill_batch_sizes = []
        self.row_answers = None
        self.steps = 0

    @staticmethod
    def answer(last_token):
        return 1000 + int(last_token)

    def __call__(self, **kwargs):
        from transformers.cache_utils import DynamicCache
        input_ids = kwargs["input_ids"]
        cache = kwargs["cache"] or DynamicCache(config=self.config)
        rows = input_ids.shape[0]
        if cache.get_seq_length() == 0:  # prefill (a one-token prompt is still a prefill)
            if self.gate is not None:
                self.gate.wait(timeout=5)
            if self.poison_token is not None and bool((input_ids == self.poison_token).any()):
                raise RuntimeError("poisoned prompt")
            self.prefill_batch_sizes.append(rows)
            self.row_answers = [self.answer(input_ids[row, -1]) for row in range(rows)]
            self.steps = 0
        else:
            self.steps += 1
        cache.update(torch.zeros((rows, 1, input_ids.shape[1], 8)), torch.zeros((rows, 1, input_ids.shape[1], 8)), 0)
        logits = torch.full((rows, 1, VOCABULARY), -1000.0)
        for row in range(rows):
            token = self.row_answers[row] if self.steps == 0 else get_settings().model.eos_token_ids[0]
            logits[row, 0, token] = 1000.0
        return SimpleNamespace(logits=logits, cache=cache)


def request(request_id, text):
    return TriageRequest(request_id=request_id, text=text, task="routing", max_output_tokens=4)


def run_concurrently(worker, requests):
    def call(req):
        request_id = worker.submit(req)
        return request_id, list(worker.events(request_id))

    with ThreadPoolExecutor(max_workers=len(requests)) as pool:
        return dict(pool.map(call, requests))


def expected_text(text):
    last = 100 + (ord(text[-1]) % 50)
    return f"<{RowEchoModel.answer(last)}>"


TEXTS = ["a", "bbbbbbbbbbbbbbb", "cc", "dddddddd", "eeeee", "f" * 30]


def test_concurrent_requests_of_different_lengths_get_their_own_results():
    gate = threading.Event()
    model = RowEchoModel(gate=gate)
    worker = GenerationWorker(model, LengthTokenizer(), max_batch_rows=8, batch_wait_ms=300)
    try:
        threading.Timer(0.2, gate.set).start()
        results = run_concurrently(worker, [request(f"r{index}", text) for index, text in enumerate(TEXTS)])
    finally:
        worker.close()
    assert max(model.prefill_batch_sizes) >= 2, model.prefill_batch_sizes
    for index, text in enumerate(TEXTS):
        terminal = results[f"r{index}"][-1]
        assert terminal.event == "completed" and terminal.request_id == f"r{index}"
        assert terminal.raw_text == expected_text(text)
        assert terminal.stop_reason == "eos"


def test_one_bad_request_does_not_fail_the_rest_of_the_batch():
    poison = 100 + (ord("z") % 50)
    gate = threading.Event()
    model = RowEchoModel(poison_token=poison, gate=gate)
    worker = GenerationWorker(model, LengthTokenizer(), max_batch_rows=8, batch_wait_ms=300)
    texts = ["aaaa", "bb", "zzz", "cccccc"]
    try:
        threading.Timer(0.2, gate.set).start()
        results = run_concurrently(worker, [request(f"p{index}", text) for index, text in enumerate(texts)])
    finally:
        worker.close()
    for index, text in enumerate(texts):
        terminal = results[f"p{index}"][-1]
        if text == "zzz":
            assert terminal.event == "error" and terminal.error_code == "model_error"
            assert "poisoned prompt" in terminal.message
        else:
            assert terminal.event == "completed", terminal
            assert terminal.raw_text == expected_text(text)


def test_cancelling_one_batched_row_leaves_the_others_running():
    class SlowModel(RowEchoModel):
        def __call__(self, **kwargs):
            output = super().__call__(**kwargs)
            for row in range(output.logits.shape[0]):
                output.logits[row, 0, :] = -1000.0
                output.logits[row, 0, 5 + self.steps] = 1000.0
            threading.Event().wait(0.02)
            return output

    gate = threading.Event()
    model = SlowModel(gate=gate)
    worker = GenerationWorker(model, LengthTokenizer(), max_batch_rows=4, batch_wait_ms=300, max_output_tokens=20)
    requests = [TriageRequest(request_id=f"c{index}", text=text, task="routing", max_output_tokens=20) for index, text in enumerate(["aa", "bbb", "c"])]
    try:
        ids = [worker.submit(req) for req in requests]
        gate.set()
        threading.Timer(0.15, worker.cancel, args=("c1",)).start()
        with ThreadPoolExecutor(max_workers=3) as pool:
            events = dict(zip(ids, pool.map(lambda request_id: list(worker.events(request_id)), ids)))
    finally:
        worker.close()
    assert events["c1"][-1].event == "cancelled"
    for request_id in ("c0", "c2"):
        assert events[request_id][-1].event == "completed"
        assert events[request_id][-1].generated_tokens == 20
        assert events[request_id][-1].stop_reason == "max_new_tokens"


def test_batch_size_one_switch_keeps_the_single_row_scheduler():
    model = RowEchoModel()
    worker = GenerationWorker(model, LengthTokenizer(), max_batch_rows=1)
    try:
        results = run_concurrently(worker, [request(f"s{index}", text) for index, text in enumerate(TEXTS[:3])])
    finally:
        worker.close()
    assert model.prefill_batch_sizes == [1, 1, 1]
    for index, text in enumerate(TEXTS[:3]):
        assert results[f"s{index}"][-1].raw_text == expected_text(text)


class DecodeFailureModel(RowEchoModel):
    """Prefills normally, then raises on the first decode forward that holds ``min_rows`` or more rows."""

    def __init__(self, min_rows):
        super().__init__()
        self.min_rows = min_rows
        self.decode_failures = []

    def __call__(self, **kwargs):
        cache = kwargs["cache"]
        rows = kwargs["input_ids"].shape[0]
        if cache is not None and cache.get_seq_length() > 0 and rows >= self.min_rows:
            self.decode_failures.append(rows)
            raise RuntimeError("synthetic decode failure")
        return super().__call__(**kwargs)


def submit_then_read(worker, requests):
    """Queue every request before reading, so one batch collects them all within batch_wait_ms."""
    ids = [worker.submit(req) for req in requests]
    with ThreadPoolExecutor(max_workers=len(ids)) as pool:
        return dict(zip(ids, pool.map(lambda request_id: list(worker.events(request_id)), ids)))


def assert_worker_still_serves(worker, request_id):
    assert worker.is_alive
    follow_up = run_concurrently(worker, [request(request_id, "ok")])[request_id][-1]
    assert follow_up.event == "completed", follow_up
    assert follow_up.raw_text == expected_text("ok")


def test_mid_decode_forward_failure_fails_every_active_row_and_the_worker_keeps_serving():
    model = DecodeFailureModel(min_rows=2)
    worker = GenerationWorker(model, LengthTokenizer(), max_batch_rows=8, batch_wait_ms=300)
    try:
        requests = [request(f"m{index}", text) for index, text in enumerate(["aa", "bbbb", "c"])]
        results = submit_then_read(worker, requests)
        assert model.prefill_batch_sizes == [3]
        assert model.decode_failures == [3]
        for request_id in ("m0", "m1", "m2"):
            terminal = results[request_id][-1]
            assert (terminal.event, terminal.error_code) == ("error", "model_error"), terminal
            assert "synthetic decode failure" in terminal.message
        assert_worker_still_serves(worker, "m-after")
    finally:
        worker.close()


def test_exception_raised_inside_the_batch_path_fails_the_batch_not_the_worker(monkeypatch):
    import egy_ticket_serving.engine.batched as batched

    original = batched.decode_batch
    batch_sizes = []

    def fail_first_batch(model, rows, **kwargs):
        batch_sizes.append(len(rows))
        if len(batch_sizes) == 1:
            raise RuntimeError("synthetic batch failure")
        return original(model, rows, **kwargs)

    monkeypatch.setattr(batched, "decode_batch", fail_first_batch)
    worker = GenerationWorker(RowEchoModel(), LengthTokenizer(), max_batch_rows=8, batch_wait_ms=300)
    try:
        results = submit_then_read(worker, [request("b0", "aa"), request("b1", "bbbb")])
        assert batch_sizes == [2]
        for request_id in ("b0", "b1"):
            terminal = results[request_id][-1]
            assert (terminal.event, terminal.error_code) == ("error", "model_error"), terminal
            assert "synthetic batch failure" in terminal.message
        assert_worker_still_serves(worker, "b-after")
    finally:
        worker.close()


@pytest.mark.parametrize("max_batch_rows", [1, 8])
def test_single_row_decode_failure_is_a_model_error_and_the_worker_keeps_serving(max_batch_rows):
    model = DecodeFailureModel(min_rows=1)
    worker = GenerationWorker(model, LengthTokenizer(), max_batch_rows=max_batch_rows, batch_wait_ms=0)
    try:
        terminal = run_concurrently(worker, [request("one", "aa")])["one"][-1]
        assert (terminal.event, terminal.error_code) == ("error", "model_error"), terminal
        assert "synthetic decode failure" in terminal.message
        model.min_rows = 2  # let the follow-up single row decode normally
        assert_worker_still_serves(worker, "one-after")
    finally:
        worker.close()


def test_runtime_batch_settings_come_from_config():
    from pathlib import Path
    from egy_ticket_serving.config import override_settings
    from egy_ticket_serving.runtime import load_runtime_config

    runtime_path = Path(__file__).resolve().parents[1] / "configs/runtime-v1.yaml"
    assert load_runtime_config(runtime_path).max_batch_rows == get_settings().serving.max_batch_size
    with override_settings(serving={"max_batch_size": 8, "batch_wait_ms": 25.0}):
        runtime = load_runtime_config(runtime_path)
        assert (runtime.max_batch_rows, runtime.batch_wait_ms) == (8, 25.0)
        worker = GenerationWorker(RowEchoModel(), LengthTokenizer(), runtime.model_copy(update={"constrained_decoding": False}))
        assert (worker.max_batch_rows, worker.batch_wait_seconds) == (8, 0.025)
