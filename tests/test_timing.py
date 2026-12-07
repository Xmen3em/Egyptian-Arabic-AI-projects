from types import SimpleNamespace

import torch

from egy_ticket_serving.engine.cached import decode_cached
from egy_ticket_serving.engine.generation import DecodeConfig
from egy_ticket_serving.runtime import load_runtime_config
from egy_ticket_serving.server.worker import GenerationWorker
from tests.test_worker import WorkerModel, WorkerTokenizer, request


def test_logits_are_opt_in_for_serving_but_available_for_parity():
    model = WorkerModel()
    inputs = torch.tensor([[11, 12]])
    mask = torch.ones_like(inputs)
    serving = decode_cached(model, inputs, mask, DecodeConfig(max_new_tokens=2))
    parity = decode_cached(model, inputs, mask, DecodeConfig(max_new_tokens=2), collect_logits=True)
    assert serving.steps[0].logits is None
    assert parity.steps[0].logits is not None


def test_prefill_excludes_setup_and_extraction(monkeypatch):
    import egy_ticket_serving.engine.cached as cached
    clock = iter([0.0, 2.0, 3.0, 3.5, 4.0, 5.0])
    monkeypatch.setattr(cached.time, "perf_counter", lambda: next(clock, 5.0))
    monkeypatch.setattr(cached, "validate_inputs", lambda *args: None)
    monkeypatch.setattr(cached, "new_cache", lambda model: None)
    class Model:
        def __call__(self, **kwargs):
            return SimpleNamespace(logits=torch.tensor([[[0.0]]]), cache=None)
    monkeypatch.setattr(Model, "__call__", lambda self, **kwargs: SimpleNamespace(logits=torch.tensor([[[0.0]]]), cache=None))
    trace = decode_cached(Model(), torch.tensor([[11]]), torch.tensor([[1]]), DecodeConfig(max_new_tokens=1, eos_token_ids=(0, 0)))
    assert trace.prefill_seconds == 1.0


def test_runtime_declares_eager_and_thread_count():
    config = load_runtime_config(__import__("pathlib").Path("configs/runtime-v1.yaml"))
    assert config.attn_implementation == "eager"
    assert config.torch_num_threads > 0
    import yaml
    prompts = yaml.safe_load(__import__("pathlib").Path("configs/prompts-v1.yaml").read_text())
    assert (prompts["attn_implementation"], prompts["torch_num_threads"]) == ("eager", config.torch_num_threads)


def test_request_clocks_include_queue_and_terminal_time(monkeypatch):
    import itertools
    import egy_ticket_serving.server.worker as worker_module
    # Replace only the worker module's ``time`` binding (it uses nothing but perf_counter).
    # The shared ``time`` module stays real, so the engine's prefill timing never mixes
    # fake and real clock values.
    ticks = itertools.count(100.0, 0.5)
    monkeypatch.setattr(worker_module, "time", SimpleNamespace(perf_counter=lambda: next(ticks)))
    stream = GenerationWorker(WorkerModel(), WorkerTokenizer())
    try:
        stream.start = lambda: None
        stream.model.worker_thread = __import__("threading").get_ident()
        stream.submit(request())
        state = stream._requests["one"]
        state.accepted_at = 100.0
        state.started_at = 102.0
        trace = stream._decode(state)
        assert state.response.queue_seconds == 2.0
        assert state.response.prefill_seconds >= 0
        assert state.response.total_seconds > state.response.prefill_seconds
    finally:
        stream.close()
