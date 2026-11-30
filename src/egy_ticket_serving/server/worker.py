"""One model-owning thread with bounded admission and cancellable streaming."""

from dataclasses import dataclass, field
import queue
import threading
import time
from uuid import uuid4

from evaluation.smoke import parse_routing, parse_urgency, render_prompt
from egy_ticket_serving.contracts.api import AdmissionError, StreamEvent, TriageRequest
from egy_ticket_serving.engine.cached import decode_cached
from egy_ticket_serving.engine.generation import DecodeConfig, TokenStep


TERMINAL_EVENTS = {"completed", "cancelled", "error"}


@dataclass
class RequestState:
    request: TriageRequest
    input_ids: object
    attention_mask: object
    events: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    accepted_at: float = field(default_factory=time.perf_counter)
    started_at: float | None = None
    terminal: bool = False
    cleaned_at: float | None = None
    response: StreamEvent | None = None


class GenerationWorker:
    def __init__(self, model, tokenizer, queue_capacity=32):
        self.model = model
        self.tokenizer = tokenizer
        self.queue_capacity = queue_capacity
        self._pending = queue.Queue(maxsize=queue_capacity)
        self._requests = {}
        self._lock = threading.RLock()
        self._active_request_id = None
        self._stopping = False
        self._thread = None

    @property
    def is_alive(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        with self._lock:
            if self._stopping:
                raise AdmissionError("worker_stopped", "worker is shutting down")
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="generation-worker", daemon=True)
                self._thread.start()

    @property
    def active_request_id(self):
        return self._active_request_id

    def submit(self, request: TriageRequest, tensors=None) -> str:
        request_id = request.request_id or uuid4().hex
        with self._lock:
            if self._stopping:
                raise AdmissionError("worker_stopped", "worker is shutting down")
            now = time.perf_counter()
            self._requests = {
                key: state for key, state in self._requests.items()
                if state.cleaned_at is None or now - state.cleaned_at < 5
            }
            if request_id in self._requests:
                raise AdmissionError("duplicate_request_id", "duplicate active request ID")
            if tensors is None:
                prompt = render_prompt(self.tokenizer, request.task, request.text)
                tensors = self.tokenizer(
                    prompt, return_tensors="pt", add_special_tokens=False, truncation=False,
                )
            state = RequestState(request, tensors["input_ids"], tensors["attention_mask"])
            state.events.put(StreamEvent(event="accepted", request_id=request_id))
            self._requests[request_id] = state
            try:
                self._pending.put_nowait(request_id)
            except queue.Full:
                del self._requests[request_id]
                raise AdmissionError("queue_full", "queue is full") from None
        self.start()
        return request_id

    def cancel(self, request_id: str) -> bool:
        with self._lock:
            state = self._requests.get(request_id)
            if state is None or state.terminal:
                return False
            state.cancelled.set()
            if state.started_at is None:
                state.terminal = True
                state.response = StreamEvent(event="cancelled", request_id=request_id)
                state.events.put(state.response)
        return True

    def events(self, request_id: str):
        with self._lock:
            if request_id not in self._requests:
                raise KeyError(request_id)
            state = self._requests[request_id]
        while True:
            event = state.events.get()
            yield event
            if event.event in TERMINAL_EVENTS:
                return

    def close_stream(self, request_id: str):
        self.cancel(request_id)
        with self._lock:
            state = self._requests.get(request_id)
            if state is None:
                return
            state.terminal = True
            state.cleaned_at = time.perf_counter()
            state.input_ids = None
            state.attention_mask = None

    def _emit(self, state, event):
        with self._lock:
            if state.terminal:
                return
            state.events.put(event)

    def _run(self):
        while True:
            request_id = self._pending.get()
            if request_id is None:
                return
            with self._lock:
                state = self._requests.get(request_id)
                if state is None or state.cleaned_at is not None or state.terminal:
                    self._pending.task_done()
                    continue
                self._active_request_id = request_id
                state.started_at = time.perf_counter()
            error = None
            try:
                self._decode(state)
            except Exception as exc:
                error = exc
            finally:
                state.input_ids = None
                state.attention_mask = None
                self._active_request_id = None
                self._pending.task_done()
            self._settle(state, error)

    def _decode(self, state):
        request_id = state.request.request_id
        self._emit(state, StreamEvent(
            event="prefill_started", request_id=request_id,
            queue_seconds=time.perf_counter() - state.accepted_at,
        ))
        text_parts = []

        def emit_token(step: TokenStep):
            text = self.tokenizer.decode([step.token_id], skip_special_tokens=True)
            text_parts.append(text)
            self._emit(state, StreamEvent(
                event="token", request_id=request_id, token_id=step.token_id,
                text=text, sequence=step.sequence,
            ))

        trace = decode_cached(
            self.model, state.input_ids, state.attention_mask,
            DecodeConfig(max_new_tokens=state.request.max_output_tokens),
            on_token=emit_token, should_cancel=state.cancelled.is_set,
        )
        if trace.stop_reason == "cancelled" or state.cancelled.is_set():
            return
        raw_text = "".join(text_parts).strip()
        if state.cancelled.is_set():
            return
        try:
            parsed = parse_routing(raw_text) if state.request.task == "routing" else parse_urgency(raw_text)
            valid_json = True
        except ValueError:
            parsed = None
            valid_json = False
        state.response = StreamEvent(
            event="completed", request_id=request_id, raw_text=raw_text,
            parsed=parsed, valid_json=valid_json, generated_tokens=len(trace.token_ids),
            stop_reason=trace.stop_reason, queue_seconds=state.started_at - state.accepted_at,
            prefill_seconds=trace.prefill_seconds, ttft_seconds=trace.ttft_seconds,
            total_seconds=trace.total_decode_seconds,
        )

    def _settle(self, state, error):
        with self._lock:
            if state.terminal:
                return
            state.terminal = True
            if error is not None:
                state.response = StreamEvent(
                    event="error", request_id=state.request.request_id,
                    error_code="model_error", message=f"{type(error).__name__}: {error}",
                )
            elif state.cancelled.is_set():
                state.response = StreamEvent(event="cancelled", request_id=state.request.request_id)
            elif state.response is None:
                state.response = StreamEvent(
                    event="error", request_id=state.request.request_id,
                    error_code="model_error", message="generation ended without a response",
                )
            state.events.put(state.response)

    def close(self):
        with self._lock:
            if self._stopping:
                return
            self._stopping = True
            states = list(self._requests.values())
        for state in states:
            self.cancel(state.request.request_id)
        if self._thread is not None:
            self._pending.put(None)
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                raise RuntimeError("generation worker did not stop")
