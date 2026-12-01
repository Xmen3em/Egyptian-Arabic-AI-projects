"""One model-owning thread with bounded admission and cancellable streaming."""

from dataclasses import dataclass, field
import queue
import threading
import time
from uuid import uuid4

from egy_ticket_serving.prompts import PARSER_VERSION, parse_routing, parse_urgency, render_prompt, system_sha256
from egy_ticket_serving.contracts.api import AdmissionError, StreamEvent, TriageRequest
from egy_ticket_serving.engine.batch import BatchState
from egy_ticket_serving.engine.generation import TokenStep


TERMINAL_EVENTS = {"completed", "cancelled", "error"}


class WorkerStoppedError(RuntimeError):
    pass


@dataclass
class RequestState:
    request: TriageRequest
    input_ids: object
    attention_mask: object
    events: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    accepted_at: float = field(default_factory=time.perf_counter)
    started_at: float | None = None
    first_token_at: float | None = None
    terminal: bool = False
    cleaned_at: float | None = None
    response: StreamEvent | None = None
    closed: threading.Event = field(default_factory=threading.Event)
    drained: threading.Event = field(default_factory=threading.Event)
    settled: threading.Event = field(default_factory=threading.Event)
    reader_started: threading.Event = field(default_factory=threading.Event)
    reserved_tokens: int = 0
    budget_released: bool = False


class TokenTextDecoder:
    """Delay one token so text is never sliced from a changing decoded prefix."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.token_ids = []
        self.emitted_text = ""

    def decode(self, step: TokenStep) -> tuple[int, int, str] | None:
        if not self.token_ids:
            self.token_ids.append(step.token_id)
            return None
        previous_id = self.token_ids[-1]
        previous_sequence = len(self.token_ids) - 1
        self.token_ids.append(step.token_id)
        prefix = self.tokenizer.decode(self.token_ids[:-1], skip_special_tokens=False)
        if prefix.endswith("�"):
            return previous_id, previous_sequence, ""
        if not prefix.startswith(self.emitted_text):
            raise ValueError("decoded token prefix is not append-only")
        delta = prefix[len(self.emitted_text):]
        self.emitted_text = prefix
        return previous_id, previous_sequence, delta

    def finish(self) -> tuple[str, tuple[int, int, str] | None]:
        raw_text = self.tokenizer.decode(self.token_ids, skip_special_tokens=False)
        if not raw_text.startswith(self.emitted_text):
            raise ValueError("decoded token prefix is not append-only")
        if not self.token_ids:
            return raw_text, None
        final_delta = raw_text[len(self.emitted_text):]
        return raw_text, (self.token_ids[-1], len(self.token_ids) - 1, final_delta)


def tokenize_request(tokenizer, request: TriageRequest, max_prompt_tokens: int):
    prompt = render_prompt(tokenizer, request.task, request.text)
    tensors = tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
    if tensors["input_ids"].shape[1] > max_prompt_tokens:
        raise AdmissionError("prompt_too_long", f"prompt exceeds {max_prompt_tokens} tokens")
    return tensors


class GenerationWorker:
    def __init__(self, model, tokenizer, queue_capacity=32, max_prompt_tokens=768,
                 max_input_characters=500, max_output_tokens=64, prompt_candidate="zero_shot",
                 demonstrations=(), runtime=None, trie_factory=None, max_batch_tokens=None):
        self.model = model
        self.tokenizer = tokenizer
        self.max_prompt_tokens = max_prompt_tokens
        self.max_input_characters = max_input_characters
        self.cold_start_seconds = 0.0
        self.max_output_tokens = max_output_tokens
        self.prompt_candidate = prompt_candidate
        self.demonstrations = tuple(demonstrations)
        self.runtime = runtime
        self.max_batch_rows = runtime.max_batch_rows if runtime is not None else 1
        self.max_batch_tokens = max_batch_tokens if max_batch_tokens is not None else (
            runtime.max_batch_tokens if runtime is not None else max_prompt_tokens + queue_capacity * max_output_tokens
        )
        if runtime is not None and runtime.active_slots > self.max_batch_rows:
            raise ValueError("active_slots exceeds the one-row scheduler")
        self._reserved_batch_tokens = 0
        self.constraints = {}
        if runtime is not None and runtime.constrained_decoding:
            from egy_ticket_serving.engine.constraints import CanonicalOutputTrie
            factory = trie_factory or CanonicalOutputTrie
            self.constraints = {task: factory(tokenizer, task) for task in ("routing", "urgency")}
        self._pending = queue.Queue(maxsize=queue_capacity)
        self._requests = {}
        self._lock = threading.RLock()
        self._active_request_id = None
        self._stopping = False
        self._thread = None

    @property
    def is_alive(self):
        with self._lock:
            return not self._stopping and self._thread is not None and self._thread.is_alive()

    def start(self):
        with self._lock:
            if self._stopping:
                raise AdmissionError("worker_stopped", "worker is shutting down")
            if self._thread is not None and not self._thread.is_alive():
                self._stopping = True
                raise AdmissionError("worker_stopped", "model worker stopped; restart the service")
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="generation-worker", daemon=True)
                self._thread.start()

    @property
    def reserved_batch_tokens(self):
        with self._lock:
            return self._reserved_batch_tokens

    @property
    def queue_depth(self):
        return self._pending.qsize()

    @property
    def active_request_id(self):
        with self._lock:
            return self._active_request_id

    def submit(self, request: TriageRequest) -> str:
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
            if len(request.text) > self.max_input_characters:
                raise AdmissionError("invalid_request", f"text exceeds {self.max_input_characters} characters")
            if request.max_output_tokens > self.max_output_tokens:
                raise AdmissionError("invalid_request", f"max_output_tokens exceeds {self.max_output_tokens}")
            prompt = render_prompt(
                self.tokenizer, request.task, request.text,
                self.demonstrations if self.prompt_candidate == "few_shot" else (),
            )
            tensors = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
            if tensors["input_ids"].shape[1] > self.max_prompt_tokens:
                raise AdmissionError("prompt_too_long", f"prompt exceeds {self.max_prompt_tokens} tokens")
            required_tokens = tensors["input_ids"].shape[1] + request.max_output_tokens
            if self._reserved_batch_tokens + required_tokens > self.max_batch_tokens:
                raise AdmissionError("context_budget_exceeded", "admitted prompt and output tokens exceed max_batch_tokens")
            normalized_request = request.model_copy(update={"request_id": request_id})
            state = RequestState(normalized_request, tensors["input_ids"], tensors["attention_mask"])
            state.reserved_tokens = required_tokens
            self._reserved_batch_tokens += required_tokens
            self._requests[request_id] = state
            state.events.put(StreamEvent(event="accepted", request_id=request_id))
            try:
                self._pending.put_nowait(request_id)
            except queue.Full:
                del self._requests[request_id]
                self._release_budget(state)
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
                self._settle(state, None)
        return True

    def events(self, request_id: str):
        with self._lock:
            if request_id not in self._requests:
                raise KeyError(request_id)
            state = self._requests[request_id]
            if not state.closed.is_set():
                state.reader_started.set()
        try:
            while not state.closed.is_set():
                event = state.events.get()
                if event is None or state.closed.is_set():
                    return
                yield event
                if event.event in TERMINAL_EVENTS:
                    return
        finally:
            self.cancel(request_id)
            state.drained.set()

    def close_stream(self, request_id: str):
        with self._lock:
            state = self._requests.get(request_id)
            if state is None:
                return
            state.closed.set()
            if not state.reader_started.is_set():
                state.drained.set()
            state.events.put(None)
        self.cancel(request_id)
        if state.reader_started.is_set() and not state.drained.is_set():
            state.drained.wait(timeout=0.1)
        self._release(state)

    def _release(self, state):
        with self._lock:
            state.cleaned_at = time.perf_counter()
            if state.terminal:
                state.input_ids = None
                state.attention_mask = None
            while not state.events.empty():
                state.events.get_nowait()

    def _emit(self, state, event):
        with self._lock:
            if not state.terminal and not state.closed.is_set():
                state.events.put(event)

    def _run(self):
        try:
            self._serve_requests()
        except Exception as exc:
            with self._lock:
                self._stopping = True
                self._active_request_id = None
                states = list(self._requests.values())
            for state in states:
                self._settle(state, WorkerStoppedError(str(exc)))

    def _serve_requests(self):
        while True:
            request_id = self._pending.get()
            if request_id is None:
                return
            with self._lock:
                state = self._requests.get(request_id)
                if state is None or state.closed.is_set() or state.terminal:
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
                with self._lock:
                    self._active_request_id = None
                self._pending.task_done()
            self._settle(state, error)

    def _run_scheduler(self, state, emit_token):
        batch = BatchState(self.max_batch_rows, self.max_batch_tokens)
        batch.admit(state.request, state.input_ids, state.attention_mask)
        batch.logits_processor = (
            self.constraints[state.request.task].processor(state.input_ids.shape[1])
            if state.request.task in self.constraints else None
        )
        batch.on_emit = emit_token
        return batch.decode_one(self.model, should_cancel=state.cancelled.is_set)

    def _decode(self, state):
        request_id = state.request.request_id
        self._emit(state, StreamEvent(
            event="prefill_started", request_id=request_id,
            prompt_tokens=state.input_ids.shape[1],
            queue_seconds=state.started_at - state.accepted_at,
        ))
        text_decoder = TokenTextDecoder(self.tokenizer)

        def emit_text(token_id: int, sequence: int, text: str):
            if state.first_token_at is None:
                state.first_token_at = time.perf_counter()
            self._emit(state, StreamEvent(
                event="token", request_id=request_id, token_id=token_id,
                text=text, sequence=sequence,
            ))

        def emit_token(step: TokenStep):
            delta = text_decoder.decode(step)
            if delta is not None:
                emit_text(*delta)

        trace = self._run_scheduler(state, emit_token)
        if trace.stop_reason == "cancelled" or state.cancelled.is_set():
            return
        raw_text, final_delta = text_decoder.finish()
        if final_delta is not None:
            emit_text(*final_delta)
        try:
            stripped_text = raw_text.strip()
            parsed = parse_routing(stripped_text) if state.request.task == "routing" else parse_urgency(stripped_text)
            valid_json = True
        except ValueError:
            parsed = None
            valid_json = False
        state.response = StreamEvent(
            event="completed", request_id=request_id, raw_text=raw_text,
            parsed=parsed, valid_json=valid_json, generated_tokens=len(trace.token_ids),
            stop_reason=trace.stop_reason, queue_seconds=state.started_at - state.accepted_at,
            prefill_seconds=trace.prefill_seconds,
            ttft_seconds=(state.first_token_at - state.accepted_at) if state.first_token_at is not None else None,
            total_seconds=time.perf_counter() - state.accepted_at,
            prompt_candidate=self.prompt_candidate, prompt_sha256=system_sha256(state.request.task),
            parser_version=PARSER_VERSION, policy_version=state.request.policy_version,
        )

    def _release_budget(self, state):
        if not state.budget_released:
            self._reserved_batch_tokens -= state.reserved_tokens
            state.budget_released = True

    def _settle(self, state, error):
        with self._lock:
            if state.terminal:
                return
            self._release_budget(state)
            state.terminal = True
            if error is not None:
                error_code = "worker_stopped" if isinstance(error, WorkerStoppedError) else "model_error"
                state.response = StreamEvent(
                    event="error", request_id=state.request.request_id,
                    error_code=error_code, message=f"{type(error).__name__}: {error}",
                )
            elif state.cancelled.is_set() or state.closed.is_set():
                state.response = StreamEvent(event="cancelled", request_id=state.request.request_id)
            elif state.response is None:
                state.response = StreamEvent(
                    event="error", request_id=state.request.request_id,
                    error_code="model_error", message="generation ended without a response",
                )
            state.settled.set()
            if not state.closed.is_set():
                state.events.put(state.response)

    def close(self):
        with self._lock:
            self._stopping = True
            states = list(self._requests.values())
        for state in states:
            state.closed.set()
            state.events.put(None)
            self.cancel(state.request.request_id)
        if self._thread is not None and self._thread.is_alive():
            self._pending.put(None, timeout=10)
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                raise RuntimeError("generation worker did not stop")
        for state in states:
            self._release(state)
            state.drained.set()
