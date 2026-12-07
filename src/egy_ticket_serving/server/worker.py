"""One model-owning thread with bounded admission and cancellable streaming."""

from dataclasses import dataclass, field
import logging
import queue
import threading
import time
from uuid import uuid4

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.prompts import PARSER_VERSION, parse_routing, parse_urgency, render_prompt, system_sha256
from egy_ticket_serving.contracts.api import AdmissionError, StreamEvent, TriageRequest
from egy_ticket_serving.engine.batch import BatchState
from egy_ticket_serving.engine.constraints import PrefixConstraintProcessor
from egy_ticket_serving.engine.generation import TokenStep


TERMINAL_EVENTS = {"completed", "cancelled", "error"}
logger = logging.getLogger(__name__)


class ClientTooSlowError(RuntimeError):
    pass


class DeadlineExceededError(RuntimeError):
    pass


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
    event_capacity: int = 32
    event_timeout_seconds: float = 1.0
    deadline_at: float = 0.0
    heartbeat_seconds: float = 1.0
    data_events: int = 0
    prefill_seconds: float | None = None
    decode_seconds: float | None = None
    generated_tokens: int = 0
    stop_reason: str | None = None
    deadline_timer: threading.Timer | None = None


@dataclass
class _RowStream:
    text_decoder: "TokenTextDecoder"
    emit_token: object
    emit_text: object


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
    _SETTING_NAMES = (
        "queue_capacity", "max_prompt_tokens", "max_input_characters", "max_output_tokens",
        "prompt_candidate", "event_queue_capacity", "event_queue_timeout_seconds",
        "deadline_seconds", "heartbeat_seconds", "max_batch_rows", "batch_wait_ms",
    )

    def __init__(self, model, tokenizer, runtime=None, *, demonstrations=(), trie_factory=None,
                 max_batch_tokens=None, **overrides):
        """Limits come from ``runtime`` when given, else from ``config.WorkerDefaults``.

        ``overrides`` may replace individual default limits when no runtime is given.
        """
        unknown = set(overrides) - set(self._SETTING_NAMES)
        if unknown:
            raise TypeError(f"unknown worker settings: {sorted(unknown)}")
        if runtime is not None and overrides:
            raise ValueError("pass limits through runtime or overrides, not both")
        source = runtime if runtime is not None else get_settings().worker.model_copy(update=overrides)
        self.model = model
        self.tokenizer = tokenizer
        self.cold_start_seconds = 0.0
        self.demonstrations = tuple(demonstrations)
        self.runtime = runtime
        queue_capacity = source.queue_capacity
        self.max_prompt_tokens = source.max_prompt_tokens
        self.max_input_characters = source.max_input_characters
        self.max_output_tokens = source.max_output_tokens
        self.prompt_candidate = source.prompt_candidate
        self.event_queue_capacity = source.event_queue_capacity
        self.event_queue_timeout_seconds = source.event_queue_timeout_seconds
        self.deadline_seconds = source.deadline_seconds
        self.heartbeat_seconds = source.heartbeat_seconds
        self.max_batch_rows = source.max_batch_rows
        self.batch_wait_seconds = source.batch_wait_ms / 1000.0
        self.max_batch_tokens = max_batch_tokens if max_batch_tokens is not None else (
            runtime.max_batch_tokens if runtime is not None else self.max_prompt_tokens + queue_capacity * self.max_output_tokens
        )
        if runtime is not None and runtime.active_slots > self.max_batch_rows:
            raise ValueError("active_slots exceeds max_batch_rows")
        self._reserved_batch_tokens = 0
        self.constraints = {}
        self.minimum_constrained_tokens = 0
        if runtime is not None and runtime.constrained_decoding:
            from egy_ticket_serving.engine.constraints import CanonicalOutputTrie
            factory = trie_factory or CanonicalOutputTrie
            self.constraints = {task: factory(tokenizer, task) for task in ("routing", "urgency")}
            self.minimum_constrained_tokens = max(trie.max_output_tokens for trie in self.constraints.values()) + 1
            if self.max_output_tokens < self.minimum_constrained_tokens:
                raise ValueError(f"constrained decoding requires at least {self.minimum_constrained_tokens} output tokens")
        self._pending = queue.Queue()
        self._pending_capacity = queue_capacity
        self._requests = {}
        self._lock = threading.RLock()
        self._event_changed = threading.Condition(self._lock)
        self._active_request_id = None
        self._active_request_ids = set()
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
        with self._lock:
            return self._live_pending_count()

    @property
    def active_request_id(self):
        with self._lock:
            if self._active_request_id is not None:
                return self._active_request_id
            return next(iter(sorted(self._active_request_ids)), None)

    @property
    def active_request_count(self):
        with self._lock:
            return len(self._active_request_ids) or int(self._active_request_id is not None)

    def _live_pending_count(self):
        with self._pending.mutex:
            return sum(
                not state.terminal and not state.closed.is_set()
                for state in self._pending.queue if state is not None
            )

    def _prune_reclaimed_requests(self):
        self._requests = {
            key: state for key, state in self._requests.items()
            if state.cleaned_at is None
        }

    def _validate_request_limits(self, request: TriageRequest):
        if len(request.text) > self.max_input_characters:
            raise AdmissionError("invalid_request", f"text exceeds {self.max_input_characters} characters")
        if request.max_output_tokens > self.max_output_tokens:
            raise AdmissionError("invalid_request", f"max_output_tokens exceeds {self.max_output_tokens}")
        if self.minimum_constrained_tokens and request.max_output_tokens < self.minimum_constrained_tokens:
            raise AdmissionError("invalid_request", f"constrained decoding requires at least {self.minimum_constrained_tokens} output tokens")

    def submit(self, request: TriageRequest) -> str:
        request_id = request.request_id or uuid4().hex
        with self._lock:
            if self._stopping:
                raise AdmissionError("worker_stopped", "worker is shutting down")
            self._prune_reclaimed_requests()
            if request_id in self._requests:
                raise AdmissionError("duplicate_request_id", "duplicate active request ID")
            self._validate_request_limits(request)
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
            state = RequestState(
                normalized_request, tensors["input_ids"], tensors["attention_mask"],
                events=queue.Queue(maxsize=self.event_queue_capacity + 1),
                event_capacity=self.event_queue_capacity,
                event_timeout_seconds=self.event_queue_timeout_seconds,
                deadline_at=time.perf_counter() + self.deadline_seconds,
                heartbeat_seconds=self.heartbeat_seconds,
            )
            state.reserved_tokens = required_tokens
            self.start()
            self._reserved_batch_tokens += required_tokens
            self._requests[request_id] = state
            self._offer(state, StreamEvent(event="accepted", request_id=request_id))
            if self._live_pending_count() >= self._pending_capacity:
                del self._requests[request_id]
                self._release_budget(state)
                raise AdmissionError("queue_full", "queue is full")
            self._pending.put_nowait(state)
            state.deadline_timer = threading.Timer(self.deadline_seconds, self._expire, args=(state,))
            state.deadline_timer.daemon = True
            state.deadline_timer.start()
            return request_id

    def cancel(self, request_id: str) -> bool:
        with self._event_changed:
            state = self._requests.get(request_id)
            if state is None or state.terminal:
                return False
            state.cancelled.set()
            self._event_changed.notify_all()
            if state.started_at is None:
                self._settle(state, None)
            return True

    def _expire(self, state):
        self._settle(state, DeadlineExceededError("request deadline exceeded"))

    def events(self, request_id: str):
        with self._lock:
            if request_id not in self._requests:
                raise KeyError(request_id)
            state = self._requests[request_id]
            if not state.closed.is_set():
                state.reader_started.set()
        next_heartbeat = time.perf_counter() + state.heartbeat_seconds
        try:
            while not state.closed.is_set():
                try:
                    event = state.events.get(timeout=min(state.heartbeat_seconds, 0.05))
                except queue.Empty:
                    if state.started_at is None and not state.terminal and time.perf_counter() >= next_heartbeat:
                        next_heartbeat = time.perf_counter() + state.heartbeat_seconds
                        yield ": heartbeat\n\n"
                    continue
                if event is None or state.closed.is_set():
                    return
                if event.event not in TERMINAL_EVENTS:
                    with self._event_changed:
                        state.data_events -= 1
                        self._event_changed.notify_all()
                yield event
                if event.event in TERMINAL_EVENTS:
                    return
        finally:
            self.cancel(request_id)
            state.drained.set()
            if state.terminal:
                self._release(state)

    def close_stream(self, request_id: str):
        with self._event_changed:
            state = self._requests.get(request_id)
            if state is None:
                return
            state.closed.set()
            self._event_changed.notify_all()
            if not state.reader_started.is_set():
                state.drained.set()
        self.cancel(request_id)
        if state.reader_started.is_set() and not state.drained.is_set():
            state.drained.wait(timeout=0.1)
        self._release(state)

    def _release(self, state):
        with self._event_changed:
            if state.cleaned_at is not None:
                return
            state.cleaned_at = time.perf_counter()
            if state.terminal:
                state.input_ids = None
                state.attention_mask = None
            while not state.events.empty():
                state.events.get_nowait()
            state.data_events = 0
            self._event_changed.notify_all()

    def _offer(self, state, event):
        expires = time.perf_counter() + state.event_timeout_seconds
        with self._event_changed:
            while not state.closed.is_set() and not state.cancelled.is_set() and not state.terminal:
                if state.data_events < state.event_capacity:
                    state.events.put_nowait(event)
                    state.data_events += 1
                    return True
                remaining = expires - time.perf_counter()
                if remaining <= 0:
                    raise ClientTooSlowError("client event queue timed out")
                self._event_changed.wait(min(remaining, 0.05))
            return False

    def _emit(self, state, event):
        self._offer(state, event)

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
            state = self._pending.get()
            if state is None:
                self._pending.task_done()
                return
            if self.max_batch_rows > 1:
                if self._serve_batch(state):
                    return
                continue
            request_id = state.request.request_id
            with self._lock:
                if self._active_request_id is not None and self._active_request_id != request_id:
                    self._active_request_id = None
                if self._requests.get(request_id) is not state or state.closed.is_set() or state.terminal:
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

    def _claim(self, state) -> bool:
        """Take a dequeued request for decoding, or retire a stale queue entry."""
        with self._lock:
            request_id = state.request.request_id
            if self._requests.get(request_id) is not state or state.closed.is_set() or state.terminal:
                self._pending.task_done()
                return False
            self._active_request_ids.add(request_id)
            return True

    def _collect_batch(self, first) -> tuple[list, bool]:
        """Gather up to max_batch_rows live requests, waiting at most batch_wait_seconds."""
        states = [first] if self._claim(first) else []
        stop = False
        deadline = time.perf_counter() + self.batch_wait_seconds
        while len(states) < self.max_batch_rows:
            remaining = deadline - time.perf_counter()
            try:
                state = self._pending.get(timeout=remaining) if remaining > 0 else self._pending.get_nowait()
            except queue.Empty:
                break
            if state is None:
                self._pending.task_done()
                stop = True
                break
            if self._claim(state):
                states.append(state)
        return states, stop

    def _serve_batch(self, first) -> bool:
        """Decode one static batch; returns True when shutdown was requested."""
        states, stop = self._collect_batch(first)
        started = time.perf_counter()
        for state in states:
            state.started_at = started
        errors = {}
        try:
            if len(states) == 1:
                try:
                    self._decode(states[0])
                except Exception as exc:
                    errors[id(states[0])] = exc
            elif states:
                try:
                    errors = self._decode_batch(states)
                except Exception as exc:
                    # Backstop: _decode_batch contains its own failures, but nothing raised in the
                    # batch path may reach _run, which would stop the worker for every request.
                    logger.exception("batch_decode_failed")
                    errors = {id(state): exc for state in states}
        finally:
            for state in states:
                state.input_ids = None
                state.attention_mask = None
                with self._lock:
                    self._active_request_ids.discard(state.request.request_id)
                self._pending.task_done()
        for state in states:
            self._settle(state, errors.get(id(state)))
        return stop

    def _decode_batch(self, states) -> dict:
        """Run live rows together and return ``{id(state): exception}`` for the rows that failed.

        Which rows a failure lands on depends on where it is raised:

        - ``_begin`` (sending ``prefill_started``) raises: only that row; it is left out of the batch.
        - Prefill raises: ``decode_batch`` bisects the batch and retries each half, so only a row
          that still fails on its own gets the error.
        - A row's token callback or ``_finish`` raises: only that row.
        - The batched forward of a decode step raises: every row still active at that step gets
          the same exception, after the tokens it has already streamed. Rows that had already
          stopped (EOS, ``max_new_tokens``, cancellation) keep their own result.
        - Anything else raised after the live rows are built (``BatchRow`` construction,
          ``decode_batch`` outside the cases above, the outcome loop): every live row gets that
          exception unless it already has an error of its own, including rows whose result was
          already built. Rows are never re-run, because they may have streamed tokens.

        ``_settle`` turns each recorded exception into ``error_code="model_error"``, except
        ``ClientTooSlowError`` from a full client event queue, which becomes ``client_too_slow``.
        None of them stops the worker.
        """
        from egy_ticket_serving.engine.batched import BatchRow, decode_batch

        errors = {}
        live = []
        for state in states:
            if state.terminal or state.cancelled.is_set():
                continue
            try:
                live.append((state, self._begin(state)))
            except Exception as exc:
                errors[id(state)] = exc
        if not live:
            return errors
        try:
            rows = [BatchRow(
                input_ids=state.input_ids, attention_mask=state.attention_mask,
                max_new_tokens=state.request.max_output_tokens,
                trie=self.constraints.get(state.request.task),
                on_token=stream.emit_token,
                should_cancel=lambda state=state: state.cancelled.is_set() or state.terminal,
            ) for state, stream in live]
            settings = get_settings().model
            outcomes = decode_batch(self.model, rows, pad_token_id=settings.pad_token_id, eos_token_ids=settings.eos_token_ids)
            for (state, stream), outcome in zip(live, outcomes):
                if outcome.error is not None:
                    errors[id(state)] = outcome.error
                    continue
                try:
                    self._finish(state, outcome.trace, stream)
                except Exception as exc:
                    errors[id(state)] = exc
        except Exception as exc:
            # Rows may already have streamed tokens, so they are failed, never re-run: a re-run
            # would repeat token events and timing. A row's own earlier error is kept.
            logger.exception("batch_decode_failed")
            for state, _ in live:
                errors.setdefault(id(state), exc)
        return errors

    def _run_scheduler(self, state, emit_token):
        batch = BatchState(self.max_batch_rows, self.max_batch_tokens)
        batch.admit(state.request, state.input_ids, state.attention_mask)
        batch.logits_processor = (
            PrefixConstraintProcessor.from_attention_mask([self.constraints[state.request.task]], state.attention_mask)
            if state.request.task in self.constraints else None
        )
        batch.on_emit = emit_token
        return batch.decode_one(self.model, should_cancel=lambda: state.cancelled.is_set() or state.terminal)

    def _decode(self, state):
        if state.terminal:
            return
        if state.cancelled.is_set():
            return
        stream = self._begin(state)
        trace = self._run_scheduler(state, stream.emit_token)
        self._finish(state, trace, stream)

    def _begin(self, state) -> "_RowStream":
        """Send prefill_started and build the per-request token-to-SSE emitter."""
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

        return _RowStream(text_decoder, emit_token, emit_text)

    def _finish(self, state, trace, stream: "_RowStream"):
        """Record timing, flush the last text delta, and build the completed event."""
        request_id = state.request.request_id
        state.prefill_seconds = trace.prefill_seconds
        state.decode_seconds = trace.total_decode_seconds
        state.generated_tokens = len(trace.token_ids)
        state.stop_reason = trace.stop_reason
        if state.terminal or trace.stop_reason == "cancelled" or state.cancelled.is_set():
            return
        raw_text, final_delta = stream.text_decoder.finish()
        if final_delta is not None:
            stream.emit_text(*final_delta)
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
        with self._event_changed:
            if state.terminal:
                return
            if state.deadline_timer is not None:
                state.deadline_timer.cancel()
            self._release_budget(state)
            state.terminal = True
            if isinstance(error, ClientTooSlowError):
                state.cancelled.set()
            if error is not None:
                if isinstance(error, DeadlineExceededError):
                    error_code = "deadline_exceeded"
                elif isinstance(error, ClientTooSlowError):
                    error_code = "client_too_slow"
                elif isinstance(error, WorkerStoppedError):
                    error_code = "worker_stopped"
                else:
                    error_code = "model_error"
                state.response = StreamEvent(
                    event="error", request_id=state.request.request_id,
                    error_code=error_code, message=f"{type(error).__name__}: {error}",
                    queue_seconds=(state.started_at or time.perf_counter()) - state.accepted_at,
                    prefill_seconds=state.prefill_seconds,
                    total_seconds=time.perf_counter() - state.accepted_at,
                    prompt_candidate=self.prompt_candidate,
                    parser_version=PARSER_VERSION, policy_version=state.request.policy_version,
                )
            elif state.cancelled.is_set() or state.closed.is_set():
                state.response = StreamEvent(
                    event="cancelled", request_id=state.request.request_id,
                    queue_seconds=(state.started_at or time.perf_counter()) - state.accepted_at,
                    total_seconds=time.perf_counter() - state.accepted_at,
                )
            elif state.response is None:
                state.response = StreamEvent(
                    event="error", request_id=state.request.request_id,
                    error_code="model_error", message="generation ended without a response",
                    total_seconds=time.perf_counter() - state.accepted_at,
                )
            state.settled.set()
            if not state.closed.is_set():
                state.events.put_nowait(state.response)
            self._event_changed.notify_all()
            response = state.response
            logger.info("request_terminal", extra={"request_fields": {
                "request_id": state.request.request_id,
                "task": state.request.task,
                "prompt_candidate": self.prompt_candidate,
                "queue_seconds": (state.started_at or time.perf_counter()) - state.accepted_at,
                "prefill_seconds": state.prefill_seconds,
                "decode_seconds": state.decode_seconds,
                "generated_tokens": state.generated_tokens or response.generated_tokens,
                "stop_reason": state.stop_reason or response.stop_reason,
                "error_code": response.error_code,
            }})

    def close(self):
        with self._event_changed:
            self._stopping = True
            states = list(self._requests.values())
            for state in states:
                state.closed.set()
                self._event_changed.notify_all()
        for state in states:
            self.cancel(state.request.request_id)
        if self._thread is not None and self._thread.is_alive():
            self._pending.put_nowait(None)
            self._thread.join(timeout=10)
            if self._thread.is_alive():
                raise RuntimeError("generation worker did not stop")
        for state in states:
            self._release(state)
            state.drained.set()
