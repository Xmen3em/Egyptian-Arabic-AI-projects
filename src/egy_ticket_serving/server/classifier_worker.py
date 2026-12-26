"""Serve the frozen classifier behind the same interface as the generation worker.

Labelling takes well under a millisecond of pure Python, so there is no queue or model thread: the
answer is ready when submit() returns, and events() only hands it over.
"""

from collections.abc import Iterator
import json
import logging
import threading
import time
from uuid import uuid4

from egy_ticket_serving.contracts.api import AdmissionError, RuntimeConfig, StreamEvent, TriageRequest, check_request_limits
from egy_ticket_serving.frozen_classifier import FrozenClassifier
from egy_ticket_serving.review_rule import ReviewRule


logger = logging.getLogger(__name__)
ANSWER_KEY = {"routing": "route", "urgency": "urgency"}


class ClassifierWorker:
    label_model = "clf-v1"
    max_batch_rows = 1
    max_batch_tokens = 0
    active_request_count = 0
    queue_depth = 0

    def __init__(self, classifier: FrozenClassifier, review_rule: ReviewRule, runtime: RuntimeConfig):
        self.classifier = classifier
        self.review_rule = review_rule
        self.runtime = runtime
        self.queue_capacity = runtime.queue_capacity
        self._answers: dict[str, list[StreamEvent]] = {}
        self._lock = threading.Lock()
        self._running = False
        self._closed = False

    @property
    def is_alive(self) -> bool:
        return self._running and not self._closed

    def start(self) -> None:
        if self._closed:
            raise AdmissionError("worker_stopped", "worker is shutting down")
        self._running = True

    def submit(self, request: TriageRequest) -> str:
        request_id = request.request_id or uuid4().hex
        check_request_limits(request, self.runtime.max_input_characters, self.runtime.max_output_tokens)
        with self._lock:
            if self._closed:
                raise AdmissionError("worker_stopped", "worker is shutting down")
            if request_id in self._answers:
                raise AdmissionError("duplicate_request_id", "duplicate active request ID")
            if len(self._answers) >= self.queue_capacity:
                raise AdmissionError("queue_full", "queue is full")
            self._answers[request_id] = [StreamEvent(event="accepted", request_id=request_id), self._answer(request_id, request)]
        return request_id

    def _answer(self, request_id: str, request: TriageRequest) -> StreamEvent:
        started = time.perf_counter()
        shared = {"request_id": request_id, "label_model": self.label_model, "policy_version": request.policy_version}
        try:
            label = self.classifier.predict(request.text, request.task)
            # Always from the urgency scores, so both tasks give a ticket the same review decision.
            triggers = self.review_rule.triggers(request.text, self.classifier.scores(request.text, "urgency"))
        except Exception as error:
            answer = StreamEvent(event="error", error_code="model_error", message=f"{type(error).__name__}: {error}",
                                 total_seconds=time.perf_counter() - started, **shared)
        else:
            # The rule does not detect the policy's review reasons, so review_reason stays null.
            parsed = {ANSWER_KEY[request.task]: label, "needs_review": bool(triggers), "review_reason": None,
                      "review_triggers": triggers}
            answer = StreamEvent(event="completed", parsed=parsed, raw_text=json.dumps(parsed, separators=(",", ":")),
                                 valid_json=True, generated_tokens=0, total_seconds=time.perf_counter() - started, **shared)
        logger.info("request_terminal", extra={"request_fields": {
            "request_id": request_id, "task": request.task, "label_model": self.label_model,
            "total_seconds": answer.total_seconds, "error_code": answer.error_code,
        }})
        return answer

    def events(self, request_id: str) -> Iterator[StreamEvent]:
        with self._lock:
            answer = self._answers[request_id]
        yield from answer

    def cancel(self, request_id: str) -> bool:
        """Nothing is ever pending: an accepted request already has its answer."""
        return False

    def close_stream(self, request_id: str) -> None:
        with self._lock:
            self._answers.pop(request_id, None)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._answers.clear()
