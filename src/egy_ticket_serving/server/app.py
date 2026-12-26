"""FastAPI adapter for the configured label model: the frozen classifier or the generation engine.

torch and transformers are imported only when the prompt is served, because importing them costs
time and memory that the classifier does not need.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
import anyio

from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.api import AdmissionError, TriageRequest, encode_sse
from egy_ticket_serving.frozen_classifier import MANIFEST as CLASSIFIER_MANIFEST, load_frozen_classifier
from egy_ticket_serving.prompts import (
    PARSER_VERSION, ROUTING_SYSTEM_SHA256, URGENCY_SYSTEM_SHA256,
)
from egy_ticket_serving.review_rule import MANIFEST as REVIEW_RULE_MANIFEST, load_review_rule
from egy_ticket_serving.runtime import load_demonstrations, load_runtime_config, preflight_model, read_yaml, verify_pinned_files
from egy_ticket_serving.server import identity
from egy_ticket_serving.server.api_key import RequireApiKey, read_api_key
from egy_ticket_serving.server.classifier_worker import ClassifierWorker

if TYPE_CHECKING:
    from egy_ticket_serving.server.worker import GenerationWorker

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
SERVER_RUNTIME = CONFIGS / "runtime-v2.yaml"


class BoundedRequestBody:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return
        headers = dict(scope.get("headers", []))
        try:
            declared = int(headers.get(b"content-length", "0"))
        except ValueError:
            declared = 0
        limit = get_settings().serving.request_body_max_bytes
        if declared > limit:
            await self._reject(send, limit)
            return
        body = bytearray()
        disconnected = False
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
                break
            incoming = message.get("body", b"")
            if len(body) + len(incoming) > limit:
                await self._reject(send, limit)
                return
            body.extend(incoming)
            if not message.get("more_body"):
                break
        replayed = False

        async def replay_receive():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(body), "more_body": False}
            if disconnected:
                return {"type": "http.disconnect"}
            return await receive()

        await self.app(scope, replay_receive, send)

    async def _reject(self, send, limit):
        body = json.dumps({"error": {"code": "payload_too_large", "message": f"request body exceeds {limit} bytes"}}).encode()
        await send({"type": "http.response.start", "status": 413, "headers": [(b"content-type", b"application/json")]})
        await send({"type": "http.response.body", "body": body})


def _prompt_versions(worker: "GenerationWorker", runtime) -> dict:
    import torch
    from transformers import __version__ as transformers_version
    model_settings = get_settings().model
    return {
        "model_id": model_settings.model_id, "model_revision": model_settings.revision,
        "prompt_candidate": worker.prompt_candidate,
        "routing_system_sha256": ROUTING_SYSTEM_SHA256, "urgency_system_sha256": URGENCY_SYSTEM_SHA256,
        "prompt_sha256": {"routing": ROUTING_SYSTEM_SHA256, "urgency": URGENCY_SYSTEM_SHA256},
        "parser_version": PARSER_VERSION, "max_prompt_tokens": runtime.max_prompt_tokens,
        "attn_implementation": getattr(worker.model.config, "_attn_implementation", None) or "eager",
        "torch_num_threads": torch.get_num_threads(), "torch_version": torch.__version__,
        "transformers_version": transformers_version,
    }


def create_app(
    worker: "GenerationWorker | ClassifierWorker", runtime_path: Path, prompts_path: Path | None = None,
    *, runtime_overrides: dict | None = None, api_key: str | None = None,
) -> FastAPI:
    """The API. ``main`` always passes the key; only in-process tests and runners leave it out."""
    if prompts_path is None:
        prompts_path = runtime_path.parent / "prompts-v1.yaml"
    runtime = runtime_config(runtime_path, runtime_overrides)
    if worker.runtime is not None and runtime != worker.runtime:
        raise ValueError("worker and app runtime configurations differ")
    read_yaml(prompts_path)
    serves_prompt = worker.label_model == "prompt-v1"

    @asynccontextmanager
    async def lifespan(app):
        app.state.worker.start()
        try:
            yield
        finally:
            app.state.worker.close()

    # Behind an HTTPS proxy the server sees plain HTTP, so its redirect for a trailing slash would send
    # the client, with its API key, to an http:// address.
    app = FastAPI(title="Egy Ticket Serving", version="0.1.0", lifespan=lifespan, redirect_slashes=False)
    app.add_middleware(BoundedRequestBody)
    if api_key is not None:
        app.add_middleware(RequireApiKey, key=api_key)
    app.state.worker = worker
    app.state.runtime = runtime
    version_identity = {
        "config_hash": identity.config_hash(runtime),
        "label_model": worker.label_model,
        "human_review": {"name": "prompt-v1"} if serves_prompt else worker.review_rule.manifest,
    }
    if serves_prompt:
        version_identity |= {
            "constrained_decoding": bool(worker.constraints),
            "few_shot_demonstrations_hash": identity.few_shot_demonstrations_hash(worker),
            "trie_identity": identity.trie_identity(worker),
            "tokenizer_identity": identity.tokenizer_identity(worker),
        }
    else:
        version_identity["classifier"] = worker.classifier.manifest

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        details = [{"location": list(error["loc"]), "type": error["type"], "message": error["msg"]} for error in exc.errors()]
        return JSONResponse(status_code=422, content={"error": {"code": "invalid_request", "message": "request validation failed", "details": details}})

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.get("/readyz")
    async def ready():
        worker = app.state.worker
        ready = worker.is_alive
        return JSONResponse(status_code=200 if ready else 503, content={
            "ready": ready,
            # Most requests the worker decodes together in one batch: its effective
            # max_batch_rows, i.e. the concurrency ceiling. 1 means one request at a time.
            "max_batch_size": worker.max_batch_rows,
            # Requests decoding right now (live, never above max_batch_size).
            "active_requests": worker.active_request_count,
            # Admitted requests still waiting for a batch.
            "queue_depth": worker.queue_depth,
            # Prompt + output token budget shared by active and queued requests at admission.
            "max_batch_tokens": worker.max_batch_tokens,
            # runtime.active_slots as configured. Only checked at startup
            # (active_slots <= max_batch_size); it does not limit concurrency.
            "configured_active_slots": runtime.active_slots,
        })

    @app.get("/v1/versions")
    async def versions():
        return {
            "runtime_version": runtime.runtime_version, "policy_version": runtime.policy_version,
            "adapter_id": "base", "prompt_logging": False, "max_output_tokens": runtime.max_output_tokens,
            **(_prompt_versions(worker, runtime) if serves_prompt else {}),
            **version_identity,
        }

    @app.post("/v1/requests/{request_id}:cancel")
    async def cancel(request_id: str):
        if not app.state.worker.cancel(request_id):
            return JSONResponse(status_code=404, content={"error": {"code": "unknown_request", "message": "unknown or terminal request"}})
        return {"request_id": request_id, "cancel_requested": True}

    @app.post("/v1/triage:stream")
    async def stream(triage: TriageRequest, request: Request):
        try:
            request_id = app.state.worker.submit(triage)
        except AdmissionError as exc:
            status = exc.status_code
            return JSONResponse(status_code=status, content={"error": {"code": exc.code, "message": str(exc)}})

        async def event_stream() -> AsyncIterator[str]:
            try:
                iterator = app.state.worker.events(request_id)
                while (event := await anyio.to_thread.run_sync(next, iterator, None, abandon_on_cancel=True)) is not None:
                    yield event if isinstance(event, str) else encode_sse(event)
            finally:
                app.state.worker.close_stream(request_id)

        return StreamingResponse(event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return app


def runtime_config(runtime_path: Path, overrides: dict | None = None):
    """The RuntimeConfig a worker is built with: the loaded config plus any overrides."""
    runtime = load_runtime_config(runtime_path)
    return runtime.model_copy(update=overrides) if overrides else runtime


def load_runtime_worker(runtime_path: Path, prompts_path: Path | None = None, *,
                        runtime_overrides: dict | None = None) -> "GenerationWorker | ClassifierWorker":
    """Load the configured label model. A model that cannot load is an error, never a silent switch."""
    if prompts_path is None:
        prompts_path = runtime_path.parent / "prompts-v1.yaml"
    read_yaml(prompts_path)
    runtime = runtime_config(runtime_path, runtime_overrides)
    if runtime.label_model == "clf-v1":
        return ClassifierWorker(load_frozen_classifier(CLASSIFIER_MANIFEST), load_review_rule(REVIEW_RULE_MANIFEST), runtime)
    return _load_prompt_worker(runtime, runtime_path)


def _load_prompt_worker(runtime, runtime_path: Path) -> "GenerationWorker":
    import time
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from egy_ticket_serving.engine.constraints import CanonicalOutputTrie
    from egy_ticket_serving.server.worker import GenerationWorker

    load_started = time.perf_counter()
    torch.set_num_threads(runtime.torch_num_threads)
    root = runtime_path.parent
    pinned = get_settings().model
    prompt_config = preflight_model(
        {"model_id": pinned.model_id, "revision": pinned.revision, "dtype": pinned.dtype, "device": pinned.device,
         "do_sample": False, "eos_token_id": list(pinned.eos_token_ids)},
        root / "model-manifest.json",
    )
    verify_pinned_files(prompt_config, pinned)
    demonstrations = load_demonstrations(
        root.parent / "data/development-v1.draft.json", root,
        root.parent / "artifacts/public/development-manifest-v1.json",
    ) if runtime.prompt_candidate == "few_shot" else ()
    tokenizer = AutoTokenizer.from_pretrained(pinned.model_id, revision=pinned.revision, trust_remote_code=False, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        pinned.model_id, revision=pinned.revision, dtype=getattr(torch, pinned.dtype),
        trust_remote_code=False, local_files_only=True, attn_implementation=runtime.attn_implementation,
    ).to(pinned.device).eval()
    worker = GenerationWorker(
        model, tokenizer, runtime, demonstrations=demonstrations, trie_factory=CanonicalOutputTrie,
    )
    worker.cold_start_seconds = time.perf_counter() - load_started
    worker.model_manifest = prompt_config
    return worker


def main(argv=None):
    import argparse
    import uvicorn
    from egy_ticket_serving.config import replace_settings
    parser = argparse.ArgumentParser(description="Serve the triage API, by default to this computer only.")
    parser.add_argument("--host", default="127.0.0.1", help="address to listen on; the server itself has no HTTPS, so 0.0.0.0 is for use inside a container")
    parser.add_argument("--port", type=int, default=os.environ.get("PORT") or 8000, help="port to listen on; the default is the PORT variable, which hosts like Render set, or 8000")
    parser.add_argument("--label-model", choices=["clf-v1", "prompt-v1"], help="override label_model in configs/runtime-v2.yaml")
    parser.add_argument("--max-batch-size", type=int, help="override config.ServingSettings.max_batch_size")
    parser.add_argument("--batch-wait-ms", type=float, help="override config.ServingSettings.batch_wait_ms")
    parser.add_argument("--max-batch-tokens", type=int, help="override config.ServingSettings.max_batch_tokens")
    args = parser.parse_args(argv)
    batch = {key: value for key, value in (
        ("max_batch_size", args.max_batch_size), ("batch_wait_ms", args.batch_wait_ms), ("max_batch_tokens", args.max_batch_tokens),
    ) if value is not None}
    if batch:
        replace_settings(serving=batch)
    overrides = {"label_model": args.label_model} if args.label_model else None
    try:
        api_key = read_api_key()
        worker = load_runtime_worker(SERVER_RUNTIME, runtime_overrides=overrides)
    except (FileNotFoundError, ValueError) as error:
        raise SystemExit(f"server did not start: {error}") from error
    worker.start()
    app = create_app(worker, SERVER_RUNTIME, runtime_overrides=overrides, api_key=api_key)
    try:
        uvicorn.run(app, host=args.host, port=args.port, workers=1)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
