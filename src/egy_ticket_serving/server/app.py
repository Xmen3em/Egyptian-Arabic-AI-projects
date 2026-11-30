"""FastAPI adapter for the single-worker cached generation engine."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
import anyio
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import yaml

from egy_ticket_serving.contracts.api import AdmissionError, RuntimeConfig, TriageRequest, encode_sse
from egy_ticket_serving.server.worker import GenerationWorker
from evaluation.smoke import preflight_smoke, render_prompt


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"


def tokenize_request(tokenizer, request: TriageRequest, max_prompt_tokens: int):
    prompt = render_prompt(tokenizer, request.task, request.text)
    tensors = tokenizer(prompt, return_tensors="pt", add_special_tokens=False, truncation=False)
    if tensors["input_ids"].shape[1] > max_prompt_tokens:
        raise AdmissionError("prompt_too_long", "prompt exceeds 256 tokens")
    return tensors


def create_app(worker: GenerationWorker) -> FastAPI:
    runtime = RuntimeConfig.model_validate(
        yaml.safe_load(Path("configs/runtime-v1.yaml").read_text(encoding="utf-8"))
    ).model_dump()
    model = worker.model
    tokenizer = worker.tokenizer

    @asynccontextmanager
    async def lifespan(app):
        app.state.worker.start()
        try:
            yield
        finally:
            app.state.worker.close()

    app = FastAPI(title="Egy Ticket Serving", version="0.1.0", lifespan=lifespan)
    app.state.worker = worker
    app.state.model = model
    app.state.tokenizer = tokenizer
    app.state.runtime = runtime

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        details = [
            {"location": list(error["loc"]), "type": error["type"], "message": error["msg"]}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"error": {
            "code": "invalid_request", "message": "request validation failed",
            "details": details,
        }})

    @app.get("/healthz")
    async def health():
        return {"status": "ok"}

    @app.get("/readyz")
    async def ready():
        ready = app.state.worker.is_alive
        return JSONResponse(
            status_code=200 if ready else 503,
            content={"ready": ready, "active_slots": runtime["active_slots"]},
        )

    @app.get("/v1/versions")
    async def versions():
        return {
            "runtime_version": runtime["runtime_version"],
            "policy_version": runtime["policy_version"],
            "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
            "adapter_id": "base", "prompt_logging": False,
        }

    @app.post("/v1/requests/{request_id}:cancel")
    async def cancel(request_id: str):
        if not app.state.worker.cancel(request_id):
            raise HTTPException(status_code=404, detail="unknown or terminal request")
        return {"request_id": request_id, "cancel_requested": True}

    @app.post("/v1/triage:stream")
    async def stream(triage: TriageRequest, request: Request):
        try:
            tensors = tokenize_request(app.state.tokenizer, triage, runtime["max_prompt_tokens"])
            request_id = app.state.worker.submit(triage, tensors)
        except AdmissionError as exc:
            status = {"duplicate_request_id": 409, "queue_full": 429, "worker_stopped": 503, "prompt_too_long": 422}[exc.code]
            return JSONResponse(status_code=status, content={"error": {
                "code": exc.code, "message": str(exc),
            }})

        async def event_stream() -> AsyncIterator[str]:
            try:
                iterator = app.state.worker.events(request_id)
                while (event := await anyio.to_thread.run_sync(next, iterator, None, abandon_on_cancel=True)) is not None:
                    yield encode_sse(event)
            finally:
                app.state.worker.close_stream(request_id)

        return StreamingResponse(
            event_stream(), media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return app


def load_runtime_worker(runtime_path: Path) -> GenerationWorker:
    runtime = yaml.safe_load(runtime_path.read_text(encoding="utf-8"))
    root = runtime_path.parent
    model_config = yaml.safe_load((root / "model-candidate.yaml").read_text(encoding="utf-8"))
    model_config["revision"] = MODEL_REVISION
    preflight_smoke(model_config, root / "model-manifest.json")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False, local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, dtype=torch.float32,
        trust_remote_code=False, local_files_only=True, attn_implementation="eager",
    ).to("cpu").eval()
    return GenerationWorker(model, tokenizer, runtime["queue_capacity"])


def main():
    import uvicorn

    worker = load_runtime_worker(Path("configs/runtime-v1.yaml"))
    worker.start()
    app = create_app(worker)
    try:
        uvicorn.run(app, host="127.0.0.1", port=8000, workers=1)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
