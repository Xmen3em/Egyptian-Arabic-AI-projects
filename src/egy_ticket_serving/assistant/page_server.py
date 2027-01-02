"""The support agent's page, for this computer only.

It is separate from the triage server, so that server keeps its API key and its endpoints. This one
needs no key because it listens only here and refuses requests made through any other host name.
"""

import argparse
from collections.abc import Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from pydantic import AfterValidator
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from egy_ticket_serving.assistant.arabic import without_invisible
from egy_ticket_serving.assistant.assist import Assistance, Corrections, PolicyNotPossible, load_store_assistant
from egy_ticket_serving.assistant.store import InventedOrder, load_invented_orders
from egy_ticket_serving.assistant.writer import Writer
from egy_ticket_serving.config import get_settings
from egy_ticket_serving.contracts.api import TriageRequest


THIS_COMPUTER = "127.0.0.1"
PAGE = Path(__file__).parent / "page"
# The page runs only its own files and talks only to this server, whatever text a ticket holds.
PAGE_HEADERS = {
    "Content-Security-Policy": (
        "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; "
        "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"),
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def _within_limit(text: str) -> str:
    limit = get_settings().serving.max_input_characters
    if len(text) > limit:
        raise ValueError(f"text exceeds {limit} characters")
    return text


def _with_visible_text(text: str) -> str:
    TriageRequest.validate_ticket_text(without_invisible(text))
    return text


class AssistRequest(Corrections):
    """One ticket, its order, and what the support agent corrected for it."""

    text: Annotated[str, AfterValidator(_within_limit), AfterValidator(_with_visible_text)]
    order_number: str | None = None  # left out when the support agent has no order


def _refusal(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(status_code=status, content={"error": {"code": code, "message": message}})


def create_page_app(
    orders: Sequence[InventedOrder], *, today: Callable[[], date] = date.today, writer: Writer | None = None,
) -> FastAPI:
    """The page and its two endpoints. Without a model writer, only the templates write."""
    assistant = load_store_assistant()
    by_number = {order.number: order for order in orders}
    app = FastAPI(title="Store assistant", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[THIS_COMPUTER, "localhost"])

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request, exc):
        return _refusal(422, "invalid_request", "; ".join(error["msg"] for error in exc.errors()))

    @app.exception_handler(PolicyNotPossible)
    async def policy_not_possible(request, exc):
        return _refusal(422, "policy_not_possible", str(exc))

    @app.get("/api/store")
    def store() -> dict:
        return {
            "max_ticket_characters": get_settings().serving.max_input_characters,
            "orders": [order.on(today()) for order in orders],
        }

    # What nobody corrected is left out of the answer.
    @app.post("/api/assist", response_model=Assistance, response_model_exclude_none=True)
    def assist(request: AssistRequest):
        day = today()
        if request.order_number is None:
            return assistant.assist(request.text, None, day, request, writer)
        order = by_number.get(request.order_number)
        if order is None:
            return _refusal(404, "unknown_order", f"there is no order {request.order_number}")
        return assistant.assist(request.text, order.on(day), day, request, writer)

    def serve(path: str, name: str) -> None:
        @app.get(path)
        def page_file() -> FileResponse:
            return FileResponse(PAGE / name, headers=PAGE_HEADERS)

    serve("/", "index.html")
    serve("/page.css", "page.css")
    serve("/page.js", "page.js")
    return app


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Open the support agent's page on this computer.")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args(argv)
    uvicorn.run(create_page_app(load_invented_orders()), host=THIS_COMPUTER, port=args.port)


if __name__ == "__main__":
    main()
