"""The API key that every endpoint except the health checks asks for."""

from hmac import compare_digest
import os
import re

from fastapi.responses import JSONResponse

from egy_ticket_serving.config import get_settings


API_KEY_VARIABLE = "EGY_TICKET_API_KEY"
API_KEY_HEADER = "X-API-Key"
OPEN_PATHS = frozenset({"/healthz", "/readyz"})


def read_api_key() -> str:
    """The key from the environment. A missing or weak one is an error, never a server without a check."""
    shortest = get_settings().serving.api_key_min_characters
    key = os.environ.get(API_KEY_VARIABLE, "")
    if not re.fullmatch(rf"[!-~]{{{shortest},}}", key):
        raise ValueError(f"set {API_KEY_VARIABLE} to a random key of at least {shortest} letters and digits, without spaces")
    return key


class RequireApiKey:
    """Outermost middleware, so a caller without the key is refused before anything reads the request body."""

    def __init__(self, app, key: str):
        self.app = app
        self.key = key.encode("ascii")

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] in OPEN_PATHS or self._has_key(scope):
            await self.app(scope, receive, send)
            return
        refusal = JSONResponse(
            status_code=401, headers={"WWW-Authenticate": f'ApiKey header="{API_KEY_HEADER}"'},
            content={"error": {"code": "invalid_api_key", "message": f"send a valid API key in the {API_KEY_HEADER} header"}},
        )
        await refusal(scope, receive, send)

    def _has_key(self, scope) -> bool:
        sent = dict(scope["headers"]).get(API_KEY_HEADER.lower().encode("ascii"), b"")
        return compare_digest(sent, self.key)
