# syntax=docker/dockerfile:1
# The clf-v1 server, for Intel (linux/amd64) and Arm (linux/arm64). It builds for the machine it runs on
# unless --platform says otherwise. It holds no language model, so --label-model prompt-v1 cannot run in it.
# Render passes every setting to the build, the API key included, so never name the key in this file.

# The digest covers every processor type of this tag. Update the tag and the digest together.
FROM python:3.12.16-slim-trixie@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76 AS base
WORKDIR /app

FROM base AS build
RUN python -m venv --without-pip /venv
RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=requirements-server.lock,target=requirements-server.lock \
    pip --python /venv/bin/python install --require-hashes --only-binary :all: -r requirements-server.lock
COPY src src
RUN python -m compileall -q src

FROM base AS runtime
LABEL org.opencontainers.image.source="https://github.com/Xmen3em/Egyptian-Arabic-AI-projects"
COPY --link --from=build /venv /venv
# The server finds configs/ and artifacts/ next to src/, so it runs from the source folder.
COPY --link configs configs
COPY --link artifacts artifacts
COPY --link --from=build /app/src src
ENV PATH=/venv/bin:$PATH PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER 10001:10001
# The server listens on PORT when the host sets it, as Render does, and otherwise on 8000.
EXPOSE 8000
# /readyz answers 503 when the classifier is not running, and the check fails on anything but 200.
# It uses a bare socket because Python's HTTP client took 6 seconds to load on an emulated Arm chip.
HEALTHCHECK --interval=30s --timeout=5s --retries=3 --start-period=60s --start-interval=1s \
    CMD ["python", "-c", "import os, socket; s = socket.create_connection(('127.0.0.1', int(os.environ.get('PORT') or 8000)), 4); s.sendall(b'GET /readyz HTTP/1.0\\r\\n\\r\\n'); raise SystemExit(b' 200 ' not in s.recv(64))"]
ENTRYPOINT ["python", "-m", "egy_ticket_serving.server.app", "--host", "0.0.0.0"]
