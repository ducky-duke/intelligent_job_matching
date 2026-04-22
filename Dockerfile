# App image. Runs both Streamlit and a local Phoenix server by default
# (single-container `docker run` usage). When used under `compose.yaml`, the
# Phoenix server is a separate service and this image skips the embedded
# copy via `--build-arg INSTALL_PHOENIX_SERVER=false` + `EMBEDDED_PHOENIX=false`.

FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

WORKDIR /app

COPY pyproject.toml ./
COPY src/ ./src/
COPY streamlit_app.py ./

# `arize-phoenix` (the full server) adds ~500 MB. Compose passes `false` so
# the app image stays slim when Phoenix runs as its own service.
ARG INSTALL_PHOENIX_SERVER=true
RUN uv pip install --system -e . \
    && if [ "$INSTALL_PHOENIX_SERVER" = "true" ]; then uv pip install --system arize-phoenix; fi

# Default for `docker run`: point the in-container app at the in-container
# Phoenix. Compose overrides this to `http://phoenix:6006/v1/traces`.
ENV PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces

EXPOSE 8501 6006

COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

CMD ["docker-entrypoint.sh"]
