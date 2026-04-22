"""Arize Phoenix tracing for LLM calls.

Opt-in: tracing activates only when `PHOENIX_COLLECTOR_ENDPOINT` is set
(shell env or `.env`). Otherwise `setup_tracing()` is a no-op — the app
runs with no OTel overhead and no retry noise.

When enabled, registers an OTel tracer provider and auto-instruments the
OpenAI SDK (which covers our OpenRouter traffic). Callers use `get_tracer()`
to wrap orchestration logic in named parent spans so Phoenix shows a
readable tree (analyze_request → extract.jd / extract.cv / analyze → LLM).

Local dev: run `pip install arize-phoenix && phoenix serve` in a separate
shell (UI at http://localhost:6006), then add
`PHOENIX_COLLECTOR_ENDPOINT=http://localhost:6006/v1/traces` to `.env`.
"""

from __future__ import annotations

from functools import lru_cache

from opentelemetry import trace

from src.config import get_settings


@lru_cache(maxsize=1)
def setup_tracing() -> None:
    # Streamlit re-executes the module on every rerun; lru_cache keeps this a
    # no-op after the first call so we don't re-register the tracer provider.
    settings = get_settings()
    if not settings.PHOENIX_COLLECTOR_ENDPOINT:
        return

    from phoenix.otel import register

    register(
        project_name=settings.PHOENIX_PROJECT_NAME,
        endpoint=settings.PHOENIX_COLLECTOR_ENDPOINT,
        auto_instrument=True,
    )


def get_tracer() -> trace.Tracer:
    # OpenTelemetry returns a NoOp tracer when no provider is registered, so
    # this is safe to call whether tracing is enabled or not.
    return trace.get_tracer("brightsource")
