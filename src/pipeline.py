"""Analyze-request orchestrator: 2 parallel extracts + 1 sequential analyze.

Wraps the three LLM calls that fire on each "Analyze" click into one Phoenix
trace tree. Layout:

    analyze_request   (CHAIN)
    ├── extract.jd    (CHAIN, parallel)
    │   └── ChatCompletion  (LLM, OpenInference auto-instrumentation)
    ├── extract.cv    (CHAIN, parallel)
    │   └── ChatCompletion
    └── analyze       (CHAIN, sequential after both extracts)
        └── ChatCompletion

Each step carries `tag.tags` + `metadata.step` via `using_attributes` so the
underlying LLM span is distinguishable in Phoenix UI (filter by tag, group
by metadata.step) on top of being nested under a differently-named parent.

Cache keys = (file_hash, prompt_hash) for extract and
(jd_hash, cv_hash, analyze_prompt_hash) for analyze — editing a prompt
invalidates stale cached outputs automatically.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor

import streamlit as st
from openinference.instrumentation import using_attributes
from openinference.semconv.trace import OpenInferenceSpanKindValues, SpanAttributes
from opentelemetry import context as otel_context
from opentelemetry import trace
from streamlit.runtime.scriptrunner import add_script_run_ctx, get_script_run_ctx

from src.extract import EXTRACT_PROMPT_HASH, extract_text
from src.service import ANALYZE_PROMPT_HASH, analyze
from src.tracing import get_tracer

_CHAIN = OpenInferenceSpanKindValues.CHAIN.value
_PREVIEW_CHARS = 2000
MIN_DOC_CHARS = 50


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_extract(_data: bytes, _name: str, file_hash: str, prompt_hash: str) -> str:
    del file_hash, prompt_hash  # key-only; real inputs are the underscored args
    return extract_text(_data, _name)


@st.cache_data(show_spinner=False, max_entries=64)
def _cached_analyze(
    _jd_text: str, _cv_text: str, jd_hash: str, cv_hash: str, prompt_hash: str
) -> dict:
    del jd_hash, cv_hash, prompt_hash
    return analyze(_jd_text, _cv_text)


def run_pipeline(
    jd_bytes: bytes,
    jd_name: str,
    jd_hash: str,
    cv_bytes: bytes,
    cv_name: str,
    cv_hash: str,
) -> dict:
    tracer = get_tracer()

    with tracer.start_as_current_span("analyze_request") as root:
        _mark_chain(root)
        root.set_attribute(
            SpanAttributes.INPUT_VALUE,
            f"jd={jd_name} ({len(jd_bytes)}B)  cv={cv_name} ({len(cv_bytes)}B)",
        )
        root.set_attribute("brightsource.jd_hash", jd_hash)
        root.set_attribute("brightsource.cv_hash", cv_hash)

        jd_text, cv_text = _parallel_extract(
            jd_bytes, jd_name, jd_hash, cv_bytes, cv_name, cv_hash
        )

        with tracer.start_as_current_span("analyze") as span:
            _mark_chain(span)
            span.set_attribute(
                SpanAttributes.INPUT_VALUE,
                f"jd_chars={len(jd_text)} cv_chars={len(cv_text)}",
            )
            with using_attributes(
                tags=["analyze"],
                metadata={
                    "step": "analyze",
                    "jd_hash": jd_hash,
                    "cv_hash": cv_hash,
                    "prompt_hash": ANALYZE_PROMPT_HASH,
                },
            ):
                result = _cached_analyze(
                    jd_text, cv_text, jd_hash, cv_hash, ANALYZE_PROMPT_HASH
                )
            span.set_attribute(
                SpanAttributes.OUTPUT_VALUE,
                f"match={result['match_score']} rec={result['recommendation']}",
            )

        root.set_attribute(
            SpanAttributes.OUTPUT_VALUE,
            f"match={result['match_score']} rec={result['recommendation']}",
        )
        return result


def _parallel_extract(
    jd_bytes: bytes,
    jd_name: str,
    jd_hash: str,
    cv_bytes: bytes,
    cv_name: str,
    cv_hash: str,
) -> tuple[str, str]:
    # Capture the active OTel context + Streamlit script context so worker
    # threads can attach them — otherwise the extract spans would start new
    # root traces and `@st.cache_data` would warn about a missing ScriptRunContext.
    otel_ctx = otel_context.get_current()
    script_ctx = get_script_run_ctx()

    with ThreadPoolExecutor(max_workers=2) as pool:
        jd_future = pool.submit(
            _extract_step, "jd", jd_bytes, jd_name, jd_hash, otel_ctx, script_ctx
        )
        cv_future = pool.submit(
            _extract_step, "cv", cv_bytes, cv_name, cv_hash, otel_ctx, script_ctx
        )
        return jd_future.result(), cv_future.result()


def _extract_step(
    side: str,
    data: bytes,
    filename: str,
    file_hash: str,
    otel_ctx: otel_context.Context,
    script_ctx,
) -> str:
    if script_ctx is not None:
        add_script_run_ctx(threading.current_thread(), script_ctx)

    token = otel_context.attach(otel_ctx)
    try:
        tracer = get_tracer()
        with tracer.start_as_current_span(f"extract.{side}") as span:
            _mark_chain(span)
            span.set_attribute(
                SpanAttributes.INPUT_VALUE, f"{filename} ({len(data)} bytes)"
            )
            span.set_attribute("brightsource.file_hash", file_hash)

            with using_attributes(
                tags=["extract", side],
                metadata={
                    "step": f"extract.{side}",
                    "filename": filename,
                    "file_hash": file_hash,
                    "prompt_hash": EXTRACT_PROMPT_HASH,
                },
            ):
                text = _cached_extract(data, filename, file_hash, EXTRACT_PROMPT_HASH)

            if len(text.strip()) < MIN_DOC_CHARS:
                raise ValueError(
                    f"Could not read enough text from the {side.upper()}. "
                    "If it's a scanned image, make sure the text is legible."
                )

            span.set_attribute(SpanAttributes.OUTPUT_VALUE, text[:_PREVIEW_CHARS])
            return text
    finally:
        otel_context.detach(token)


def _mark_chain(span: trace.Span) -> None:
    span.set_attribute(SpanAttributes.OPENINFERENCE_SPAN_KIND, _CHAIN)
