"""Brightsource — Streamlit entrypoint.

One page. Two uploads. Grok reads both and returns a structured match/screening report.
"""

from __future__ import annotations

import hashlib

import streamlit as st

from src.pipeline import run_pipeline
from src.tracing import setup_tracing

setup_tracing()

ACCEPTED = ["pdf", "png", "jpg", "jpeg", "webp"]


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    st.set_page_config(
        page_title="Brightsource — JD vs CV",
        page_icon="🎯",
        layout="wide",
    )
    st.title("Brightsource")
    st.caption(
        "Upload a job description and a candidate CV. "
        "Grok reads both and returns a match score, skill gaps, and a screening recommendation."
    )

    col1, col2 = st.columns(2)
    with col1:
        jd_file = st.file_uploader("Job description", type=ACCEPTED, key="jd")
    with col2:
        cv_file = st.file_uploader("Candidate CV", type=ACCEPTED, key="cv")

    run = st.button(
        "Analyze",
        type="primary",
        disabled=not (jd_file and cv_file),
        use_container_width=False,
    )
    if not run or jd_file is None or cv_file is None:
        return

    with st.spinner("Reading documents…"):
        jd_bytes = jd_file.getvalue()
        cv_bytes = cv_file.getvalue()
        jd_hash = _sha256(jd_bytes)
        cv_hash = _sha256(cv_bytes)

        try:
            result = run_pipeline(
                jd_bytes, jd_file.name, jd_hash,
                cv_bytes, cv_file.name, cv_hash,
            )
        except ValueError as exc:
            st.error(str(exc))
            return
        except Exception as exc:  # noqa: BLE001
            st.error(f"Analysis failed: {exc}")
            return

    render_result(result)


def render_result(result: dict) -> None:
    st.divider()

    head_l, head_r = st.columns([3, 1])
    with head_l:
        st.metric(
            "Overall match",
            f"{round(result['match_score'] * 100)}%",
        )
        st.write(result["rationale"] or "_No rationale provided._")
    with head_r:
        reco = result["recommendation"]
        st.markdown(
            f"<div style='padding:8px 14px;border-radius:6px;"
            f"background:{_reco_bg(reco)};color:{_reco_fg(reco)};"
            f"text-align:center;font-weight:600;letter-spacing:0.05em;'>"
            f"{reco.upper()}</div>",
            unsafe_allow_html=True,
        )

    m1, m2, m3 = st.columns(3)
    m1.metric("Match score", _pct(result["match_score"]))
    m2.metric("Fit prediction", _pct(result["fit_prediction"]))
    m3.metric("Attrition risk", _pct(result["attrition_risk"]))

    st.divider()

    sum_l, sum_r = st.columns(2)
    with sum_l:
        st.subheader("Job description")
        st.write(result["jd_summary"] or "—")
        _chips("Required skills", result["jd_skills"], "#374151", "#e5e7eb")
    with sum_r:
        st.subheader("Candidate")
        st.write(result["cv_summary"] or "—")
        _chips("Candidate skills", result["cv_skills"], "#374151", "#e5e7eb")

    skill_l, skill_r = st.columns(2)
    with skill_l:
        st.subheader(f"Skills matched ({len(result['skill_overlap'])})")
        _chips(None, result["skill_overlap"], "#065f46", "#a7f3d0")
    with skill_r:
        st.subheader(f"Skills missing ({len(result['skill_gaps'])})")
        _chips(None, result["skill_gaps"], "#7f1d1d", "#fecaca")

    st.divider()

    reason_l, reason_r = st.columns(2)
    with reason_l:
        st.subheader("Strengths")
        _bullets(result["strengths"])
    with reason_r:
        st.subheader("Concerns")
        _bullets(result["concerns"])

    if result.get("reasoning"):
        with st.expander("Model reasoning"):
            st.markdown(result["reasoning"])


def _pct(n: float | None) -> str:
    if n is None:
        return "—"
    return f"{round(n * 100)}%"


def _chips(label: str | None, items: list[str], bg: str, fg: str) -> None:
    if label:
        st.caption(label)
    if not items:
        st.write("—")
        return
    html = " ".join(
        f"<span style='display:inline-block;padding:2px 8px;margin:2px 4px 2px 0;"
        f"border-radius:6px;font-size:0.8rem;background:{bg};color:{fg};'>{s}</span>"
        for s in items
    )
    st.markdown(html, unsafe_allow_html=True)


def _bullets(items: list[str]) -> None:
    if not items:
        st.write("_None_")
        return
    for s in items:
        st.markdown(f"- {s}")


def _reco_bg(reco: str) -> str:
    return {"advance": "#065f46", "reject": "#7f1d1d"}.get(reco, "#78350f")


def _reco_fg(reco: str) -> str:
    return {"advance": "#a7f3d0", "reject": "#fecaca"}.get(reco, "#fde68a")


if __name__ == "__main__":
    main()
