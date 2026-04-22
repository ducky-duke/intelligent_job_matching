"""Match + screen a JD against a CV using one LLM call.

Stateless. Grok reads both documents end-to-end and returns the full analysis:
match score, skill overlap/gaps, fit/attrition predictions, strengths,
red flags, recommendation, rationale.
"""
from __future__ import annotations

import hashlib
import logging

from src.llm import chat_json

logger = logging.getLogger(__name__)

MAX_DOC_CHARS = 12000  # ~3k tokens per doc; plenty for JDs and CVs

SYSTEM_PROMPT = (
    "You are an expert technical recruiter evaluating a candidate against a job. "
    "Score objectively using only the evidence in the two documents. "
    "Do not invent skills or experience not present in the CV. "
    "Output ONLY valid JSON — no markdown, no commentary."
)

RESPONSE_SCHEMA = """{
  "match_score": 0.0-1.0 overall fit combining semantic relevance and skill coverage (float),
  "jd_summary": "one-sentence gist of the job",
  "cv_summary": "one-sentence gist of the candidate",
  "jd_skills": ["skills required or preferred by the JD, lowercase, de-duplicated"],
  "cv_skills": ["skills the candidate demonstrably has, lowercase, de-duplicated"],
  "skill_overlap": ["JD skills the candidate has (lowercase)"],
  "skill_gaps": ["JD skills the candidate is missing (lowercase)"],
  "fit_prediction": 0.0-1.0 predicted on-the-job performance (float),
  "attrition_risk": 0.0-1.0 predicted flight risk; higher = more likely to leave (float),
  "strengths": ["3-5 specific strengths (array of strings)"],
  "concerns": ["0-3 concerns: gaps, inconsistencies, unmet requirements (array)"],
  "recommendation": "one of: advance | hold | reject",
  "rationale": "2-3 sentence summary for the hiring manager"
}"""

# Cache invalidation key: any edit to the prompt or schema changes this hash
# → callers re-run the analysis instead of serving stale cached results.
ANALYZE_PROMPT_HASH = hashlib.sha256(
    (SYSTEM_PROMPT + RESPONSE_SCHEMA).encode()
).hexdigest()[:12]


def analyze(jd_text: str, cv_text: str) -> dict:
    user = (
        "Evaluate this candidate against this job.\n\n"
        "=== JOB DESCRIPTION ===\n"
        f"{jd_text[:MAX_DOC_CHARS]}\n\n"
        "=== CANDIDATE CV ===\n"
        f"{cv_text[:MAX_DOC_CHARS]}\n\n"
        f"Return JSON matching:\n{RESPONSE_SCHEMA}"
    )

    result = chat_json(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
        max_tokens=1500,
    )
    normalized = _normalize(result.data)
    normalized["reasoning"] = result.reasoning
    return normalized


def _normalize(raw: dict) -> dict:
    return {
        "match_score": _clamp(raw.get("match_score")) or 0.0,
        "fit_prediction": _clamp(raw.get("fit_prediction")),
        "attrition_risk": _clamp(raw.get("attrition_risk")),
        "jd_summary": raw.get("jd_summary") or "",
        "cv_summary": raw.get("cv_summary") or "",
        "jd_skills": _str_list(raw.get("jd_skills")),
        "cv_skills": _str_list(raw.get("cv_skills")),
        "skill_overlap": _str_list(raw.get("skill_overlap")),
        "skill_gaps": _str_list(raw.get("skill_gaps")),
        "strengths": _str_list(raw.get("strengths")),
        "concerns": _str_list(raw.get("concerns")),
        "recommendation": (raw.get("recommendation") or "hold").lower(),
        "rationale": raw.get("rationale") or "",
    }


def _clamp(value) -> float | None:
    if value is None:
        return None
    try:
        return round(max(0.0, min(1.0, float(value))), 4)
    except (TypeError, ValueError):
        return None


def _str_list(value) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(x).strip().lower() for x in value if str(x).strip()]
