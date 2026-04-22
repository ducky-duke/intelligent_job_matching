# App

Streamlit app that matches a job description against a candidate CV using a
single OpenRouter LLM call. Upload both documents, click Analyze, get back
a match score, skill gap analysis, fit / attrition predictions, and a
screening recommendation.

Stateless. No accounts, no database, no HTTP API — one Python process.

## Screenshots

### Analyze a JD against a CV

Overall match, rationale, recommendation badge, and the three score cards
(match / fit / attrition):

![Analyze view — score + recommendation](resources/Screenshot%20from%202026-04-23%2001-03-38.png)

Per-document summaries, required vs candidate skills, matched / missing
skills (green / red), plus strengths and concerns:

![Analyze view — skills and reasoning](resources/Screenshot%20from%202026-04-23%2001-03-49.png)

### Phoenix tracing

Every Analyze click produces one nested trace: `analyze_request` →
parallel `extract.jd` / `extract.cv` → `analyze`, each with an
auto-instrumented `ChatCompletion` child. Tags and `metadata.step` make
the three LLM calls distinguishable in the UI.

![Phoenix trace tree](resources/Screenshot%20from%202026-04-23%2001-05-04.png)

## Stack

- Python 3.12 + Streamlit 1.40+
- OpenAI SDK → OpenRouter (model configurable via `LLM_MODEL`)
- PDFs and images are read by the LLM directly — no local OCR
- Arize Phoenix + OpenInference for LLM tracing (opt-in)

## Running

Needs `OPENROUTER_API_KEY` in `.env`.

```bash
./up.sh
```

Wrapper around `docker compose up --build` — brings up the Streamlit app
and a dedicated Phoenix container.

- http://localhost:8501 — Streamlit app
- http://localhost:6006 — Phoenix tracing UI

## Tracing

Compose wires the app to the Phoenix container automatically
(`PHOENIX_COLLECTOR_ENDPOINT=http://phoenix:6006/v1/traces`), so tracing
is on out of the box. To disable it, set `PHOENIX_COLLECTOR_ENDPOINT=""`
— the OpenTelemetry SDK then skips registration and there is no retry /
export overhead.

## See also

- [PRD.md](PRD.md) — original product brief
