# Talent Market Scout

A Python talent-market research agent built with LangGraph and LangChain. Give it a hiring role and location; it asks for important missing context, searches real job postings, deduplicates them, analyzes skills and comparable disclosed pay, and renders the validated brief as JSON and Markdown.

## Current implementation

- Explicit `StateGraph` with typed state and conditional routes for clarification and search broadening.
- `interrupt()` pauses unclear requests. The CLI resumes the same in-memory checkpoint using `Command(resume=...)` and a stable `thread_id`.
- A LangChain `@tool` calls the Adzuna job-search API. The model chooses the queries and tool calls.
- Search retries broaden the query no more than twice after low result counts.
- Skills are extracted in batches of at most 200 postings, normalized, and counted once per posting.
- Salary statistics use only non-predicted observations with explicit currency and pay period. No exchange-rate or pay-period guesses are made.
- Pydantic models validate the final brief; JSON and Markdown render from the same model.

## Data-source terms

The assessment suggests Adzuna, but its [API terms](https://developer.adzuna.com/docs/terms_of_service) say uses beyond personal job search, publishing listings, Jobsworth estimates, and personal or academic research—including commercial analysis—require written agreement. The assessment describes a client-facing commercial use case, so confirm that your use is permitted before enabling live calls. This app blocks Adzuna requests unless `ADZUNA_USE_APPROVED=true`; set that only after you have confirmed authorization. The app does not scrape job sites.

The Adzuna search endpoint expects an app ID and app key and returns a `results` list; see the [official API overview](https://developer.adzuna.com/overview) and [search endpoint documentation](https://developer.adzuna.com/docs/search). The basic response may not state salary period. In that case, the app reports disclosed salary coverage but omits salary aggregates that cannot be compared safely.

## Setup

Requires Python 3.11 or newer.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -e .
```

Copy `.env.example` to `.env` and set:

- Choose one tool-calling model with `LLM_PROVIDER`. The example selects `nvidia` with `NVIDIA_API_KEY` and `NVIDIA_MODEL` from NVIDIA Build. Use the full model ID including the vendor prefix.
- For `anthropic`, set `ANTHROPIC_API_KEY` and `ANTHROPIC_MODEL` to a direct API key and accessible model ID.
- For `openai`, set `OPENAI_API_KEY`. Existing configurations without `LLM_PROVIDER` default to OpenAI.
- `OPENAI_MODEL` if you want to use another OpenAI model that supports the Responses API and tool calling (default: `gpt-6.2-sol`).
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` after registering for the API.
- `ADZUNA_USE_APPROVED=true` only after confirming that your intended use is authorized.

`.env` is ignored by Git. Never commit keys or paste them into the README or sample files.

## Run

Interactive:

```bash
talent-scout
```

Or provide request fields directly:

```bash
talent-scout --role "Data Analyst" --location "Bangalore" --country-code in --currency INR --output-dir outputs/bangalore-data-analyst
```

If the role or geography is too broad, the CLI prints up to three questions. If an answer is blank or still unclear, it asks one follow-up; if required details remain missing, it stops with a clear message instead of searching an unknown country. The graph resumes on the same thread. The in-memory checkpointer lasts only for the process lifetime, so an interrupted CLI process cannot be resumed after the process exits.

The output directory receives `brief.json`, `brief.md`, and `run_notes.json`. The default `outputs/` path is ignored by Git; add sample runs only after a real run and sanitize them.

## What the numbers mean

- Postings are deduplicated by source ID, with a normalized employer/title/location/link fallback.
- “Recent” means a parseable posting date within 30 days; the search window is recorded in the brief.
- Each skill is counted once per posting. Common spelling aliases such as Postgres/PostgreSQL are merged.
- Salary median and middle 50% use posting-level range midpoints, and only comparable non-predicted ranges with an explicit unit are included. A requested display currency is not converted; the source currency is reported.
- Confidence thresholds are Low below 10 postings, Medium from 10–29, and High at 30 or more. For pay, the denominator is comparable salary postings; for demand and skills, it is the evidence set behind that finding.
- Hiring outlook is a directional label based on observed posting volume. Job ads do not measure available candidate supply, so the reason states that limitation.

## Known limitations

- Adzuna needs an account key and is disabled until its terms are confirmed for the intended use.
- Geographic coverage and result relevance depend on the selected API country and query.
- Adzuna search descriptions are snippets. Skill extraction can miss skills that appear only in the full posting.
- Currency conversion and inference of missing salary periods are deliberately not performed.
- Confidence thresholds and the hiring-outlook heuristic are transparent project rules, not calibrated labor-market benchmarks.
- The CLI is the human-in-the-loop interface; there is no deployed web UI or long-term checkpoint store yet.

## Project notes

See [`docs/writeup.md`](docs/writeup.md) for architecture choices and limitations. The confidential assessment PDF is not part of this repository.

