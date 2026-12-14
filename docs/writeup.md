# Architecture and implementation notes

The agent is a typed LangGraph `StateGraph`. Its state keeps the normalized request, clarification questions and answers, search plan, raw normalized postings, retry count, model/tool messages, warnings, extracted skills, and final brief. Separate nodes handle intake, clarification, planning, tool-directed search, collection/deduplication, bounded broadening, and analysis so each transition is visible in a graph trace.

Ambiguity routes into an `interrupt()` node. The CLI displays the targeted questions, gathers answers, then invokes `Command(resume=...)` using the same `thread_id` and `MemorySaver` checkpointer. This demonstrates pause/resume in a single process. A persistent database checkpointer would be needed for resumes across restarts.

If the first answers are blank or do not resolve the role or country, the graph asks one follow-up. If required details are still missing, it exits before search with a plain-language message. This avoids making a country guess or returning a misleading brief.

The search tool wraps Adzuna and returns normalized postings plus source errors. The model selects search queries and calls the tool; the graph controls retry count. The tool is gated because Adzuna's published terms reserve non-personal/non-academic uses, including commercial analysis, for written agreement. No live data should be fetched until permission is confirmed.

Counts, employer frequency, salary quartiles, and skill frequencies are computed from normalized records. The model extracts skills by posting in batches of at most 200, but numerical summaries stay deterministic. Salary records without explicit comparable currency and period are excluded; no conversions or unit assumptions are made. A Pydantic `MarketBrief` is the single source for the JSON and Markdown views.

## Failure modes and limitations

- API access may be unavailable, restricted by terms, out of quota, or thin in a location. Failures are surfaced in run notes; the app may return a low-coverage directional brief.
- Job-board descriptions are often snippets, which can undercount skills.
- Search-result count is not a measure of candidate supply. The hiring outlook heuristic is only an indicator based on postings.
- Salary disclosures may be sparse or lack units. In those cases, the app reports that no comparable salary estimate is available.
- Model skill extraction and summaries can miss context. Structured schemas, posting IDs, deterministic arithmetic, and explicit evidence counts reduce—but do not eliminate—this risk.
- The current `MemorySaver` keeps state only in the running process. The CLI has no web UI or durable cross-session store.

## Next steps

1. Confirm a data provider whose license permits this analysis and replace or enable the adapter accordingly.
2. Add sanitized clear-request and clarified-request sample runs from real API responses.
3. Add a small web interface for pause/resume and a persistent checkpointer.
4. Calibrate confidence and hiring-outlook rules against reviewed examples and include better source coverage indicators.

