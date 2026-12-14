# Sample runs

These live Adzuna searches used NVIDIA Nemotron 3.5 Super. Counts describe the sampled postings and can change on subsequent runs.

| Request | Retrieved | Unique | Confirmed pay | Files |
|---|---:|---:|---:|---|
| Data Analyst, Bangalore | 77 | 62 | 4 (6.5%) | [Brief](clear_request/brief.md) · [JSON](clear_request/brief.json) · [Run notes](clear_request/run_notes.json) |
| Engineer, Texas → Software Engineer, Austin | 165 | 149 | 32 (21.5%) | [Brief](ambiguous_request/brief.md) · [JSON](ambiguous_request/brief.json) · [Run notes](ambiguous_request/run_notes.json) |

Neither sample supplied enough information to compare salaries in a common currency and pay period.

## Reproduce the searches

```bash
talent-scout --role "Data Analyst" --location "Bangalore" --country-code in --output-dir samples/clear_request
talent-scout --role "Engineer" --location "Texas" --country-code us --output-dir samples/ambiguous_request
```

The first request goes directly to search. For the second, enter **Software Engineer** and **Austin** when prompted to resume the same thread.

