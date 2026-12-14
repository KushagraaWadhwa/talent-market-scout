# Sample runs

Generate real, sanitized sample briefs after configuring an authorized jobs API and model key. Synthetic postings are not presented as observed market evidence.

```bash
talent-scout --role "Data Analyst" --location "Bangalore" --country-code in --output-dir samples/clear_request
talent-scout --role "Engineer" --location "Texas" --country-code us --output-dir samples/ambiguous_request
```

The second run should pause for role specificity and a city/metro focus. Answer in the terminal to resume on the same thread. Review and sanitize the generated JSON, Markdown, and run notes before committing them. Do not include API keys, private data, or the assessment PDF.

