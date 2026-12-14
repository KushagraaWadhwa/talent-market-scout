from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx
from langchain.tools import tool
from pydantic import BaseModel, Field

from talent_scout.schemas import JobPosting


COUNTRY_CURRENCY = {
    "au": "AUD", "at": "EUR", "be": "EUR", "br": "BRL", "ca": "CAD",
    "ch": "CHF", "de": "EUR", "es": "EUR", "fr": "EUR", "gb": "GBP",
    "in": "INR", "it": "EUR", "mx": "MXN", "nl": "EUR", "nz": "NZD",
    "pl": "PLN", "sg": "SGD", "us": "USD", "za": "ZAR",
}


class SearchJobsInput(BaseModel):
    role_query: str = Field(description="A concise job title or skill query")
    location: str = Field(description="City, region, or country for the search")
    country_code: str = Field(description="Two-letter Adzuna country code")
    page: int = Field(default=1, ge=1, le=5)
    results_per_page: int = Field(default=50, ge=1, le=50)
    days_back: int = Field(default=30, ge=1, le=90)


def _as_bool(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    flag = str(value).strip().lower()
    if flag in {"0", "false", "no"}:
        return False
    return True if flag in {"1", "true", "yes"} else None


def _normalize_ad(raw: dict[str, Any], country_code: str) -> JobPosting:
    location = raw.get("location") or {}
    company = raw.get("company") or {}
    salary_period = raw.get("salary_period") or raw.get("salary_type")
    salary_currency = raw.get("salary_currency") or COUNTRY_CURRENCY.get(country_code.lower())
    return JobPosting(
        id=str(raw.get("id") or raw.get("adref") or raw.get("redirect_url") or ""),
        title=str(raw.get("title") or "Untitled role"),
        employer=company.get("display_name") if isinstance(company, dict) else str(company or "") or None,
        location=location.get("display_name") if isinstance(location, dict) else str(location or "") or None,
        posted_at=str(raw.get("created") or "") or None,
        url=str(raw.get("redirect_url") or raw.get("url") or "") or None,
        description=str(raw.get("description") or "")[:4000],
        salary_min=_number(raw.get("salary_min")),
        salary_max=_number(raw.get("salary_max")),
        salary_currency=salary_currency,
        salary_period=str(salary_period).lower() if salary_period else None,
        salary_is_predicted=_as_bool(raw.get("salary_is_predicted")),
    )


def _number(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def search_adzuna(
    role_query: str,
    location: str,
    country_code: str,
    page: int = 1,
    results_per_page: int = 50,
    days_back: int = 30,
) -> dict[str, Any]:
    """Fetch one page of current ads. Terms and credentials are checked at call time."""
    app_id = os.getenv("ADZUNA_APP_ID", "").strip()
    app_key = os.getenv("ADZUNA_APP_KEY", "").strip()
    approved = os.getenv("ADZUNA_USE_APPROVED", "false").strip().lower() == "true"
    if not approved:
        return {
            "jobs": [],
            "total_results": 0,
            "error": "Adzuna use is disabled until its terms are reviewed and permission is confirmed.",
        }
    if not app_id or not app_key:
        return {"jobs": [], "total_results": 0, "error": "Set ADZUNA_APP_ID and ADZUNA_APP_KEY."}

    country = country_code.strip().lower()
    endpoint = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": role_query[:120],
        "where": location[:120],
        "results_per_page": min(max(results_per_page, 1), 50),
        "max_days_old": min(max(days_back, 1), 90),
        "content-type": "application/json",
    }
    last_error = "Jobs API request failed."
    for attempt in range(3):
        try:
            response = httpx.get(endpoint, params=params, timeout=15.0)
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"Jobs API temporarily returned HTTP {response.status_code}."
                if attempt < 2:
                    time.sleep(0.5 * (2**attempt))
                    continue
            response.raise_for_status()
            payload = response.json()
            jobs = [_normalize_ad(item, country) for item in payload.get("results", [])]
            return {
                "jobs": [job.model_dump(mode="json") for job in jobs],
                "total_results": int(payload.get("count") or len(jobs)),
                "page": page,
                "query": role_query,
                "location": location,
                "source": "Adzuna",
                "error": None,
            }
        except httpx.HTTPStatusError as exc:
            return {
                "jobs": [],
                "total_results": 0,
                "error": f"Jobs API rejected the request (HTTP {exc.response.status_code}). Check credentials, country code, and quota.",
            }
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            last_error = f"Jobs API network error: {type(exc).__name__}."
            if attempt < 2:
                time.sleep(0.5 * (2**attempt))
        except (ValueError, json.JSONDecodeError):
            return {"jobs": [], "total_results": 0, "error": "Jobs API returned invalid JSON."}
    return {"jobs": [], "total_results": 0, "error": last_error}


@tool("search_jobs", args_schema=SearchJobsInput)
def search_jobs(
    role_query: str,
    location: str,
    country_code: str,
    page: int = 1,
    results_per_page: int = 50,
    days_back: int = 30,
) -> str:
    """Search real job postings by role and location through the configured jobs API."""
    return json.dumps(
        search_adzuna(role_query, location, country_code, page, results_per_page, days_back),
        ensure_ascii=False,
    )

