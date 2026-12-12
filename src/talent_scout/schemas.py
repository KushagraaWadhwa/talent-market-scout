from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class Confidence(StrEnum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class HiringOutlook(StrEnum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class HiringRequest(BaseModel):
    role: str = Field(min_length=2, max_length=120)
    location: str = Field(min_length=2, max_length=120)
    country_code: str | None = Field(default=None, min_length=2, max_length=2)
    seniority: str | None = None
    work_mode: Literal["remote", "hybrid", "onsite"] | None = None
    currency: str | None = Field(default=None, min_length=3, max_length=3)

    @field_validator("role", "location")
    @classmethod
    def strip_required_text(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("This value cannot be blank")
        return value


class JobPosting(BaseModel):
    id: str
    title: str
    employer: str | None = None
    location: str | None = None
    posted_at: str | None = None
    url: str | None = None
    description: str = ""
    salary_min: float | None = None
    salary_max: float | None = None
    salary_currency: str | None = None
    salary_period: str | None = None
    salary_is_predicted: bool | None = None
    source: str = "Adzuna"


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=4)
    location_query: str
    country_code: str = Field(min_length=2, max_length=2)
    days_back: int = Field(default=30, ge=1, le=90)
    target_postings: int = Field(default=40, ge=10, le=100)
    rationale: str


class SkillMention(BaseModel):
    posting_id: str
    skills: list[str]


class BatchSkills(BaseModel):
    annotations: list[SkillMention]


class SalaryBand(BaseModel):
    minimum: float
    maximum: float
    median: float
    currency: str
    period: str
    sample_size: int = Field(ge=1)


class MarketInsight(BaseModel):
    finding: str
    confidence: Confidence
    postings_count: int = Field(ge=0)
    evidence_ids: list[str] = Field(default_factory=list)


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: SalaryBand | None = None
    top_skills: list[str] = Field(default_factory=list, max_length=8)
    salary_note: str | None = None


class RunNotes(BaseModel):
    questions_asked: list[str] = Field(default_factory=list)
    answers_received: list[str] = Field(default_factory=list)
    postings_retrieved: int = Field(ge=0)
    unique_postings_analyzed: int = Field(ge=0)
    assumptions: list[str] = Field(default_factory=list)
    retries_used: int = Field(ge=0, le=2)
    warnings: list[str] = Field(default_factory=list)
    data_window_days: int = Field(ge=1)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[MarketInsight] = Field(min_length=3, max_length=3)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    hiring_outlook_reason: str
    run_notes: RunNotes

    @field_validator("summary")
    @classmethod
    def summary_has_two_or_three_sentences(cls, value: str) -> str:
        value = " ".join(value.split())
        sentence_count = sum(value.count(mark) for mark in ".!?" )
        if sentence_count not in (2, 3):
            raise ValueError("Summary must contain 2 or 3 sentences")
        return value

