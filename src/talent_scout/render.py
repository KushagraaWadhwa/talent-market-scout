from __future__ import annotations

import json

from talent_scout.schemas import MarketBrief


def to_json(brief: MarketBrief) -> str:
    return brief.model_dump_json(indent=2)


def to_markdown(brief: MarketBrief) -> str:
    lines = [
        f"# Talent Market Brief: {brief.role} in {brief.location}",
        "",
        "## Summary",
        "",
        brief.summary,
        "",
        "## Market insights",
        "",
    ]
    for insight in brief.insights:
        ids = ", ".join(f"`{item}`" for item in insight.evidence_ids) or "No posting IDs available"
        lines.append(f"- **{insight.finding}**")
        lines.append(f"  - Confidence: {insight.confidence.value}; postings behind finding: {insight.postings_count}")
        lines.append(f"  - Evidence IDs: {ids}")
    lines.extend(["", "## Recommendations", "", f"- Suggested title: **{brief.recommendations.suggested_title}**"])
    band = brief.recommendations.salary_band
    if band:
        lines.append(
            f"- Salary band: **{band.minimum:,.0f}–{band.maximum:,.0f} {band.currency} per {band.period}** "
            f"(median {band.median:,.0f}; {band.sample_size} comparable postings)"
        )
    elif brief.recommendations.salary_note:
        lines.append(f"- Salary band: {brief.recommendations.salary_note}")
    if brief.recommendations.top_skills:
        lines.append(f"- Skills to lead with: {', '.join(brief.recommendations.top_skills)}")
    lines.extend([
        "",
        "## Hiring outlook",
        "",
        f"**{brief.hiring_outlook.value}** — {brief.hiring_outlook_reason}",
        "",
        "## Run notes",
        "",
        f"- Postings retrieved: {brief.run_notes.postings_retrieved}",
        f"- Unique postings analyzed: {brief.run_notes.unique_postings_analyzed}",
        f"- Search window: last {brief.run_notes.data_window_days} days",
        f"- Broadened retries used: {brief.run_notes.retries_used}",
    ])
    if brief.run_notes.questions_asked:
        lines.append("- Questions asked: " + " | ".join(brief.run_notes.questions_asked))
    if brief.run_notes.answers_received:
        lines.append("- Answers received: " + " | ".join(brief.run_notes.answers_received))
    for assumption in brief.run_notes.assumptions:
        lines.append(f"- Assumption: {assumption}")
    for warning in brief.run_notes.warnings:
        lines.append(f"- Warning: {warning}")
    return "\n".join(lines) + "\n"


def write_outputs(brief: MarketBrief, folder: str) -> None:
    from pathlib import Path

    target = Path(folder)
    target.mkdir(parents=True, exist_ok=True)
    (target / "brief.json").write_text(to_json(brief) + "\n", encoding="utf-8")
    (target / "brief.md").write_text(to_markdown(brief), encoding="utf-8")
    run_notes = brief.run_notes.model_dump_json(indent=2) + "\n"
    (target / "run_notes.json").write_text(run_notes, encoding="utf-8")

