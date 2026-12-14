from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

from dotenv import load_dotenv
from langgraph.types import Command

from talent_scout.graph import build_graph
from talent_scout.render import to_json, to_markdown, write_outputs
from talent_scout.schemas import HiringRequest, MarketBrief


def _ask_for_request(args: argparse.Namespace) -> HiringRequest:
    role = args.role or input("Role: ").strip()
    location = args.location or input("Location: ").strip()
    country_code = args.country_code or input("Country code (two letters, e.g. in; blank if unknown): ").strip() or None
    return HiringRequest(
        role=role,
        location=location,
        country_code=country_code,
        seniority=args.seniority,
        work_mode=args.work_mode,
        currency=args.currency,
    )


def _answer_key(question: str) -> str:
    lower = question.lower()
    if "kind of" in lower or "role" in lower:
        return "role"
    if "country" in lower or "two-letter" in lower:
        return "country"
    return "location"


def _print_outputs(result: dict, output_dir: str | None) -> None:
    brief = MarketBrief.model_validate(result["brief"])
    print("\n=== JSON brief ===")
    print(to_json(brief))
    print("\n=== Readable brief ===")
    print(to_markdown(brief))
    if output_dir:
        write_outputs(brief, output_dir)
        print(f"Saved brief and run notes under {Path(output_dir).resolve()}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Create an evidence-backed talent market brief.")
    parser.add_argument("--role", help="Hiring role or title")
    parser.add_argument("--location", help="City, region, or country")
    parser.add_argument("--country-code", help="Two-letter Adzuna code, e.g. in, gb, us")
    parser.add_argument("--seniority")
    parser.add_argument("--work-mode", choices=["remote", "hybrid", "onsite"])
    parser.add_argument("--currency", help="Preferred currency; no FX conversion is performed")
    parser.add_argument("--thread-id", default=None, help="Override the in-process checkpoint thread ID")
    parser.add_argument("--output-dir", default=None, help="Folder for brief.json, brief.md, and run_notes.json")
    args = parser.parse_args()

    try:
        request = _ask_for_request(args)
        thread_id = args.thread_id or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        app = build_graph()
        print(f"Thread ID: {thread_id}")
        result = app.invoke({"request": request.model_dump(mode="json", exclude_none=True)}, config)
        while result.get("__interrupt__"):
            interrupt_value = result["__interrupt__"][0].value
            questions = interrupt_value.get("questions", [])
            print("\nI need a little more detail before searching:")
            answers = {}
            for question in questions:
                print(f"- {question}")
                answers[_answer_key(question)] = input("  Answer: ").strip()
            result = app.invoke(Command(resume=answers), config)
        if result.get("request_error"):
            print(f"Cannot start the search: {result['request_error']}")
            raise SystemExit(2)
        _print_outputs(result, args.output_dir)
    except (KeyboardInterrupt, EOFError):
        print("\nRun cancelled before a brief was produced.")
    except Exception as exc:
        print(f"Could not complete the run: {type(exc).__name__}: {exc}")
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

