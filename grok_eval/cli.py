"""Command-line interface for grok-eval."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from . import __version__
from .runner import EvalRunner, GrokEvalError, render_markdown


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="grok-eval",
        description="Run prompt and structured-output regression suites on Grok models.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    parser.add_argument("suite", help="path to JSON evaluation suite file")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["grok-4"],
        help="one or more model IDs to evaluate",
    )
    parser.add_argument(
        "--format",
        choices=("markdown", "json"),
        default="markdown",
        help="output format",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="exit with code 2 if any evaluation case fails",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cases = json.loads(Path(args.suite).read_text(encoding="utf-8"))
        if not isinstance(cases, list):
            raise GrokEvalError("Suite JSON must be an array of test cases.")
        report = EvalRunner().run_suite(cases, args.models)
    except (OSError, ValueError, GrokEvalError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.format == "json":
        print(
            json.dumps(
                {
                    "summary": report.summary_by_model(),
                    "cases": [
                        {
                            "case_id": c.case_id,
                            "model": c.model,
                            "passed": c.passed,
                            "latency_s": round(c.latency_s, 3),
                            "failures": c.failures,
                        }
                        for c in report.results
                    ],
                },
                indent=2,
            )
        )
    else:
        print(render_markdown(report))

    if args.strict and not report.all_passed():
        return 2
    return 0
