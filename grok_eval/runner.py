"""Suite runner for evaluating prompts across xAI Grok models."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

import requests

from .validators import evaluate_case

DEFAULT_BASE_URL = "https://api.x.ai/v1"


class GrokEvalError(RuntimeError):
    """Raised when evaluation execution or suite loading fails."""


@dataclass
class CaseResult:
    case_id: str
    model: str
    passed: bool
    latency_s: float
    failures: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    results: list[CaseResult] = field(default_factory=list)

    def summary_by_model(self) -> list[dict[str, Any]]:
        grouped: dict[str, list[CaseResult]] = {}
        for row in self.results:
            grouped.setdefault(row.model, []).append(row)

        summary: list[dict[str, Any]] = []
        for model, items in grouped.items():
            total = len(items)
            passed = sum(1 for i in items if i.passed)
            avg_latency = sum(i.latency_s for i in items) / total if total else 0.0
            summary.append(
                {
                    "model": model,
                    "passed": passed,
                    "total": total,
                    "pass_rate": round((passed / total) * 100.0, 1) if total else 0.0,
                    "avg_latency_s": round(avg_latency, 3),
                }
            )
        return summary

    def all_passed(self) -> bool:
        return all(row.passed for row in self.results)


class EvalRunner:
    """Runs JSON evaluation suites against xAI ``/v1/responses``."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.api_key = api_key or os.environ.get("XAI_API_KEY")
        self.base_url = (
            base_url or os.environ.get("XAI_BASE_URL") or DEFAULT_BASE_URL
        ).rstrip("/")
        self.timeout = timeout

    def run_suite(
        self, cases: list[dict[str, Any]], models: list[str]
    ) -> EvalReport:
        if not self.api_key:
            raise GrokEvalError("XAI_API_KEY is not set.")

        report = EvalReport()
        for model in models:
            for idx, case in enumerate(cases):
                case_id = str(case.get("id") or f"case-{idx + 1}")
                started = time.perf_counter()
                output = self._call_model(model, case)
                latency = time.perf_counter() - started
                failures = evaluate_case(output, case.get("expect", {}))
                report.results.append(
                    CaseResult(
                        case_id=case_id,
                        model=model,
                        passed=not failures,
                        latency_s=latency,
                        failures=failures,
                    )
                )
        return report

    def _call_model(self, model: str, case: dict[str, Any]) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "input": str(case["prompt"]),
        }
        if case.get("system"):
            payload["instructions"] = str(case["system"])
        if case.get("json_schema"):
            payload["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": str(case.get("schema_name") or "eval_output"),
                    "strict": True,
                    "schema": case["json_schema"],
                }
            }

        try:
            response = requests.post(
                f"{self.base_url}/responses",
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                json=payload,
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise GrokEvalError(f"Could not reach xAI API: {exc}") from exc

        if not response.ok:
            raise GrokEvalError(
                f"xAI API returned HTTP {response.status_code}: {response.text[:300]}"
            )

        body = response.json()
        if isinstance(body.get("output_text"), str):
            return body["output_text"]
        for item in body.get("output", []):
            if isinstance(item, dict):
                for block in item.get("content", []):
                    if isinstance(block, dict) and isinstance(block.get("text"), str):
                        return block["text"]
        raise GrokEvalError("Missing output_text in xAI /responses payload")


def render_markdown(report: EvalReport) -> str:
    """Render an evaluation report as Markdown tables."""
    lines = [
        "## Grok Eval Summary",
        "",
        "| Model | Passed | Total | Pass Rate | Avg Latency (s) |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for row in report.summary_by_model():
        lines.append(
            f"| {row['model']} | {row['passed']} | {row['total']} | "
            f"{row['pass_rate']:.1f}% | {row['avg_latency_s']:.3f} |"
        )
    lines.extend(["", "### Case Details", ""])
    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        detail = f" — {', '.join(item.failures)}" if item.failures else ""
        lines.append(
            f"- [{status}] `{item.model}` / `{item.case_id}` "
            f"({item.latency_s:.3f}s){detail}"
        )
    return "\n".join(lines)
