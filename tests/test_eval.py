"""Offline unit tests for grok-eval."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from grok_eval.cli import main
from grok_eval.validators import evaluate_case


class _FakeResponse:
    def __init__(self, status_code: int = 200, payload: dict | None = None) -> None:
        self.status_code = status_code
        self._payload = payload or {}
        self.text = json.dumps(self._payload)

    @property
    def ok(self) -> bool:
        return 200 <= self.status_code < 300

    def json(self) -> dict:
        return self._payload


class EvalTests(unittest.TestCase):
    def test_evaluate_case_checks_all_assertions(self) -> None:
        failures = evaluate_case(
            '{"category": "config", "severity": "high"}',
            {
                "contains": ["config"],
                "not_contains": ["traceback"],
                "regex": [r'"severity":\s*"high"'],
                "json_keys": ["category", "severity"],
            },
        )
        self.assertEqual(failures, [])

    def test_evaluate_case_reports_missing_key(self) -> None:
        failures = evaluate_case('{"category": "config"}', {"json_keys": ["severity"]})
        self.assertEqual(len(failures), 1)
        self.assertIn("severity", failures[0])

    @patch("grok_eval.runner.requests.post")
    def test_cli_runs_suite_and_fails_strict_when_assertion_fails(self, post) -> None:
        post.return_value = _FakeResponse(payload={"output_text": "no match"})
        with patch.dict(os.environ, {"XAI_API_KEY": "test-key"}, clear=True):
            with tempfile.TemporaryDirectory() as tmp:
                suite = Path(tmp) / "suite.json"
                suite.write_text(
                    json.dumps(
                        [
                            {
                                "id": "check-1",
                                "prompt": "say hi",
                                "expect": {"contains": ["hello"]},
                            }
                        ]
                    ),
                    encoding="utf-8",
                )
                code = main([str(suite), "--models", "grok-4", "--strict"])
                self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
