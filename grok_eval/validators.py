"""Deterministic assertions for evaluating model outputs."""

from __future__ import annotations

import json
import re
from typing import Any


def evaluate_case(output: str, expectations: dict[str, Any]) -> list[str]:
    """Return a list of failure descriptions; empty list means all checks passed."""
    failures: list[str] = []

    for needle in expectations.get("contains", []):
        if needle not in output:
            failures.append(f"missing substring {needle!r}")

    for forbidden in expectations.get("not_contains", []):
        if forbidden in output:
            failures.append(f"found forbidden substring {forbidden!r}")

    for pattern in expectations.get("regex", []):
        if not re.search(pattern, output, flags=re.MULTILINE):
            failures.append(f"regex did not match: {pattern!r}")

    required_keys = expectations.get("json_keys")
    if required_keys is not None:
        try:
            parsed = json.loads(output)
        except ValueError as exc:
            failures.append(f"invalid JSON output: {exc}")
        else:
            if not isinstance(parsed, dict):
                failures.append("expected top-level JSON object")
            else:
                for key in required_keys:
                    if key not in parsed:
                        failures.append(f"missing JSON key {key!r}")

    return failures
