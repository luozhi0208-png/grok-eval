"""Lightweight prompt and structured-output evaluation harness for Grok models."""

from .runner import CaseResult, EvalReport, EvalRunner, render_markdown
from .validators import evaluate_case

__version__ = "0.1.0"

__all__ = [
    "CaseResult",
    "EvalReport",
    "EvalRunner",
    "__version__",
    "evaluate_case",
    "render_markdown",
]
