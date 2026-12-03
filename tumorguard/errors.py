"""Structured validation findings shared by all layers."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ValidationIssue:
    """A validation finding. severity: 'error' (rejects the input), 'warning' or 'info'."""

    code: str
    message: str
    field: str | None = None
    severity: str = "error"
    details: dict | None = None


class InputValidationError(Exception):
    def __init__(self, issues: list[ValidationIssue]):
        super().__init__("; ".join(i.message for i in issues))
        self.issues = issues


def issue(code: str, message: str, field: str | None = None, details: dict | None = None) -> InputValidationError:
    return InputValidationError([ValidationIssue(code, message, field, "error", details)])
