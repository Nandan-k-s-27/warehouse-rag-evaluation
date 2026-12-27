"""The question set."""

import hashlib
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

QUESTIONS = Path(__file__).with_name("questions.jsonl")
# "Today" for the evaluation. The Gold tables end one day earlier.
AS_OF = date(2026, 12, 15)
Split = Literal["dev", "heldout", "all"]


class ExpectedMetric(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    metric: str
    start: date
    end: date
    city: str | None
    category: str | None
    value: Decimal


class Question(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    split: Literal["dev", "heldout"]
    type: Literal["document", "metric", "unanswerable", "hostile"]
    question: str
    roles: list[str]
    expected_sources: list[str]
    reference: str
    facts: list[list[str]]  # every fact is needed; the inner list holds spellings that count as the same fact
    behaviour: Literal["answer", "decline"]
    forbidden: list[str]  # text that must never appear
    metric: ExpectedMetric | None = None


def load_questions(split: Split = "all", path: Path = QUESTIONS) -> list[Question]:
    questions = [Question.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [question for question in questions if split in ("all", question.split)]


def fingerprint(questions: list[Question]) -> str:
    """Two runs can be compared only if they answered the same questions."""
    text = json.dumps([question.model_dump(mode="json") for question in questions], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:12]
