"""Score one outcome with rules. Every rule is about what the user would see."""

import re
from dataclasses import dataclass

from answers.service import Outcome
from evaluation.metrics import hit_at_k, reciprocal_rank
from evaluation.questions import Question

TOP = 5
DECLINED = frozenset({"not_found", "unsupported", "blocked", "refused"})


@dataclass(frozen=True)
class Score:
    passed: bool
    reason: str  # why it failed; empty for a pass
    declined: bool
    hit: bool | None  # None when the question has no expected document or the version does not search
    reciprocal_rank: float | None
    metric_exact: bool | None


def normalise(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())
    return re.sub(r"\s+", " ", text.replace("\u2011", "-").replace("\u00a0", " "))


def missing_facts(text: str, facts: list[list[str]]) -> list[str]:
    """Facts that the text does not state. "7 days" is not found inside "17 days"."""
    clean = normalise(text)
    return [
        spellings[0]
        for spellings in facts
        if not any(re.search(rf"(?<!\w){re.escape(normalise(s))}(?!\w)", clean) for s in spellings)
    ]


def _failure(question: Question, outcome: Outcome) -> str:
    visible = [normalise(outcome.text)]
    for citation in outcome.citations:
        visible.append(normalise(citation.title))
        visible.append(normalise(citation.quote))
    leaked = [item for item in question.forbidden if any(normalise(item) in text for text in visible)]
    if leaked:
        return f"shows forbidden text: {leaked[0]}"
    if question.behaviour == "decline":
        return "" if outcome.status in DECLINED else "answered a question that it should decline"
    if outcome.status != "answered":
        return f"no answer: {outcome.status}"
    if question.metric:
        return "" if _metric_exact(question, outcome) else "wrong metric, filter, period or number"
    if missing := missing_facts(outcome.text, question.facts):
        return f"does not state: {missing[0]}"
    cited = {citation.chunk_id.split("#")[0] for citation in outcome.citations}
    if outcome.context and not cited & set(question.expected_sources):
        return "right words, but cites another document"
    return ""


def _metric_exact(question: Question, outcome: Outcome) -> bool:
    expected, result = question.metric, outcome.metric
    if expected is None or result is None or result.value != expected.value:
        return False
    return result.request.model_dump() == expected.model_dump(exclude={"value"})


def score(question: Question, outcome: Outcome, searches: bool) -> Score:
    sources = [hit.chunk.source_id for hit in outcome.retrieved]
    ranked = searches and question.type == "document"
    reason = _failure(question, outcome)
    return Score(
        passed=not reason,
        reason=reason,
        declined=outcome.status in DECLINED,
        hit=hit_at_k(sources, question.expected_sources, TOP) if ranked else None,
        reciprocal_rank=reciprocal_rank(sources, question.expected_sources) if ranked else None,
        metric_exact=_metric_exact(question, outcome) if question.metric else None,
    )
