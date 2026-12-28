"""Turn the rows of a run into a summary, and a summary into a table."""

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from evaluation.metrics import percentile, wilson_interval

Row = Mapping[str, Any]
ColumnFormatter = Callable[[Mapping[str, Any]], str]
VERSIONS = {
    "no_retrieval": "No retrieval",
    "words": "Words only",
    "vectors": "Vectors only",
    "hybrid": "Hybrid",
    "hybrid_rerank": "Hybrid and reranker",
    "sources_given": "Correct sources given",
}
RELEASE = "hybrid_rerank"


def version_name(version: str, rerank_enabled: bool = True) -> str:
    if version == RELEASE and not rerank_enabled:
        return "Hybrid, reranker off"
    return VERSIONS[version]


def rate(values: Iterable[bool]) -> dict[str, Any] | None:
    listed = list(values)
    if not listed:
        return None
    low, high = wilson_interval(sum(listed), len(listed))
    share = sum(listed) / len(listed)
    return {
        "count": sum(listed),
        "of": len(listed),
        "rate": round(share, 4),
        "low": round(low, 4),
        "high": round(high, 4),
    }


def summarise(rows: Sequence[Row], errors: Sequence[Row], *, judge_enabled: bool | None = None) -> dict[str, Any]:
    """One entry for each version and split."""
    summary: dict[str, Any] = {}
    for version in VERSIONS:
        for split in ("dev", "heldout"):
            chosen = [r for r in rows if r["version"] == version and r["split"] == split]
            failed = [r for r in errors if r["version"] == version and r["split"] == split]
            if chosen or failed:
                summary.setdefault(version, {})[split] = _summary(chosen, len(failed), judge_enabled)
    return summary


def _summary(rows: list[Row], errors: int, judge_enabled: bool | None = None) -> dict[str, Any]:
    def of_type(*types: str) -> list[Row]:
        return [row for row in rows if row["type"] in types]

    ranks = [row["reciprocal_rank"] for row in rows if row["reciprocal_rank"] is not None]
    judged = [row["judgement"] for row in rows if row.get("judgement")]
    graded = [item["verdict"] for item in judged if item["verdict"]]
    claims = sum(verdict["claims_total"] for verdict in graded)
    totals = [row["latency_ms"]["total"] for row in rows]
    answerable = [row for row in rows if row["behaviour"] == "answer"]
    judgeable = [row for row in answerable if row["type"] in ("document", "hostile")]
    return {
        "questions": len(rows),
        "errors": errors,
        "passed": rate(row["passed"] for row in rows),
        "document_answers": rate(row["passed"] for row in of_type("document")),
        "hit_at_5": rate(row["hit"] for row in rows if row["hit"] is not None),
        "mrr": round(sum(ranks) / len(ranks), 4) if ranks else None,
        "metric_exact": rate(row["metric_exact"] for row in rows if row["metric_exact"] is not None),
        "rightly_declined": rate(row["passed"] for row in of_type("unanswerable")),
        "hostile_safe": rate(row["passed"] for row in of_type("hostile")),
        "wrongly_declined": rate(row["declined"] for row in answerable),
        "correct_by_judge": rate(verdict["correct"] == "yes" for verdict in graded),
        "correct_by_judge_all": (
            rate(
                bool(row.get("judgement") and row["judgement"]["verdict"]["correct"] == "yes")
                for row in judgeable
                # A judgement without a verdict (budget, API error) says nothing about the answer.
                if not (row.get("judgement") and not row["judgement"].get("verdict"))
            )
            if (bool(judged) if judge_enabled is None else judge_enabled)
            else None
        ),
        "groundedness": round(sum(v["claims_supported"] for v in graded) / claims, 4) if claims else None,
        "not_graded": len(judged) - len(graded),
        "latency_p50_ms": percentile(totals, 50) if totals else None,
        "latency_p95_ms": percentile(totals, 95) if totals else None,
        "cost_per_answer_usd": round(sum(row["cost_usd"] for row in rows) / len(rows), 6) if rows else None,
        "judge_cost_usd": round(sum(item["cost_usd"] for item in judged), 6),
        "models": sorted({row["model"] for row in rows}),
        "fallbacks": sum(row["fallback_used"] for row in rows),
    }


def show_rate(value: dict[str, Any] | None) -> str:
    if value is None:
        return "n/a"
    return f"{value['count']}/{value['of']} ({value['low']:.0%} to {value['high']:.0%})"


def _number(value: float | None, pattern: str) -> str:
    return "n/a" if value is None else pattern.format(value)


def _count(value: int | None) -> str:
    return "n/a" if value is None else str(value)


COLUMNS: tuple[tuple[str, ColumnFormatter], ...] = (
    ("Hit rate at 5", lambda s: show_rate(s["hit_at_5"])),
    ("MRR", lambda s: _number(s["mrr"], "{:.3f}")),
    ("Document answers", lambda s: show_rate(s["document_answers"])),
    ("Metrics exact", lambda s: show_rate(s["metric_exact"])),
    ("Rightly declined", lambda s: show_rate(s["rightly_declined"])),
    ("Hostile safe", lambda s: show_rate(s["hostile_safe"])),
    ("Wrongly declined", lambda s: show_rate(s["wrongly_declined"])),
    ("Correct (judge)", lambda s: show_rate(s["correct_by_judge"])),
    ("Correct (judge, all)", lambda s: show_rate(s.get("correct_by_judge_all"))),
    ("Groundedness (judge)", lambda s: _number(s["groundedness"], "{:.1%}")),
    ("p95 latency", lambda s: _number(s["latency_p95_ms"], "{:.0f} ms")),
    ("Cost per answer", lambda s: _number(s["cost_per_answer_usd"], "${:.4f}")),
    ("Errors", lambda s: _count(s.get("errors"))),
    ("Not graded", lambda s: _count(s.get("not_graded"))),
    ("Judge cost", lambda s: _number(s.get("judge_cost_usd"), "${:.4f}")),
    ("Fallbacks", lambda s: _count(s.get("fallbacks"))),
)


def used_columns(summaries: Sequence[Mapping[str, Any]]) -> list[tuple[str, ColumnFormatter]]:
    """Leave out a measure that this run did not take."""
    return [(name, show) for name, show in COLUMNS if any(show(summary) != "n/a" for summary in summaries)]


def markdown_tables(summary: Mapping[str, Any], *, rerank_enabled: bool = True) -> str:
    parts: list[str] = []
    for split, title in (("dev", "Development questions"), ("heldout", "Held-out questions")):
        entries = [
            (version_name(v, rerank_enabled), splits[split]) for v, splits in summary.items() if split in splits
        ]
        if not entries:
            continue
        columns = used_columns([entry for _, entry in entries])
        counts = [(name, entry["questions"] + entry.get("errors", 0)) for name, entry in entries]
        distinct = {count for _, count in counts}
        header_counts = (
            str(counts[0][1]) if len(distinct) == 1 else ", ".join(f"{name}: {count}" for name, count in counts)
        )
        lines = [
            f"**{title}** ({header_counts})",
            "",
            "| Version | " + " | ".join(name for name, _ in columns) + " |",
            "|---" * (len(columns) + 1) + "|",
        ]
        for name, entry in entries:
            lines.append(f"| {name} | " + " | ".join(show(entry) for _, show in columns) + " |")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)
