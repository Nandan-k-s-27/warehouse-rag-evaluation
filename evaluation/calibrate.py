"""Check the judge against a person. Until this is done, the judge's score is an opinion.

1. `uv run python -m evaluation.calibrate export RUN_FOLDER grades.csv` writes answers without the judge's grade.
2. A person fills the column `human` with yes, partly or no.
3. `uv run python -m evaluation.calibrate score RUN_FOLDER grades.csv` prints the agreement.
"""

import argparse
import csv
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from rich.console import Console

from evaluation.compare import load_run
from evaluation.metrics import cohens_kappa, wilson_interval
from evaluation.questions import load_questions

FIELDS = ["version", "question_id", "question", "reference", "answer", "human"]
GRADES = frozenset({"yes", "partly", "no"})
FORMULA_PREFIXES = ("=", "+", "-", "@")
LEADING_CONTROL_PREFIXES = ("\t", "\r", "\n")


def _csv_cell(value: object) -> str:
    """Neutralize leading spreadsheet formula triggers (including after whitespace) in CSV cells."""
    text = str(value)
    if text.startswith(LEADING_CONTROL_PREFIXES) or text.lstrip().startswith(FORMULA_PREFIXES):
        return f"'{text}"
    return text


def graded_rows(folder: Path) -> list[dict[str, Any]]:
    rows = load_run(folder).rows.values()
    return [row for row in rows if row.get("judgement") and row["judgement"]["verdict"]]


def export(folder: Path, target: Path, count: int) -> int:
    questions = {question.id: question for question in load_questions()}
    rows = graded_rows(folder)
    chosen = random.Random(0).sample(rows, min(count, len(rows)))  # noqa: S311 - a sample, not a secret
    with target.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        for row in chosen:
            question = questions[row["question_id"]]
            writer.writerow(
                {
                    "version": _csv_cell(row["version"]),
                    "question_id": _csv_cell(question.id),
                    "question": _csv_cell(question.question),
                    "reference": _csv_cell(question.reference),
                    "answer": _csv_cell(row["text"]),
                    "human": "",
                }
            )
    return len(chosen)


def agreement(folder: Path, grades: Path) -> dict[str, Any]:
    judged = {
        (row["version"], row["question_id"]): row["judgement"]["verdict"]["correct"] for row in graded_rows(folder)
    }
    human: list[str] = []
    judge: list[str] = []
    seen: set[tuple[str, str]] = set()
    skipped = 0
    with grades.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            version = row.get("version")
            question_id = row.get("question_id")
            raw_human = row.get("human")
            if version is None or question_id is None or raw_human is None:
                raise ValueError("CSV must contain 'version', 'question_id' and 'human' columns")
            key = (version, question_id)
            if key in seen:
                raise ValueError(f"duplicate row for {version} {question_id}")
            seen.add(key)
            grade = raw_human.strip().lower()
            if not grade:
                skipped += 1
                continue
            if grade not in GRADES:
                raise ValueError(f"{question_id}: '{grade}' is not yes, partly or no")
            if key not in judged:
                raise ValueError(f"missing judged answer for {version} {question_id}")
            human.append(grade)
            judge.append(judged[key])
    if not human:
        raise ValueError("the column 'human' is empty")
    same = sum(a == b for a, b in zip(human, judge, strict=True))
    return {
        "graded": len(human),
        "skipped": skipped,
        "same": same,
        "interval": wilson_interval(same, len(human)),
        "kappa": cohens_kappa(human, judge),
        "differences": Counter((h, j) for h, j in zip(human, judge, strict=True) if h != j),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["export", "score"])
    parser.add_argument("run", type=Path)
    parser.add_argument("grades", type=Path)
    parser.add_argument("--count", type=int, default=40)
    arguments = parser.parse_args()
    console = Console()
    if arguments.action == "export":
        if arguments.grades.exists():
            parser.error(f"{arguments.grades} exists; it may hold grades, so it is not overwritten")
        written = export(arguments.run, arguments.grades, arguments.count)
        console.print(f"{written} answers written. Fill in the column 'human'.")
        return 0 if written else 1
    result = agreement(arguments.run, arguments.grades)
    low, high = result["interval"]
    console.print(
        f"Agreement: {result['same']} of {result['graded']} ({low:.0%} to {high:.0%}), kappa {result['kappa']:.2f}"
    )
    if result["skipped"]:
        console.print(f"Skipped {result['skipped']} blank row(s).")
    for (person, model), count in result["differences"].most_common():
        console.print(f"  person said {person}, judge said {model}: {count}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
