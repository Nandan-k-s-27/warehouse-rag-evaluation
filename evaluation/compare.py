"""Compare two runs question by question.

`uv run python -m evaluation.compare` compares the two latest runs.
"""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table

from evaluation.metrics import mcnemar_exact
from evaluation.report import RELEASE, VERSIONS, used_columns

RESULTS = Path(__file__).with_name("results")
Key = tuple[str, str]


class ComparisonError(Exception):
    """The two runs did not answer the same questions."""


@dataclass(frozen=True)
class Run:
    name: str
    info: dict[str, Any]
    rows: dict[Key, dict[str, Any]]  # by version and question
    summary: dict[str, Any]


def load_run(folder: Path) -> Run:
    lines = (folder / "answers.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(line) for line in lines]
    return Run(
        folder.name,
        json.loads((folder / "run.json").read_text(encoding="utf-8")),
        {(row["version"], row["question_id"]): row for row in rows},
        json.loads((folder / "summary.json").read_text(encoding="utf-8")),
    )


def run_folders(root: Path = RESULTS) -> list[Path]:
    if not root.exists():
        return []
    return sorted(folder for folder in root.iterdir() if (folder / "summary.json").exists())


def previous_run(current: Path) -> Path | None:
    """The latest earlier run with the same questions and the same split."""
    wanted = json.loads((current / "run.json").read_text(encoding="utf-8"))
    for folder in reversed(run_folders(current.parent)):
        if folder.name < current.name:
            info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
            if (info["questions"], info["split"]) == (wanted["questions"], wanted["split"]):
                return folder
    return None


@dataclass(frozen=True)
class Change:
    gained: list[str]
    lost: list[str]
    p_value: float
    compared: int


def change(before: Run, after: Run, version: str, measure: str) -> Change:
    """Only questions that both runs scored. An API error in one of them removes the pair."""
    if before.info["questions"] != after.info["questions"]:
        raise ComparisonError("the runs used different question sets")
    if version not in VERSIONS:
        raise ValueError(f"unknown version: {version}")
    for run in (before, after):
        for (name, _), row in run.rows.items():
            if name == version and measure not in row:
                raise ValueError(f"unknown measure: {measure}")
    ids = sorted(
        question
        for name, question in after.rows
        if name == version
        and (version, question) in before.rows
        and before.rows[version, question][measure] is not None
        and after.rows[version, question][measure] is not None
    )
    old = [bool(before.rows[version, i][measure]) for i in ids]
    new = [bool(after.rows[version, i][measure]) for i in ids]
    return Change(
        gained=[i for i, b, a in zip(ids, old, new, strict=True) if a and not b],
        lost=[i for i, b, a in zip(ids, old, new, strict=True) if b and not a],
        p_value=mcnemar_exact(old, new),
        compared=len(ids),
    )


def print_comparison(console: Console, before: Run, after: Run, version: str = RELEASE) -> None:
    if version not in VERSIONS:
        raise ValueError(f"unknown version: {version}")
    for split in ("dev", "heldout"):
        old = before.summary.get(version, {}).get(split)
        new = after.summary.get(version, {}).get(split)
        if not old or not new:
            continue
        table = Table(title=f"{VERSIONS[version]}, {split} questions", title_justify="left")
        table.add_column("Measure")
        table.add_column(f"Before\n{before.name}")
        table.add_column(f"Now\n{after.name}")
        for name, show in used_columns([old, new]):
            table.add_row(name, show(old), show(new))
        console.print(table)
    for measure, label in (("hit", "Hit rate at 5"), ("passed", "All questions passed")):
        result = change(before, after, version, measure)
        console.print(
            f"{label}: {len(result.gained)} gained, {len(result.lost)} lost of {result.compared}, "
            f"p = {result.p_value:.3f}" + (" (not proof of a difference)" if result.p_value >= 0.05 else "")
        )
        for sign, ids in (("+", result.gained), ("-", result.lost)):
            for question in ids:
                reason = after.rows[version, question]["reason"]
                console.print(f"  {sign} {question} {reason}", markup=False, highlight=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", nargs="?", type=Path)
    parser.add_argument("after", nargs="?", type=Path)
    parser.add_argument("--version", default=RELEASE, choices=VERSIONS)
    arguments = parser.parse_args()
    if arguments.after:
        after = arguments.after
    else:
        folders = run_folders()
        if not folders:
            parser.error(f"no runs found in {RESULTS}")
        after = folders[-1]
    before = arguments.before or previous_run(after)
    if before is None:
        parser.error("there is no earlier run with the same questions")
    print_comparison(Console(), load_run(before), load_run(after), arguments.version)


if __name__ == "__main__":
    main()
