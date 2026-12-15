"""Measure the rule-based overview detector on every question set in the repository.

Code-specific sets (every question should be "no"): the retrieval dev and held-out splits
(`eval/questions/*.json`), `holdout2`, `holdout3`, the structural set (`eval/structural_questions.json`,
which stores a kind and a subject, rendered here into a question with one fixed template per kind), the
answer smoke set, and the hand-written hard negatives in `eval/overview_detector_cases.json`.

Overview sets (every question should be "yes"): `eval/questions/overview/*.json` dev and held-out
halves, and the hand-written positives in the cases file.

No model, no network. Prints counts, then every false positive and every miss.

    .venv/bin/python scripts/eval_overview_detector.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from codeatlas.services.qa.overview_detector import is_overview_question, normalise  # noqa: E402

QUESTIONS = ROOT / "eval" / "questions"
STRUCTURAL_TEMPLATES = {
    "where_defined": "Where is {subject} defined?",
    "who_calls": "Who calls {subject}?",
    "who_imports": "Which files import {subject}?",
}


def _retrieval(folder: Path, split: str | None) -> list[str]:
    out: list[str] = []
    for path in sorted(folder.glob("*.json")):
        for q in json.loads(path.read_text("utf-8"))["questions"]:
            if split is None or q["split"] == split:
                out.append(q["question"])
    return out


def question_sets() -> list[tuple[str, str, list[str]]]:
    """(name, expected 'code' or 'overview', questions)."""
    structural = [
        STRUCTURAL_TEMPLATES[q["kind"]].format(subject=q["subject"])
        for q in json.loads((ROOT / "eval" / "structural_questions.json").read_text("utf-8"))
    ]
    smoke = [q["question"] for q in json.loads((ROOT / "eval" / "answer_smoke_questions.json").read_text("utf-8"))]
    cases = json.loads((ROOT / "eval" / "overview_detector_cases.json").read_text("utf-8"))
    return [
        ("dev", "code", _retrieval(QUESTIONS, "dev")),
        ("held-out", "code", _retrieval(QUESTIONS, "test")),
        ("holdout2", "code", _retrieval(QUESTIONS / "holdout2", None)),
        ("holdout3", "code", _retrieval(QUESTIONS / "holdout3", None)),
        ("structural", "code", structural),
        ("answer smoke", "code", smoke),
        ("hard negatives", "code", cases["negative"]),
        ("overview dev", "overview", _retrieval(QUESTIONS / "overview", "dev")),
        ("overview held-out", "overview", _retrieval(QUESTIONS / "overview", "test")),
        ("paraphrases", "overview", cases["positive"]),
    ]


def measure() -> list[dict]:
    rows = []
    for name, expected, questions in question_sets():
        said_yes = [q for q in questions if is_overview_question(q)]
        wrong = said_yes if expected == "code" else [q for q in questions if q not in said_yes]
        screened = sum(1 for q in questions if normalise(q) is None)
        rows.append(
            {"set": name, "expected": expected, "n": len(questions), "yes": len(said_yes), "wrong": wrong,
             "screened": screened}
        )  # fmt: skip
    return rows


def main() -> int:
    rows = measure()
    print(f"{'set':18s} {'expect':8s} {'n':>4s} {'yes':>4s} {'FP':>4s} {'miss':>5s} {'screened':>9s}")
    for r in rows:
        fp = len(r["wrong"]) if r["expected"] == "code" else 0
        miss = len(r["wrong"]) if r["expected"] == "overview" else 0
        print(f"{r['set']:18s} {r['expected']:8s} {r['n']:4d} {r['yes']:4d} {fp:4d} {miss:5d} {r['screened']:9d}")
    print("('screened' = rejected before any template: a code mark, too long, or empty)")
    for r in rows:
        label = "false positives" if r["expected"] == "code" else "misses"
        print(f"\n{r['set']} {label} ({len(r['wrong'])}):")
        for q in r["wrong"]:
            print(f"  - {q}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
