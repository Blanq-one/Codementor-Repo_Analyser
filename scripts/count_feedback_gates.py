"""Count, from a finished blind-compare run, what the two feedback edges would have had to work with.

    .venv/bin/python scripts/count_feedback_gates.py --run-id aq1
    .venv/bin/python scripts/count_feedback_gates.py --runs PATH/raw/runs.json --recheck

**No model call, no server, no network, nothing written.** It only reads `raw/runs.json`, which
`scripts/blind_compare.py run` appends to after every question. It never opens `raw/key.json`, so
it can be run before the graders have finished; the runs file names the arm of every answer, so it
is for the person who runs the comparison, not for a grader.

Two counts per arm:

* **Answers that say context is missing** - Edge B's trigger, in the form recommended for it: a
  match against the phrases below in the answer's own prose (fenced code is skipped). A phrase
  match is a heuristic, so **every match is printed, with its sentence, for a person to read**:
  the rate is a number to be checked by hand, never reported as it stands. A false hit ("the
  snippets do not contain a test, but ...") and a miss (a synonym) are both expected.
* **Answers with a HARD citation failure** - Edge A's trigger: a file that does not exist, or a
  range that is inverted or past the end of the file. Read from the verifier's report in the runs
  file, which only arms with the verifier on have. With `--recheck`, answers of the other arms are
  checked now with the same verifier against the pinned checkouts under `.codeatlas/eval-repos/`
  (read-only; the prompt's snippets are not available then, so a bare file name resolves only when
  it is unique). An identifier that is absent from a range is counted separately and never hard.

Edge B's gate, for a later decision, is read from the first count and from the matches a person
marked as real. Nothing here decides anything.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from codeatlas.services.agents.verifier_agent import HARD_REASONS, verify_answer  # noqa: E402

RUNS_ROOT = PROJECT / ".codeatlas" / "blind-compare"
CHECKOUTS = PROJECT / ".codeatlas" / "eval-repos"

_SUBJECT = r"(?:snippets?|context|code (?:shown|provided|given|above)|provided code|given code)"
_NEGATION = r"(?:do(?:es)? not|don'?t|doesn'?t|did not|cannot|can'?t|is not|isn'?t|are not|aren'?t|not)"
# Anchored to the wording the mentor is told to use ("say which part is missing"), plus the
# neighbours a model reaches for. Deliberately narrow: a loose list would call most answers missing.
PHRASES = {
    "subject-negation-verb": re.compile(
        rf"\b{_SUBJECT}\b[^.\n]{{0,60}}\b{_NEGATION}\b[^.\n]{{0,40}}\b(?:contain|include|show|provide|cover|have|mention|define)",
        re.I,
    ),
    "not-present-in": re.compile(
        r"\bnot\s+(?:present|included|shown|visible|available|provided|defined)\s+(?:in|within)\s+"
        r"(?:the\s+)?(?:given\s+|provided\s+)?(?:snippets?|context|code)",
        re.I,
    ),
    "missing-from": re.compile(
        r"\bmissing\s+(?:from|in)\s+(?:the\s+)?(?:given\s+|provided\s+)?(?:snippets?|context)", re.I
    ),
    "cannot-determine": re.compile(
        r"\b(?:cannot|can'?t|unable to)\s+(?:be\s+)?(?:determine|tell|find|see|answer|confirm|verify)\b[^.\n]{0,60}"
        r"\b(?:snippets?|provided|given|shown)\b",
        re.I,
    ),
    "not-enough": re.compile(r"\bnot\s+(?:enough|sufficient)\s+(?:context|information|code)\b", re.I),
    "no-code-found": re.compile(r"\bcould not find code in this repository\b", re.I),
}
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")


def says_context_is_missing(answer: str) -> list[dict]:
    """Every phrase match in the prose, each with its sentence. Empty when the answer does not say so."""
    prose = _FENCE.sub(" ", answer)
    found = []
    for sentence in _SENTENCE.split(prose):
        for name, pattern in PHRASES.items():
            match = pattern.search(sentence)
            if match:
                found.append({"phrase": name, "matched": match.group(0), "sentence": " ".join(sentence.split())[:300]})
    return found


def hard_and_soft(verification: dict | None) -> tuple[int, int] | None:
    """(hard failures, identifier-only failures) in a recorded report, or None when there was no report."""
    if not verification:
        return None
    hard = soft = 0
    for item in verification.get("items") or []:
        if item.get("ok", True):
            continue
        reasons = list(item.get("reasons") or [])
        if any(r in HARD_REASONS for r in reasons):
            hard += 1
        else:
            soft += 1
    return hard, soft


def recheck(row: dict, checkouts: Path) -> tuple[int, int] | None:
    """The same counts, from running the verifier now on a stored answer. None if its checkout is absent."""
    commit = (row.get("commit") or "")[:12]
    root = checkouts / f"{row.get('repo', '')}-{commit}"
    if not commit or not root.is_dir():
        return None
    report = verify_answer(row.get("answer", ""), root, ())
    hard = report.hard_failed
    return hard, report.failed - hard


def count(rows: list[dict], do_recheck: bool = False, checkouts: Path = CHECKOUTS) -> dict:
    """Per arm: answers, answers saying context is missing (with matches), and hard-failure answers."""
    arms: dict[str, dict] = defaultdict(
        lambda: {
            "answers": 0,
            "refused": 0,
            "says_missing": 0,
            "matches": [],
            "with_report": 0,
            "hard_answers": 0,
            "identifier_only_answers": 0,
            "recomputed": 0,
            "retried": 0,
        }
    )
    for row in rows:
        arm = arms[row["arm"]]
        if row.get("refused") or row.get("status", 200) != 200:
            arm["refused"] += 1
            continue
        arm["answers"] += 1
        matches = says_context_is_missing(row.get("answer", ""))
        if matches:
            arm["says_missing"] += 1
            arm["matches"].extend({"question_id": row["question_id"], **m} for m in matches)
        counts = hard_and_soft(row.get("verification"))
        if counts is not None:
            arm["with_report"] += 1
        elif do_recheck:
            counts = recheck(row, checkouts)
            if counts is not None:
                arm["recomputed"] += 1
        if counts is not None:
            arm["hard_answers"] += 1 if counts[0] else 0
            arm["identifier_only_answers"] += 1 if (counts[1] and not counts[0]) else 0
        if (row.get("feedback") or {}).get("retried"):
            arm["retried"] += 1
    return dict(arms)


def load(runs: Path) -> list[dict]:
    try:
        rows = json.loads(runs.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read {runs}: {type(exc).__name__}")
    if not isinstance(rows, list):
        raise SystemExit(f"{runs} is not a list of runs")
    return rows


def report(result: dict, out=print) -> None:
    out(
        f"{'arm':18s} {'answers':>7s} {'say missing':>11s} {'hard':>5s} {'id-only':>7s} {'checked by':>14s} {'retried':>7s}"
    )
    for name, arm in result.items():
        checked = "verifier" if arm["with_report"] else ("recheck" if arm["recomputed"] else "not checked")
        out(
            f"{name:18s} {arm['answers']:7d} {arm['says_missing']:11d} {arm['hard_answers']:5d} "
            f"{arm['identifier_only_answers']:7d} {checked:>14s} {arm['retried']:7d}"
        )
    out("\nEvery phrase match, for hand review (mark each real or false before using the count):")
    for name, arm in result.items():
        for match in arm["matches"]:
            out(f"  [{name}] {match['question_id']} ({match['phrase']}): {match['sentence']}")
    out("\n'hard' = answers with a file-missing, inverted or past-the-end citation; 'id-only' = answers whose only")
    out("failures are names absent from a range. 'not checked' arms had no verifier; use --recheck to run it now.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", help="a run folder under .codeatlas/blind-compare")
    parser.add_argument("--runs", help="a raw/runs.json path instead of --run-id")
    parser.add_argument("--recheck", action="store_true", help="run the verifier now on arms that have no report")
    parser.add_argument("--checkouts", default=str(CHECKOUTS), help="where the pinned checkouts are")
    args = parser.parse_args(argv)
    if bool(args.run_id) == bool(args.runs):
        raise SystemExit("give exactly one of --run-id and --runs")
    path = Path(args.runs) if args.runs else RUNS_ROOT / args.run_id / "raw" / "runs.json"
    rows = load(path)
    report(count(rows, args.recheck, Path(args.checkouts)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
