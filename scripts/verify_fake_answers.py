"""Run the citation verifier over answers written by this script, not by a model.

    .venv/bin/python scripts/verify_fake_answers.py [--limit N] [--out FILE]

No model is called and nothing is read from the environment. Every question in every question set
(`eval/questions`, the holdouts, the overview set) is searched against the small indexed
repository the prompt-identity tests use; for each snippet retrieval returns, this writes one
single-citation answer per **variant** and checks what the verifier makes of it:

* **correct citations in different formats** - the verifier should pass all of them. A miss is a
  *false positive*: a good citation flagged. Includes a method's range cited with the name of the
  class that contains it, which was a measured weakness until the verifier learned to accept the
  enclosing definition's name.
* **deliberately wrong citations** - the verifier should fail them: a file that does not exist, a
  range past the end of the file, an inverted range, a name taken from another file, the name of a
  class that does not contain the range, a range shifted off the function. A miss is a *false negative*.
* **text that is not a citation** - a bare file name, a citation inside a code fence. The verifier
  should find none.

What this can and cannot say: it measures whether the verifier does what its rules say on
citations whose truth is known by construction. It says nothing about how often a real model
writes a wrong citation, and nothing about how real prose attributes names to ranges - that is the
part a fake answer cannot reproduce, and needs a model and a hand-labelled sample.
"""

from __future__ import annotations

import argparse
import json
import keyword
import logging
import re
import sys
import tempfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from codeatlas.services.agents.verifier_agent import _IGNORED, _enclosing_names, verify_answer  # noqa: E402
from tests import overview_prompt_harness as harness  # noqa: E402

PASS, FAIL, IGNORED = "pass", "fail", "ignored"

_DEF = re.compile(r"^\s*(?:def|class)\s+([A-Za-z_]\w*)", re.MULTILINE)
_CLASS = re.compile(r"^class\s+([A-Za-z_]\w*)")
_IDENT = re.compile(r"[A-Za-z_]\w{3,}")

# name -> (what the verifier should do, one line on what the variant is)
VARIANTS: dict[str, tuple[str, str]] = {
    "correct: path (lines a-b)": (PASS, "the format the mentor's prompt asks for"),
    "correct: path:a-b": (PASS, "colon form"),
    "correct: path, lines a-b": (PASS, "comma form"),
    "correct: in backticks": (PASS, "the whole citation in backticks"),
    "correct: basename + range": (PASS, "folder left off"),
    "correct: single line": (PASS, "path (line a)"),
    "correct: enclosing class named for its method": (PASS, "the class line is above the cited range"),
    "wrong: file does not exist": (FAIL, "path replaced by one that is not in the repository"),
    "wrong: range past end of file": (FAIL, "lines 1000+ past the last line"),
    "wrong: inverted range": (FAIL, "end before start"),
    "wrong: name from another file": (FAIL, "an identifier that is not in the cited lines"),
    "wrong: name of a different class": (FAIL, "a class in the same file whose body does not hold the range"),
    "wrong: range shifted off the code": (FAIL, "same size, moved past the function"),
    "not a citation: bare file name": (IGNORED, "signer.py mentioned, no range, no folder"),
    "not a citation: inside a code fence": (IGNORED, "a citation shown as an example"),
}


def _first_name(text: str) -> str | None:
    match = _DEF.search(text)
    return match.group(1) if match else None


def _class_above(lines: list[str], start: int) -> str | None:
    for line in reversed(lines[: start - 1]):
        match = _CLASS.match(line)
        if match:
            return match.group(1)
    return None


def _other_class(lines: list[str], own_text: str, a: int, b: int, repo_classes: list[str]) -> str | None:
    """A class that neither contains the range nor appears in it: this file's first, else the repository's."""
    enclosing = _enclosing_names(lines, a, b)
    in_file = [m.group(1) for line in lines if (m := _CLASS.match(line))]
    for name in [*in_file, *repo_classes]:
        if name not in enclosing and not re.search(rf"(?<!\w){re.escape(name)}(?!\w)", own_text):
            return name
    return None


def _foreign_name(own_text: str, others: list[str]) -> str | None:
    """A name from another snippet that does not occur anywhere in this one."""
    for text in others:
        for name in _IDENT.findall(text):
            if keyword.iskeyword(name) or name in _IGNORED:
                continue
            if re.search(rf"(?<!\w){re.escape(name)}(?!\w)", own_text) is None:
                return name
    return None


def answers_for(snippet, root: Path, other_texts: list[str], repo_classes: list[str]) -> dict[str, str | None]:
    """One single-citation answer per variant for this snippet; None where the variant cannot apply."""
    path, a, b = snippet.path, snippet.start_line, snippet.end_line
    if not (a and b):
        return {name: None for name in VARIANTS}
    name = _first_name(snippet.text)
    lead = f"`{name}` is" if name else "The code is"
    file_lines = (root / path).read_text(encoding="utf-8", errors="replace").splitlines()
    n = len(file_lines)
    base = path.rsplit("/", 1)[-1]
    cls = _class_above(file_lines, a) if name and a > 1 and file_lines[a - 1].startswith((" ", "\t")) else None
    foreign = _foreign_name(snippet.text, other_texts)
    other_class = _other_class(file_lines, snippet.text, a, b, repo_classes)
    shift = b - a + 1
    shifted_ok = name is not None and b + shift <= n

    return {
        "correct: path (lines a-b)": f"{lead} defined in {path} (lines {a}-{b}).",
        "correct: path:a-b": f"{lead} defined in {path}:{a}-{b}.",
        "correct: path, lines a-b": f"{lead} defined in {path}, lines {a}-{b}.",
        "correct: in backticks": f"{lead} defined in `{path} (lines {a}-{b})`.",
        "correct: basename + range": f"{lead} defined in {base} (lines {a}-{b}).",
        # Only where the name really is on that one line; a decorator above the def would make it a wrong citation.
        "correct: single line": (
            f"{lead} defined at {path} (line {a})." if name and name in file_lines[a - 1] else None
        ),
        "correct: enclosing class named for its method": (
            f"`{cls}` is defined in {path} (lines {a}-{b})." if cls else None
        ),
        "wrong: file does not exist": f"{lead} defined in pkg/nonexistent_module.py (lines {a}-{b}).",
        "wrong: range past end of file": f"{lead} defined in {path} (lines {n + 1000}-{n + 1010}).",
        "wrong: inverted range": (f"{lead} defined in {path} (lines {b}-{a})." if b > a else None),
        "wrong: name from another file": (f"`{foreign}` is defined in {path} (lines {a}-{b})." if foreign else None),
        "wrong: name of a different class": (
            f"`{other_class}` is defined in {path} (lines {a}-{b})." if other_class else None
        ),
        "wrong: range shifted off the code": (
            f"{lead} defined in {path} (lines {a + shift}-{b + shift})." if shifted_ok else None
        ),
        "not a citation: bare file name": f"{lead} somewhere in {base} and nothing more precise.",
        "not a citation: inside a code fence": f"For example:\n```\n{path} (lines {a}-{b})\n```\nThat is the format.",
    }


def evaluate(root: Path, answers, questions: list[tuple[str, str]]) -> dict:
    repo_classes = sorted(
        {
            m.group(1)
            for f in root.rglob("*.py")
            for line in f.read_text("utf-8").splitlines()
            if (m := _CLASS.match(line))
        }
    )
    counts = {v: {"n": 0, "extracted": 0, "as_expected": 0} for v in VARIANTS}
    snippets_seen = 0
    for _key, question in questions:
        snippets = answers.locate(repo_id=harness.REPO, question=question, top_k=5).snippets
        for snippet in snippets:
            snippets_seen += 1
            others = [s.text for s in snippets if s is not snippet]
            for variant, text in answers_for(snippet, root, others, repo_classes).items():
                if text is None:
                    continue
                expected = VARIANTS[variant][0]
                report = verify_answer(text, root, [snippet])
                row = counts[variant]
                row["n"] += 1
                if expected == IGNORED:
                    row["as_expected"] += report.total == 0
                    row["extracted"] += report.total == 0
                    continue
                if report.total != 1:
                    continue
                row["extracted"] += 1
                row["as_expected"] += report.passed == 1 if expected == PASS else report.failed == 1
    return {"questions": len(questions), "snippets": snippets_seen, "variants": counts}


def rate(row: dict) -> float:
    return round(row["as_expected"] / row["n"], 4) if row["n"] else 0.0


def table(result: dict) -> str:
    lines = [
        f"questions {result['questions']}, snippets {result['snippets']}",
        f"{'variant':<50}{'expect':<8}{'n':>6}{'found':>7}{'as expected':>13}",
    ]
    for variant, row in result["variants"].items():
        lines.append(
            f"{variant:<50}{VARIANTS[variant][0]:<8}{row['n']:>6}{row['extracted']:>7}"
            f"{row['as_expected']:>7} ({rate(row) * 100:5.1f}%)"
        )
    return "\n".join(lines)


def run(limit: int | None = None) -> dict:
    with tempfile.TemporaryDirectory(prefix="verify-fake-") as folder:
        root, answers = harness.build_repository(Path(folder))
        questions = harness.all_questions()
        if limit:
            questions = questions[:limit]
        result = evaluate(root, answers, questions)
    result["variant_notes"] = {name: {"expect": e, "what": w} for name, (e, w) in VARIANTS.items()}
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--limit", type=int, default=None, help="only the first N questions")
    parser.add_argument("--out", type=Path, default=None, help="write the result as JSON")
    args = parser.parse_args()
    logging.disable(logging.INFO)
    result = run(args.limit)
    print(table(result))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
