"""Checks the citations in a finished answer against the repository. No model call.

The mentor is told to cite `path (lines start-end)` and only snippets it was given. A model can
still name a file that does not exist, a range past the end of a file, or attribute a function to
lines that do not contain it. This reads the answer's own text and checks, per citation:

* the file exists inside the repository root (containment checked by `_safe_join`);
* the line range lies within the file;
* the identifiers the answer attributes to that range (backticked names in the same sentence)
  appear in those lines, **or** are the name of a class or function whose body contains the
  range (a method's range is correctly described as "in `Signer`" although the `class` line is
  above it). A name from another file or from a class that does not contain the range still fails.

It checks citation hygiene, **not truth**: a name that is present in the range can still be
described wrongly. A name that is absent can still be right (an import at the top of the file,
a base class on another line), which is the main false-positive risk; the sentence-level
attribution is a heuristic and says so in the UI by flagging rather than rewriting anything.

Pure and total: `verify_answer` never raises, reads only files under `root`, and the answer text
is never changed.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from codeatlas.security.paths import _safe_join
from codeatlas.services.retrieval.snippets import Snippet

# Only these extensions make a token a path; "e.g." or "3.11" are not files.
_EXTENSIONS = (
    "py|pyi|js|jsx|ts|tsx|mjs|cjs|json|md|rst|txt|toml|yaml|yml|cfg|ini|html|css|sh|c|h|cpp|hpp|go|rs|java|rb|php"
)
_PATH = rf"(?:\.{{1,2}}/|/)*\w[\w./\\-]*\.(?:{_EXTENSIONS})"
_RANGE = r"(?P<a{n}>\d+)(?:\s*[-–]\s*(?P<b{n}>\d+))?"
_CITATION = re.compile(
    rf"(?<![\w./\\-])(?P<path>{_PATH})(?![\w])"
    rf"(?:\s*\(\s*lines?\s*{_RANGE.format(n=1)}\s*\)"
    rf"|:{_RANGE.format(n=2)}"
    rf"|,?\s+lines?\s+{_RANGE.format(n=3)})?",
    re.IGNORECASE,
)
_FENCE = re.compile(r"```.*?(?:```|\Z)", re.DOTALL)
_BACKTICKED = re.compile(r"`([^`\n]+)`")
_DEFINITION = re.compile(r"^(?P<indent>[ \t]*)(?:async\s+def|def|class)\s+(?P<name>[A-Za-z_]\w*)")
_IDENT = re.compile(r"^[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*$")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\[(-])|\n+")
_EXT_TAIL = re.compile(rf"\.(?:{_EXTENSIONS})$", re.IGNORECASE)

# Names that are not attributions to a range: language words and builtins a sentence mentions in passing.
_IGNORED = frozenset(
    [
        "True",
        "False",
        "None",
        "self",
        "cls",
        "str",
        "int",
        "float",
        "bool",
        "bytes",
        "list",
        "dict",
        "set",
        "tuple",
        "object",
        "type",
        "len",
        "print",
        "return",
        "def",
        "class",
        "import",
        "from",
        "as",
        "if",
        "else",
        "for",
        "while",
        "try",
        "except",
        "raise",
        "with",
        "lambda",
        "yield",
        "async",
        "await",
        "Exception",
        "ValueError",
        "TypeError",
        "KeyError",
        "AttributeError",
        "RuntimeError",
    ]
)

MAX_CITATIONS = 50
MAX_FILE_BYTES = 5_000_000

FILE_MISSING = "file_missing"
RANGE_INVALID = "range_invalid"
RANGE_OUTSIDE_FILE = "range_outside_file"
IDENTIFIER_MISSING = "identifier_missing"

# A HARD failure says the citation points at nothing: the file is not there, or the range is
# inverted or runs past the end of the file. It does not depend on how a sentence is read. An
# identifier that is absent from a range is a heuristic and can be a false positive (an import at
# the top of the file, a base class on another line), so it is never hard.
HARD_REASONS = (FILE_MISSING, RANGE_INVALID, RANGE_OUTSIDE_FILE)


@dataclass(frozen=True)
class CitationCheck:
    citation: str
    ok: bool
    reasons: tuple[str, ...] = ()
    identifiers_checked: int = 0
    # Informational: the citation overlaps a snippet the model was shown. Never a failure.
    in_prompt: bool = True

    @property
    def hard(self) -> bool:
        """True when any reason is a hard one; an identifier-only failure is not."""
        return any(reason in HARD_REASONS for reason in self.reasons)

    def as_dict(self) -> dict:
        return {
            "citation": self.citation,
            "ok": self.ok,
            "reasons": list(self.reasons),
            "identifiers_checked": self.identifiers_checked,
            "in_prompt": self.in_prompt,
        }


@dataclass(frozen=True)
class VerificationReport:
    items: tuple[CitationCheck, ...] = ()

    @property
    def total(self) -> int:
        return len(self.items)

    @property
    def passed(self) -> int:
        return sum(1 for item in self.items if item.ok)

    @property
    def failed(self) -> int:
        return self.total - self.passed

    @property
    def identifiers_checked(self) -> int:
        return sum(item.identifiers_checked for item in self.items)

    @property
    def hard_failures(self) -> tuple[CitationCheck, ...]:
        """The citations that point at nothing, in the order the answer gave them."""
        return tuple(item for item in self.items if item.hard)

    @property
    def hard_failed(self) -> int:
        return len(self.hard_failures)

    def as_dict(self) -> dict:
        return {
            "total": self.total,
            "passed": self.passed,
            "failed": self.failed,
            "identifiers_checked": self.identifiers_checked,
            "items": [item.as_dict() for item in self.items],
        }

    def detail(self) -> str:
        """Counts only, safe for a log line and for the trace."""
        if not self.total:
            return "found no citations in the answer to check"
        return f"checked {self.total} citation(s): {self.passed} passed, {self.failed} failed"


@dataclass(frozen=True)
class _Found:
    text: str
    path: str
    start: int | None
    end: int | None
    span: tuple[int, int]


def verify_answer(answer: str, root: str | Path, snippets: Sequence[Snippet] = ()) -> VerificationReport:
    """The report for `answer`, whose citations are resolved under `root`. Never raises."""
    try:
        return _verify(answer, Path(root), list(snippets))
    except Exception:  # noqa: BLE001 - a verifier fault must never cost the visitor their answer
        return VerificationReport()


def extract_citations(answer: str) -> list[_Found]:
    """Citations in the prose, in order. Fenced code is skipped; a bare name with no folder is not one."""
    text = _FENCE.sub(lambda m: " " * len(m.group(0)), answer)
    found: list[_Found] = []
    for match in _CITATION.finditer(text):
        a = match.group("a1") or match.group("a2") or match.group("a3")
        b = match.group("b1") or match.group("b2") or match.group("b3")
        path = match.group("path").replace("\\", "/")
        if path.startswith("./"):
            path = path[2:]
        # "signer.py" alone is a mention, not a citation; a range or a folder makes it one.
        if a is None and "/" not in path:
            continue
        start = int(a) if a is not None else None
        end = int(b) if b is not None else start
        found.append(_Found(match.group(0).strip(), path, start, end, match.span()))
    return found


def _verify(answer: str, root: Path, snippets: list[Snippet]) -> VerificationReport:
    text = _FENCE.sub(lambda m: " " * len(m.group(0)), answer)
    found = extract_citations(answer)[:MAX_CITATIONS]
    lines_cache: dict[Path, list[str] | None] = {}
    groups: dict[tuple[str, int | None, int | None], list[CitationCheck]] = {}
    order: list[tuple[str, int | None, int | None]] = []

    for item in found:
        sentence_cites = [f for f in found if _same_sentence(text, item, f)]
        check = _check(item, sentence_cites, text, root, snippets, lines_cache)
        key = (item.path, item.start, item.end)
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(check)

    merged = []
    for key in order:
        checks = groups[key]
        reasons = tuple(dict.fromkeys(r for c in checks for r in c.reasons))
        merged.append(
            CitationCheck(
                citation=checks[0].citation,
                ok=not reasons,
                reasons=reasons,
                identifiers_checked=sum(c.identifiers_checked for c in checks),
                in_prompt=all(c.in_prompt for c in checks),
            )
        )
    return VerificationReport(tuple(merged))


def _check(
    item: _Found,
    sentence_cites: list[_Found],
    text: str,
    root: Path,
    snippets: list[Snippet],
    cache: dict[Path, list[str] | None],
) -> CitationCheck:
    resolved = _resolve(item.path, root, snippets)
    in_prompt = _in_prompt(item, resolved, snippets, root)
    if resolved is None:
        return CitationCheck(item.text, False, (FILE_MISSING,), 0, in_prompt)

    lines = _lines(resolved, cache)
    if lines is None:
        return CitationCheck(item.text, False, (FILE_MISSING,), 0, in_prompt)

    if item.start is not None:
        end = item.end if item.end is not None else item.start
        if item.start < 1 or end < item.start:
            return CitationCheck(item.text, False, (RANGE_INVALID,), 0, in_prompt)
        if end > len(lines):
            return CitationCheck(item.text, False, (RANGE_OUTSIDE_FILE,), 0, in_prompt)

    names = _attributed(text, item)
    if not names or item.start is None:
        return CitationCheck(item.text, True, (), 0, in_prompt)

    # Several citations in one sentence: a name may belong to any of their ranges.
    haystack = []
    enclosing: set[str] = set()
    for other in sentence_cites:
        other_path = _resolve(other.path, root, snippets)
        other_lines = _lines(other_path, cache) if other_path is not None else None
        if other_lines is None or other.start is None:
            continue
        other_end = other.end if other.end is not None else other.start
        if 1 <= other.start <= other_end <= len(other_lines):
            haystack.append("\n".join(other_lines[other.start - 1 : other_end]))
            enclosing |= _enclosing_names(other_lines, other.start, other_end)
    body = "\n".join(haystack)
    missing = [name for name in names if not _present(name, body) and name.rsplit(".", 1)[-1] not in enclosing]
    if missing:
        return CitationCheck(item.text, False, (f"{IDENTIFIER_MISSING}:{','.join(missing)}",), len(names), in_prompt)
    return CitationCheck(item.text, True, (), len(names), in_prompt)


def _resolve(path: str, root: Path, snippets: list[Snippet]) -> Path | None:
    """The file `path` names: a prompt snippet's path first, then the repository, then a unique basename."""
    for snippet in snippets:
        if snippet.path == path or snippet.path.endswith("/" + path):
            candidate = _safe_join(root, snippet.path)
            if candidate is not None and candidate.is_file():
                return candidate
    direct = _safe_join(root, path)
    if direct is not None and direct.is_file():
        return direct
    if "/" not in path:
        hits = [p for p in root.rglob(path) if p.is_file() and ".git" not in p.parts]
        if len(hits) == 1 and _safe_join(root, str(hits[0].relative_to(root))) is not None:
            return hits[0]
    return None


def _lines(path: Path | None, cache: dict[Path, list[str] | None]) -> list[str] | None:
    if path is None:
        return None
    if path not in cache:
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                cache[path] = None
            else:
                cache[path] = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            cache[path] = None
    return cache[path]


def _in_prompt(item: _Found, resolved: Path | None, snippets: list[Snippet], root: Path) -> bool:
    if not snippets:
        return True
    for snippet in snippets:
        if not (snippet.path == item.path or snippet.path.endswith("/" + item.path)):
            continue
        if item.start is None or not snippet.start_line:
            return True
        end = item.end if item.end is not None else item.start
        if item.start <= snippet.end_line and end >= snippet.start_line:
            return True
    return False


def _same_sentence(text: str, a: _Found, b: _Found) -> bool:
    return _sentence_bounds(text, a.span) == _sentence_bounds(text, b.span)


def _sentence_bounds(text: str, span: tuple[int, int]) -> tuple[int, int]:
    start = 0
    for boundary in _SENTENCE_END.finditer(text):
        if boundary.end() <= span[0]:
            start = boundary.end()
        elif boundary.start() >= span[1]:
            return start, boundary.start()
    return start, len(text)


def _attributed(text: str, item: _Found) -> list[str]:
    """Backticked names in the citation's own sentence, minus the path and words that are not code."""
    start, end = _sentence_bounds(text, item.span)
    sentence = text[start:end]
    names: list[str] = []
    for match in _BACKTICKED.finditer(sentence):
        raw = match.group(1).strip()
        raw = re.sub(r"\(.*\)$", "", raw).strip()
        if not _IDENT.match(raw) or _EXT_TAIL.search(raw):
            continue
        last = raw.rsplit(".", 1)[-1]
        if last in _IGNORED or raw in _IGNORED:
            continue
        if raw not in names:
            names.append(raw)
    return names


def _indent(line: str) -> int:
    return len(line.expandtabs()) - len(line.expandtabs().lstrip())


def _enclosing_names(lines: list[str], start: int, end: int) -> set[str]:
    """Names of the classes and functions whose bodies contain lines `start..end` (1-based).

    A definition encloses the range when it begins above it, is indented less than the range's
    first code line, and its body - every following line until one indented no deeper than the
    definition - runs at least to `end`. Indentation is the whole test, so it is right for Python
    and a harmless no-match for files that do not nest by indentation.
    """
    code = next((line for line in lines[start - 1 : end] if line.strip()), None)
    if code is None:
        return set()
    floor = _indent(code)
    names: set[str] = set()
    for number in range(start - 1, 0, -1):
        match = _DEFINITION.match(lines[number - 1])
        if match is None or _indent(lines[number - 1]) >= floor:
            continue
        depth = _indent(lines[number - 1])
        last = number
        for later in range(number + 1, len(lines) + 1):
            text = lines[later - 1]
            if text.strip() and _indent(text) <= depth:
                break
            last = later
        if last >= end:
            names.add(match.group("name"))
        floor = depth  # only a definition indented less than this one can enclose the range too
    return names


def _present(name: str, body: str) -> bool:
    last = name.rsplit(".", 1)[-1]
    return re.search(rf"(?<!\w){re.escape(last)}(?!\w)", body) is not None
