"""Ask the same questions under several server settings, then score the answers blind.

Two modes, and a person in between:

    python scripts/blind_compare.py run --repo itsdangerous --limit 5
    # ... read sheet.md, fill in sheet.csv ...
    python scripts/blind_compare.py score --run-id default

**Why blind.** Every automatic check in this repository is weak on purpose -- `answer_smoke`
asks whether the expected file is cited and whether one hand-written word appears, and says
so loudly. Nothing measures whether an explanation is correct, because nothing here can. A
person can, but a person who knows which arm wrote which answer is not measuring the answer.
So the arms' answers are shuffled per question into A, B and C, the key is written to a
different folder, and the sheet to be filled in contains no arm name anywhere.

**An arm is a set of environment overrides** -- the same variables a server would be started
with. Only these are accepted: `CODEATLAS_CHAT_MODE`, `CODEATLAS_REASONING_EFFORT`,
`CODEATLAS_CITATION_VERIFIER` and the three feedback-edge settings, because an override that is not applied is worse than one that
is rejected: the run would compare two identical arms and report a dead heat. **Each arm is
its own server**: a separate `uvicorn` process on 127.0.0.1 started with that arm's full
effective configuration and with its own index and state directory under
`servers/<arm>/`, so nothing one arm does (an index, a cache, a model client) can reach
another. Two arms whose effective configurations are identical are refused. The servers
index the PINNED commits (the same ones `structural_eval` uses), never the host's HEAD.

**Spending is bounded the same way the probe bounds it.** The cap is checked inside
`budget_guard`, imported from `chat_latency_probe` rather than written again, so it carries
the reservation: the run stops while there is still room for the next question rather than
discovering the cost after paying it. The pacer keeps a trailing minute under the provider's
allowance. **Any 429 ends the run cleanly** -- the app's own rate limiter answering with a
status, or the provider's refusal arriving as the sentence the app shows a visitor.

**Everything is written under `.codeatlas/`, which is gitignored, and nowhere else.** A path
outside it is refused rather than written. The answers are a model's prose and have no
business in the repository. Nothing reads a credential: the key is checked for by name only
and never printed, and no value from the environment reaches a file or a log line here.

**It is resumable, and resuming is the default.** The run folder is keyed by `--run-id`, every
finished run is appended to `raw/runs.json` **after every single question**, and a second
invocation with the same id skips what is already answered. A different id starts fresh.

Layout of a run, under `.codeatlas/blind-compare/<run-id>/`:

    raw/runs.json     every answer, with its arm, its cited files, timings, verifier result
    raw/key.json      which arm each of A, B, C is, per question; the verifier's result per answer
    servers/<arm>/    that arm's index, state and clones; nothing shared between arms
    sheet/sheet.md    the answers to read, under their labels, no arm named
    sheet/sheet.csv   the grid to fill in: correctness, cited_support, invented, note
    summary*.json     written by `score`, after a sheet is filled in

Each grader scores a COPY of sheet.csv (`score --sheet PATH`), alone; `compare` then reports
whether two graders' per-arm directions agree. `run` never overwrites a sheet that has
scores in it.

This spends real money and needs a model key in the project's .env.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

from codeatlas.observability import token_ledger  # noqa: E402
from codeatlas.services.agents.verifier_agent import HARD_REASONS  # noqa: E402
from codeatlas.services.llm.quota import MESSAGES  # noqa: E402
from codeatlas.services.qa.grounded_chat import GROUNDED, LEGACY  # noqa: E402
from scripts.answer_smoke import QUESTIONS, REPOS  # noqa: E402
from scripts.chat_latency_probe import ERROR_PREFIX, Pacer, budget_guard  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# Everything this script writes lives under here. Nothing else may be written at all.
WRITES_UNDER = PROJECT / ".codeatlas"
RUNS_ROOT = WRITES_UNDER / "blind-compare"

# The settings an arm may override, and the config field each one sets. These are exactly the
# variables `load_config` reads, so an arm describes a server someone could really start.
# Anything else is refused: an override that silently did nothing would make two arms
# identical and the comparison would report a tie it had not measured.
ARM_SETTINGS = {
    "CODEATLAS_CHAT_MODE": "chat_mode",
    "CODEATLAS_REASONING_EFFORT": "llm_reasoning_effort",
    "CODEATLAS_CITATION_VERIFIER": "citation_verifier",
    "CODEATLAS_FEEDBACK_EDGES": "feedback_edges",
    "CODEATLAS_FEEDBACK_EDGE_VERIFIER": "feedback_edge_verifier",
    "CODEATLAS_FEEDBACK_EDGE_RETRIEVAL": "feedback_edge_retrieval",
}

# What each feedback setting reads as when an arm says nothing: the defaults `load_config` has.
FEEDBACK_DEFAULTS = {
    "CODEATLAS_FEEDBACK_EDGES": "off",
    "CODEATLAS_FEEDBACK_EDGE_VERIFIER": "on",
    "CODEATLAS_FEEDBACK_EDGE_RETRIEVAL": "on",
}

# The commits every question is asked at. Read from `structural_eval` so there is one list.
PINS = {
    "itsdangerous": ("https://github.com/pallets/itsdangerous", "672971d66a2ef9f85151e53283113f33d642dabd"),
    "flask": ("https://github.com/pallets/flask", "d73fa1cdcbd8b1465c151db8924ba58b1dd14e35"),
}
CHECKOUTS = WRITES_UNDER / "eval-repos"
SHA = re.compile(r"[0-9a-f]{12,40}")

# The answer-quality arms, fixed in docs/RESULTS.md before any model ran. The fourth differs from
# agents-verifier in exactly one setting, the master feedback switch, so a difference between those
# two is the edge and nothing else.
ANSWER_QUALITY_ARMS: dict[str, dict[str, str]] = {
    "default": {"CODEATLAS_CHAT_MODE": LEGACY},
    "agents": {"CODEATLAS_CHAT_MODE": "agents"},
    "agents-verifier": {"CODEATLAS_CHAT_MODE": "agents", "CODEATLAS_CITATION_VERIFIER": "on"},
    "agents-edges": {
        "CODEATLAS_CHAT_MODE": "agents",
        "CODEATLAS_CITATION_VERIFIER": "on",
        "CODEATLAS_FEEDBACK_EDGES": "on",
    },
}

DEFAULT_ARMS: dict[str, dict[str, str]] = {
    "legacy": {"CODEATLAS_CHAT_MODE": LEGACY},
    "grounded": {"CODEATLAS_CHAT_MODE": GROUNDED},
    "grounded-low": {"CODEATLAS_CHAT_MODE": GROUNDED, "CODEATLAS_REASONING_EFFORT": "low"},
}

# Labels the answers are masked behind, in order. Three arms gives A, B, C.
LABELS = "ABCDEFGH"

DEFAULT_SEED = 1315

# The columns the person fills in. `note` is free text; the other two are 0, 1 or 2.
SCORE_COLUMNS = ("correctness", "cited_support")
# 0 or 1: does the answer name any file, function or dependency that does not exist?
INVENTED_COLUMN = "invented"
SHEET_COLUMNS = ("question_id", "question", "label", "cited_files", *SCORE_COLUMNS, INVENTED_COLUMN, "note")

SCORE_GUIDE = {
    "correctness": "0 wrong or invented, 1 partly right or misses a main point, 2 right and covers the main points",
    "cited_support": "0 the cited files do not support it, 1 partly, 2 they do",
    "invented": "1 if the answer names any file, function or dependency that does not exist, else 0",
}

# What a question is assumed to cost before anything has been measured. Only the reserve and
# the pacer use it, and the pacer replaces it with the worst question seen so far.
FIRST_ESTIMATE = 5_000


# ---------- where things are written ----------


@dataclass(frozen=True)
class Paths:
    root: Path

    @property
    def runs(self) -> Path:
        return self.root / "raw" / "runs.json"

    @property
    def key(self) -> Path:
        return self.root / "raw" / "key.json"

    @property
    def sheet_md(self) -> Path:
        return self.root / "sheet" / "sheet.md"

    @property
    def sheet_csv(self) -> Path:
        return self.root / "sheet" / "sheet.csv"

    @property
    def summary(self) -> Path:
        return self.root / "summary.json"

    def prepare(self) -> None:
        for path in (self.runs, self.key, self.sheet_md, self.sheet_csv, self.summary):
            path.parent.mkdir(parents=True, exist_ok=True)


def inside_writable_root(path: Path, root: Path | None = None) -> Path:
    """The resolved path, or a refusal. Nothing outside `.codeatlas/` is ever written.

    Checked on the resolved path, so `--run-id ../../somewhere` is caught rather than being
    taken literally: the answers are a model's prose and the run folder is scratch, and
    neither has any business anywhere else in the working tree.
    """
    resolved = Path(path).resolve()
    root = Path(WRITES_UNDER if root is None else root).resolve()
    if resolved != root and root not in resolved.parents:
        raise SystemExit(f"blind_compare writes only under {root}; refusing {resolved}")
    return resolved


def paths_for(run_id: str) -> Paths:
    return Paths(inside_writable_root(RUNS_ROOT / run_id))


# ---------- arms ----------


def parse_arm(text: str) -> tuple[str, dict[str, str]]:
    """`name=VAR=value[,VAR=value]` into (name, overrides). Unknown variables are refused."""
    name, sep, rest = text.partition("=")
    if not sep or not name.strip():
        raise SystemExit(f"an arm looks like name=VAR=value[,VAR=value]; got {text!r}")
    overrides: dict[str, str] = {}
    for pair in rest.split(","):
        var, has, value = pair.partition("=")
        var = var.strip()
        if not has or not var:
            raise SystemExit(f"an arm looks like name=VAR=value[,VAR=value]; got {text!r}")
        if var not in ARM_SETTINGS:
            raise SystemExit(f"{var} is not an arm setting; choose from {', '.join(sorted(ARM_SETTINGS))}")
        overrides[var] = value.strip()
    if not overrides:
        raise SystemExit(f"arm {name!r} overrides nothing")
    return name.strip(), overrides


def config_for(base, overrides: dict[str, str]):
    """`base` with this arm's overrides applied, validated as `load_config` validates them."""
    from codeatlas.services.qa.grounded_chat import validate_chat_mode
    from codeatlas.utils.config import validate_citation_verifier, validate_feedback_edges, validate_reasoning_effort

    fields = {}
    for var, value in overrides.items():
        setting = ARM_SETTINGS[var]
        try:
            if setting == "chat_mode":
                fields[setting] = validate_chat_mode(value)
            elif setting == "citation_verifier":
                fields[setting] = validate_citation_verifier(value)
            elif var in FEEDBACK_DEFAULTS:
                fields[setting] = validate_feedback_edges(value, var, FEEDBACK_DEFAULTS[var])
            else:
                # Empty means the arm leaves the setting unset, which is not the same as any
                # of its values: unset sends the parameter not at all.
                fields[setting] = validate_reasoning_effort(value) if value else None
        except ValueError as exc:
            raise SystemExit(str(exc))
    return replace(base, **fields)


def server_key(config) -> tuple:
    """Everything server-side an arm sets, resolved. Two arms with equal keys are the same server.

    Keyed on the whole effective configuration and not on the chat mode alone: the verifier
    and the reasoning effort are read by the server too, so two arms that differ only in one of
    them are two servers, and two arms that differ in none are one arm said twice.
    """
    return tuple(getattr(config, setting) for setting in sorted(set(ARM_SETTINGS.values())))


def refuse_identical_arms(configs: dict) -> None:
    seen: dict[tuple, str] = {}
    for name, config in configs.items():
        key = server_key(config)
        if key in seen:
            raise SystemExit(
                f"arms {seen[key]!r} and {name!r} have the same effective configuration; "
                "they would give identical answers and the comparison would report a tie it had not measured"
            )
        seen[key] = name


def describe_arm(overrides: dict[str, str]) -> str:
    """An arm's settings as a server would be started with them. No value is a secret."""
    return " ".join(f"{var}={value}" for var, value in sorted(overrides.items()))


# ---------- the seeded mask ----------


def labels_for(question_id: str, arms: list[str], seed: int) -> dict[str, str]:
    """Which arm each of A, B, C is, for this question. Seeded, so two runs agree.

    The seed is mixed with the question id, so one question's order says nothing about the
    next one's -- a grader who worked out that A was the same arm every time would not be
    blind any more. The digest is taken with hashlib rather than by seeding `Random` with a
    string, so the order does not depend on how a Python version happens to hash one.
    """
    digest = hashlib.sha256(f"{seed}:{question_id}".encode()).digest()
    shuffled = list(arms)
    random.Random(int.from_bytes(digest[:8], "big")).shuffle(shuffled)
    return {LABELS[i]: arm for i, arm in enumerate(shuffled)}


def key_for(question_ids: list[str], arms: list[str], seed: int) -> dict:
    return {
        "seed": seed,
        "arms": list(arms),
        "labels": {question_id: labels_for(question_id, arms, seed) for question_id in question_ids},
    }


# ---------- asking ----------


@dataclass
class Asked:
    answer: str = ""
    citations: list[str] = field(default_factory=list)
    agents_used: list[str] = field(default_factory=list)
    timings_ms: dict = field(default_factory=dict)
    first_token_seconds: float | None = None
    total_seconds: float = 0.0
    status: int = 200
    refused: str = ""
    # The citation verifier's report from the `done` event, or None when the server sent none.
    verification: dict | None = None
    # Model calls the server says this answer cost, and the feedback edge's record; None when absent.
    model_calls: int | None = None
    feedback: dict | None = None


def cited_files(citations: list[str]) -> list[str]:
    """Just the paths, the way `answer_smoke.judge` reads them out of a citation line."""
    files = {c.split(" (")[0].split(" | ")[0].strip().replace("\\", "/") for c in citations}
    return sorted(f for f in files if f)


def refusal_in(answer: str, status: int) -> str:
    """The refusal this question hit, as a short label, or "" when it was answered.

    A 429 reaches this script two ways and both end the run: the app's own rate limiter
    answers with the status, and the provider's refusal arrives as a 200 whose body is the
    sentence the app shows a visitor instead of an exception.
    """
    if status != 200:
        return f"http {status}"
    for kind, message in MESSAGES.items():
        if answer.startswith(message):
            return kind
    if answer.startswith(ERROR_PREFIX):
        return "model error"
    return ""


def ask(client, repo_id: str, question: str, session_id: str | None = None) -> Asked:
    """One streamed question over a real socket, timing the first token a visitor would see."""
    payload = {"question": question, "repo_id": repo_id, "session_id": session_id or uuid.uuid4().hex}
    started = time.perf_counter()
    parts: list[str] = []
    done: dict = {}
    first_token: float | None = None

    with client.stream("POST", "/ask/stream", json=payload) as response:
        if response.status_code != 200:
            response.read()
            return Asked(
                status=response.status_code,
                total_seconds=time.perf_counter() - started,
                refused=refusal_in("", response.status_code),
            )
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            event = json.loads(line[6:])
            kind = event.get("type")
            if kind == "token":
                if first_token is None:
                    first_token = time.perf_counter() - started
                parts.append(str(event.get("content", "")))
            elif kind in ("done", "error"):
                done = event

    answer = "".join(parts) if done.get("type") != "error" else ""
    asked = Asked(
        answer=answer,
        citations=list(done.get("citations") or []),
        agents_used=list(done.get("agents_used") or []),
        timings_ms=dict(done.get("timings_ms") or {}),
        verification=done.get("verification") if isinstance(done.get("verification"), dict) else None,
        model_calls=done.get("model_calls") if isinstance(done.get("model_calls"), int) else None,
        feedback=done.get("feedback") if isinstance(done.get("feedback"), dict) else None,
        first_token_seconds=first_token,
        total_seconds=time.perf_counter() - started,
    )
    asked.refused = "stream error" if done.get("type") == "error" else refusal_in(answer, 200)
    return asked


def verifier_result(verification: dict | None) -> dict | None:
    """The verifier's result for one answer, reduced to what the key records, or None.

    Checked, passed, failed, and WHICH citations failed. It goes in the key and never on the
    sheet: a grader who saw that a citation had been flagged would not be judging the answer.
    """
    if not verification:
        return None
    items = verification.get("items") or []
    return {
        "checked": int(verification.get("total", len(items))),
        "passed": int(verification.get("passed", 0)),
        "failed": int(verification.get("failed", 0)),
        "failed_citations": [
            {"citation": item.get("citation", ""), "reasons": list(item.get("reasons") or [])}
            for item in items
            if not item.get("ok", True)
        ],
    }


# ---------- the run ----------


def key_of(row: dict) -> tuple[str, str]:
    return (row["question_id"], row["arm"])


def load_runs(path: Path) -> list[dict]:
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return rows if isinstance(rows, list) else []


def finished(rows: list[dict]) -> set[tuple[str, str]]:
    """What need not be asked again. A refused run is not finished work: it is redone."""
    return {key_of(row) for row in rows if not row.get("refused")}


def write_runs(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def collect(
    clients: dict,
    repo_id: str | Callable[[str, str], str],
    items: list[dict],
    arms: list[str],
    paths: Paths,
    token_cap: int,
    ledger: Path | None = None,
    prepare=lambda arm: None,
    tpm_limit: int = 8_000,
    seed: int = DEFAULT_SEED,
    report=print,
) -> tuple[list[dict], str]:
    """Ask every unanswered (question, arm), writing after each one. Returns (rows, why it stopped).

    `repo_id` is one id for everything, or a function (arm, repo) -> id: every arm is its own
    server and indexed the repositories itself, so the same repository has a different id under
    each, and one run may span several repositories.

    Interleaved by question rather than run arm by arm, so a run the cap cuts short leaves a
    question either answered under every arm or under none. Half an arm compares nothing.
    """
    # A refused run is not finished work -- it measured the provider's mood -- so it is
    # dropped and done again rather than being carried forward and scored.
    rows = [row for row in load_runs(paths.runs) if not row.get("refused")]
    already = finished(rows)
    baseline = token_ledger.spent_today(path=ledger).total
    pacer = Pacer(limit=tpm_limit, first_estimate=FIRST_ESTIMATE)
    stopped = ""

    plan = [(item, arm) for item in items for arm in arms if (item["question_id"], arm) not in already]
    report(f"{len(plan)} run(s) to do of {len(items) * len(arms)}; {len(already)} already answered")

    for index, (item, arm) in enumerate(plan):
        # The worst question so far, which is the only estimate that cannot be optimistic
        # about what has already happened. The cap holds on the way out because of it.
        reserve = pacer.estimate()
        may_continue, spent, left = budget_guard(token_cap, baseline, ledger, reserve)
        if not may_continue:
            stopped = (
                f"token cap: this run has spent {spent} of {token_cap}, leaving {left}, and the "
                f"next question is expected to cost about {reserve}"
            )
            break
        # Nothing to pace against before the first question of this invocation; after it,
        # the window has to have room for one as expensive as the worst so far.
        if index:
            pacer.wait()

        prepare(arm)
        before = token_ledger.spent_today(path=ledger).total
        rid = repo_id(arm, item["repo"]) if callable(repo_id) else repo_id
        asked = ask(clients[arm], rid, item["question"])
        after = token_ledger.spent_today(path=ledger).total
        pacer.record(after - before)

        label = labels_for(item["question_id"], arms, seed)
        rows.append(
            {
                "question_id": item["question_id"],
                "repo": item["repo"],
                "question": item["question"],
                "arm": arm,
                "label": next(letter for letter, name in label.items() if name == arm),
                "answer": asked.answer,
                "cited_files": cited_files(asked.citations),
                "citations": asked.citations,
                "agents_used": asked.agents_used,
                "timings_ms": asked.timings_ms,
                "commit": item.get("commit", ""),
                "verification": asked.verification,
                "model_calls": asked.model_calls,
                "feedback": asked.feedback,
                "first_token_seconds": round(asked.first_token_seconds, 3)
                if asked.first_token_seconds is not None
                else None,
                "total_seconds": round(asked.total_seconds, 3),
                "tokens": after - before,
                "status": asked.status,
                "refused": asked.refused,
                "asked_at": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
        # After every single run, so a run stopped by the cap, by a 429 or from outside keeps
        # everything it has already paid for.
        write_runs(paths.runs, rows)
        report(
            f"{item['question_id']:16s} {arm:16s} {asked.total_seconds:5.1f}s "
            f"{len(asked.answer):5d} chars {after - before:5d} tokens"
            + (f"  REFUSED: {asked.refused}" if asked.refused else "")
        )
        # Any refusal ends the run, which covers every way a 429 can arrive: the app's own
        # limiter answers with the status, and the provider's reaches here as the sentence the
        # app shows a visitor rather than as an exception. Carrying on would spend the cap on
        # questions the provider is going to refuse too.
        if asked.refused:
            stopped = f"refused on {item['question_id']} under {arm}: {asked.refused}"
            break

    return rows, stopped


# ---------- the sheet ----------


def answered(rows: list[dict]) -> list[dict]:
    return [row for row in rows if not row.get("refused")]


def complete_questions(rows: list[dict], arms: list[str]) -> list[str]:
    """Question ids every arm answered, in the order they were first asked.

    A question one arm answered and another did not would put an unanswered label on the
    sheet, and an arm scored on questions the others never saw.
    """
    seen: list[str] = []
    done: dict[str, set[str]] = {}
    for row in answered(rows):
        if row["question_id"] not in seen:
            seen.append(row["question_id"])
        done.setdefault(row["question_id"], set()).add(row["arm"])
    return [q for q in seen if done[q] >= set(arms)]


def sheet_rows(rows: list[dict], arms: list[str], seed: int) -> list[dict]:
    """One row per question and label, in label order, with no arm named anywhere."""
    by_key = {key_of(row): row for row in answered(rows)}
    out = []
    for question_id in complete_questions(rows, arms):
        labels = labels_for(question_id, arms, seed)
        for label in sorted(labels):
            run = by_key[(question_id, labels[label])]
            out.append(
                {
                    "question_id": question_id,
                    "question": run["question"],
                    "label": label,
                    "cited_files": "; ".join(run["cited_files"]),
                    **{column: "" for column in (*SCORE_COLUMNS, INVENTED_COLUMN)},
                    "note": "",
                }
            )
    return out


def write_sheet_csv(path: Path, sheet: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SHEET_COLUMNS))
        writer.writeheader()
        writer.writerows(sheet)


def write_sheet_md(
    path: Path, rows: list[dict], arms: list[str], seed: int, references: dict[str, dict] | None = None
) -> None:
    """The answers to read while scoring. Labels only -- no arm name appears in this file.

    `references` maps a question id to what a correct answer must contain, written before any
    model answered. It names no arm either.
    """
    references = references or {}
    by_key = {key_of(row): row for row in answered(rows)}
    parts = [
        "# Blind comparison\n\n",
        "Read each answer and fill in `sheet.csv`. Score two things per answer:\n\n",
        f"- **correctness** -- {SCORE_GUIDE['correctness']}\n",
        f"- **cited_support** -- {SCORE_GUIDE['cited_support']}\n",
        f"- **invented** -- {SCORE_GUIDE['invented']}\n\n",
        "The letters mean a different thing for each question, and nothing in this file or in\n",
        "`sheet.csv` says which setting wrote which answer.\n\n",
    ]
    for question_id in complete_questions(rows, arms):
        labels = labels_for(question_id, arms, seed)
        first = by_key[(question_id, labels["A"])]
        parts.append(f"## {question_id}\n\n**{first['question']}**\n\n")
        reference = references.get(question_id) or {}
        if reference.get("reference"):
            parts.append(f"Reference (what a correct answer must contain): {reference['reference']}\n\n")
        if reference.get("wrong_answer_facts"):
            parts.append("A wrong answer would get these wrong:\n\n")
            parts.extend(f"- {fact}\n" for fact in reference["wrong_answer_facts"])
            parts.append("\n")
        for label in sorted(labels):
            run = by_key[(question_id, labels[label])]
            files = "\n".join(f"- `{name}`" for name in run["cited_files"]) or "- (nothing cited)"
            parts.append(f"### {question_id} / {label}\n\nCited files:\n\n{files}\n\n")
            parts.append((run["answer"] or "(no answer)") + "\n\n")
        parts.append("---\n\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(parts), encoding="utf-8")


def write_key(
    path: Path,
    rows: list[dict],
    arms: list[str],
    seed: int,
    arm_settings: dict | None = None,
    repos: dict | None = None,
) -> None:
    """The key: arm per label, the arms' settings, the commits, and the verifier's results.

    The verifier's per-answer result lives here and nowhere on the sheet.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    complete = complete_questions(rows, arms)
    payload = key_for(complete, arms, seed)
    if arm_settings is not None:
        payload["arm_settings"] = arm_settings
    if repos is not None:
        payload["repos"] = repos
    verifier: dict[str, dict] = {}
    for row in answered(rows):
        result = verifier_result(row.get("verification"))
        if result is not None and row["question_id"] in complete:
            verifier.setdefault(row["question_id"], {})[row["arm"]] = result
    payload["verifier"] = verifier
    feedback: dict[str, dict] = {}
    for row in answered(rows):
        if row.get("feedback") and row["question_id"] in complete:
            feedback.setdefault(row["question_id"], {})[row["arm"]] = row["feedback"]
    payload["feedback"] = feedback
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------- scoring ----------


def read_sheet(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sheet_has_scores(path: Path, columns: tuple[str, ...] = (*SCORE_COLUMNS, INVENTED_COLUMN, "note")) -> bool:
    """True when this sheet has anything a person typed in it: a score, the flag or a note."""
    if not path.exists():
        return False
    try:
        rows = read_sheet(path)
    except (OSError, ValueError, csv.Error):
        return True  # unreadable is not empty; leave it alone
    return any((row.get(column) or "").strip() for row in rows for column in columns)


def parse_score(value: str, where: str, column: str, top: int = 2) -> int | None:
    text = (value or "").strip()
    if not text:
        return None
    allowed = "0, 1 or 2" if top == 2 else "0 or 1"
    try:
        score = int(text)
    except ValueError:
        raise SystemExit(f"{where}: {column} is {text!r}; it must be {allowed}")
    if score not in range(top + 1):
        raise SystemExit(f"{where}: {column} is {score}; it must be {allowed}")
    return score


def unmask(sheet: list[dict], key: dict) -> list[dict]:
    """The filled sheet with each row's arm put back, and its scores read as numbers."""
    labels = key["labels"]
    out = []
    for row in sheet:
        question_id, label = row["question_id"], row["label"]
        if question_id not in labels or label not in labels[question_id]:
            raise SystemExit(f"{question_id}/{label} is not in the key; the sheet and the key disagree")
        where = f"{question_id}/{label}"
        scores = {column: parse_score(row.get(column, ""), where, column) for column in SCORE_COLUMNS}
        out.append(
            {
                "question_id": question_id,
                "arm": labels[question_id][label],
                "label": label,
                "note": (row.get("note") or "").strip(),
                **scores,
                INVENTED_COLUMN: parse_score(row.get(INVENTED_COLUMN, ""), where, INVENTED_COLUMN, top=1),
            }
        )
    return out


def _mean(values: list[int]) -> float | None:
    return round(sum(values) / len(values), 2) if values else None


def summarise(scored: list[dict], arms: list[str]) -> dict:
    """Per-arm averages, invented counts and wins, over the questions scored under every arm.

    A question is won by the arm with the highest total of the two scores; a draw at the top
    is a tie and is counted as one, not shared out. Only questions with every arm scored are
    counted at all, so no arm is credited for a question the others were not judged on.
    `invented` is the number of answers the grader flagged; answers whose flag was left blank
    are counted separately as `invented_blank`, never as zero.
    """
    complete = [
        question_id
        for question_id in dict.fromkeys(row["question_id"] for row in scored)
        if {row["arm"] for row in scored if row["question_id"] == question_id and _is_scored(row)} >= set(arms)
    ]
    usable = [row for row in scored if row["question_id"] in complete and _is_scored(row)]

    per_arm = {}
    for arm in arms:
        mine = [row for row in usable if row["arm"] == arm]
        flags = [row.get(INVENTED_COLUMN) for row in mine]
        per_arm[arm] = {
            "questions": len(mine),
            **{f"{column}_mean": _mean([row[column] for row in mine]) for column in SCORE_COLUMNS},
            "total_mean": _mean([sum(row[column] for column in SCORE_COLUMNS) for row in mine]),
            "invented": sum(flag for flag in flags if flag),
            "invented_blank": sum(1 for flag in flags if flag is None),
            "wins": 0,
        }

    ties = 0
    for question_id in complete:
        totals = {
            row["arm"]: sum(row[column] for column in SCORE_COLUMNS)
            for row in usable
            if row["question_id"] == question_id
        }
        best = max(totals.values())
        winners = [arm for arm, total in totals.items() if total == best]
        if len(winners) == 1:
            per_arm[winners[0]]["wins"] += 1
        else:
            ties += 1

    return {
        "arms": list(arms),
        "questions_scored": len(complete),
        "ties": ties,
        "per_arm": per_arm,
        "skipped": sorted({row["question_id"] for row in scored} - set(complete)),
    }


def _is_scored(row: dict) -> bool:
    return all(row[column] is not None for column in SCORE_COLUMNS)


# The rule recorded in docs/RESULTS.md before any model ran. Changing it afterwards is not allowed.
DIRECTION_THRESHOLD = 0.25


def direction(difference: float | None, threshold: float = DIRECTION_THRESHOLD) -> str:
    """ "better", "worse" or "none" for a mean-correctness difference against the baseline."""
    if difference is None:
        return "none"
    if difference >= threshold:
        return "better"
    if difference <= -threshold:
        return "worse"
    return "none"


def compare_graders(summaries: list[dict], baseline: str, threshold: float = DIRECTION_THRESHOLD) -> dict:
    """Whether the graders' per-arm directions agree, and the verdict the recorded rule gives.

    Each grader's summary gives each arm's mean correctness; an arm's direction is its mean minus
    the baseline's, read against the threshold. The pooled difference is the plain average of the
    graders' differences. An arm is reported better only if the pooled difference reaches the
    threshold, its invented count (summed over graders) does not rise against the baseline, and
    every grader's own direction is also "better"; worse if the pooled difference is lower by the
    threshold; otherwise no detectable difference.
    """
    arms = summaries[0]["arms"]
    if any(summary["arms"] != arms for summary in summaries):
        raise SystemExit("the sheets were scored against different arms; compare sheets from one run")
    if baseline not in arms:
        raise SystemExit(f"baseline {baseline!r} is not one of the arms: {', '.join(arms)}")
    out: dict[str, dict] = {}
    for arm in arms:
        if arm == baseline:
            continue
        per_grader = []
        for summary in summaries:
            mine = summary["per_arm"][arm]["correctness_mean"]
            base = summary["per_arm"][baseline]["correctness_mean"]
            diff = None if mine is None or base is None else round(mine - base, 2)
            per_grader.append({"difference": diff, "direction": direction(diff, threshold)})
        diffs = [g["difference"] for g in per_grader if g["difference"] is not None]
        pooled = round(sum(diffs) / len(diffs), 2) if len(diffs) == len(per_grader) and diffs else None
        invented = sum(summary["per_arm"][arm]["invented"] for summary in summaries)
        invented_base = sum(summary["per_arm"][baseline]["invented"] for summary in summaries)
        directions = [g["direction"] for g in per_grader]
        agree = len(set(directions)) == 1
        pooled_direction = direction(pooled, threshold)
        if pooled_direction == "better" and invented <= invented_base and agree and directions[0] == "better":
            verdict = "better"
        elif pooled_direction == "worse":
            verdict = "worse"
        else:
            verdict = "no detectable difference"
        out[arm] = {
            "per_grader": per_grader,
            "pooled_difference": pooled,
            "graders_agree": agree,
            "invented": invented,
            "invented_baseline": invented_base,
            "verdict": verdict,
        }
    return {"baseline": baseline, "threshold": threshold, "arms": out}


def sample_size_note(n: int, graders: int = 1) -> str:
    """Said plainly, every time, because the table looks more decisive than it is."""
    who = "one person" if graders == 1 else f"{graders} people"
    return (
        f"{n} question(s) scored by {who}. A sample this size cannot separate small "
        "differences between arms: a gap of a few tenths of a point, or one or two wins, is "
        "what the same arms would produce twice in a row by chance. Treat anything short of a "
        "clear, repeated gap as no result, and read the notes rather than the averages."
    )


def print_summary(summary: dict, report=print) -> None:
    columns = " ".join(f"{column + '_mean':>18}" for column in SCORE_COLUMNS)
    report(f"\n{'arm':<18}{'n':>4}{columns}{'total_mean':>12}{'invented':>10}{'wins':>6}")
    for arm in summary["arms"]:
        stats = summary["per_arm"][arm]
        cells = " ".join(f"{_or_dash(stats[f'{column}_mean']):>18}" for column in SCORE_COLUMNS)
        report(
            f"{arm:<18}{stats['questions']:>4}{cells}{_or_dash(stats['total_mean']):>12}"
            f"{stats['invented']:>10}{stats['wins']:>6}"
        )
    blank = sum(stats["invented_blank"] for stats in summary["per_arm"].values())
    if blank:
        report(f"\nWARNING: {blank} answer(s) have no 'invented' value; they are not counted as 0")
    report(f"\nties (no single highest total): {summary['ties']}")
    if summary["skipped"]:
        report(f"not scored under every arm, so left out: {', '.join(summary['skipped'])}")
    report(f"\n{sample_size_note(summary['questions_scored'])}")


def _or_dash(value) -> str:
    return "-" if value is None else str(value)


# ---------- the verifier, judged separately ----------

REVIEW_COLUMNS = ("question_id", "arm", "citation", "reasons", "hard", "verdict")


def is_hard(reasons: list[str] | str) -> bool:
    """Whether any reason is a hard one (file missing, range inverted or past the end)."""
    parts = reasons.split("; ") if isinstance(reasons, str) else reasons
    return any(part.strip() in HARD_REASONS for part in parts)


def flagged_citations(key: dict) -> list[dict]:
    """Every citation the verifier flagged, from the key. One row each, for a grader to judge."""
    rows = []
    for question_id in sorted(key.get("verifier") or {}):
        for arm, result in sorted(key["verifier"][question_id].items()):
            for item in result.get("failed_citations", []):
                rows.append(
                    {
                        "question_id": question_id,
                        "arm": arm,
                        "citation": item["citation"],
                        "reasons": "; ".join(item["reasons"]),
                        "hard": "yes" if is_hard(item["reasons"]) else "no",
                        "verdict": "",
                    }
                )
    return rows


def false_positive_rate(sheets: list[list[dict]]) -> dict:
    """Per grader and pooled: of the flagged citations judged, the share that were actually fine.

    A grader writes `wrong` (the citation really is wrong) or `fine` (the verifier flagged a
    good citation) in the verdict column. The rate is fine / (fine + wrong).
    """
    per_grader = []
    for rows in sheets:
        fine = wrong = blank = 0
        for row in rows:
            verdict = (row.get("verdict") or "").strip().lower()
            if verdict == "fine":
                fine += 1
            elif verdict == "wrong":
                wrong += 1
            elif not verdict:
                blank += 1
            else:
                raise SystemExit(f"{row.get('question_id')}: verdict is {verdict!r}; it must be 'wrong' or 'fine'")
        judged = fine + wrong
        per_grader.append(
            {
                "flagged": len(rows),
                "wrong": wrong,
                "fine": fine,
                "blank": blank,
                "false_positive_rate": round(fine / judged, 3) if judged else None,
            }
        )
    fine = sum(g["fine"] for g in per_grader)
    judged = sum(g["fine"] + g["wrong"] for g in per_grader)
    return {"per_grader": per_grader, "pooled_false_positive_rate": round(fine / judged, 3) if judged else None}


def hard_wrong_answers(sheets: list[list[dict]], arm: str = "agents-verifier") -> list[str]:
    """Questions whose `arm` answer has a HARD-flagged citation that EVERY grader marked `wrong`.

    This is the count the Edge A adoption rule in docs/RESULTS.md reads: a hard flag is the
    verifier saying a citation points at nothing, and `wrong` is each grader saying it truly does.
    A blank or `fine` verdict from any grader keeps a citation out.
    """
    verdicts: dict[tuple, list[str]] = {}
    for rows in sheets:
        for row in rows:
            if row.get("arm") != arm or not is_hard(row.get("reasons", "")):
                continue
            key = (row["question_id"], row["citation"])
            verdicts.setdefault(key, []).append((row.get("verdict") or "").strip().lower())
    return sorted(
        {q for (q, _), seen in verdicts.items() if len(seen) == len(sheets) and all(v == "wrong" for v in seen)}
    )


# ---------- questions ----------


def _pin_for(repo: str, item: dict, defaults: dict) -> tuple[str, str]:
    """(url, commit) for one question: its own, else its file's, else the project's pin."""
    url = item.get("repo_url") or defaults.get("repo_url") or PINS.get(repo, ("", ""))[0]
    commit = item.get("commit") or defaults.get("commit") or PINS.get(repo, ("", ""))[1]
    if not url or not commit:
        raise SystemExit(f"{repo!r} has no repository url or pinned commit; give both in the questions file")
    if not SHA.fullmatch(commit):
        raise SystemExit(f"{repo!r}: commit {commit!r} is not a hex commit id; a branch name is not a pin")
    return url, commit


def load_questions(path: Path, limit: int = 0) -> list[dict]:
    """Questions from a file in the overview shape, the smoke shape, or the answer-quality shape.

    - overview: {"name", "repo_url", "commit", "questions": [{"id", "question", ...}]}
    - smoke: a list of {"repo", "question", "expected_file", "fact"}; ids are `<repo>-<n>`
    - answer quality: the smoke shape with "id", "commit" and the reference fields per item

    Every item comes out with its own repo, repo_url and pinned commit, so one run can span
    several repositories, each asked at the commit named for it and never at the host's HEAD.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    defaults: dict = {}
    if isinstance(data, dict):
        defaults = {k: data.get(k) for k in ("repo_url", "commit")}
        default_repo = data.get("name") or data.get("repo") or ""
        pairs = [(item.get("repo") or default_repo, item) for item in data.get("questions") or []]
    elif isinstance(data, list):
        pairs = [(item.get("repo", ""), item) for item in data]
    else:
        raise SystemExit(f"{path}: expected a list of questions or an object with a 'questions' list")
    counts: dict[str, int] = {}
    out = []
    for repo, item in pairs:
        if not repo or not item.get("question"):
            raise SystemExit(f"{path}: every question needs a repo and a question; got {item!r}")
        counts[repo] = counts.get(repo, 0) + 1
        url, commit = _pin_for(repo, item, defaults)
        out.append(
            {
                **item,
                "question_id": item.get("id") or f"{repo}-{counts[repo]}",
                "repo": repo,
                "repo_url": url,
                "commit": commit,
            }
        )
    ids = [item["question_id"] for item in out]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"{path}: question ids are not unique")
    return out[:limit] if limit else out


def questions_for(repo: str, limit: int) -> list[dict]:
    """The default: this repo's smoke questions, at the pinned commit."""
    items = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    mine = [item for item in items if item["repo"] == repo]
    if not mine:
        raise SystemExit(f"no smoke questions for {repo!r}; choose from {', '.join(sorted(REPOS))}")
    url, commit = PINS[repo]
    numbered = [
        {**item, "question_id": f"{repo}-{n + 1}", "repo_url": url, "commit": commit} for n, item in enumerate(mine)
    ]
    return numbered[:limit] if limit else numbered


def references_of(items: list[dict]) -> dict[str, dict]:
    return {
        item["question_id"]: {
            "reference": item.get("reference", ""),
            "wrong_answer_facts": item.get("wrong_answer_facts", []),
        }
        for item in items
        if item.get("reference")
    }


# ---------- pinned repositories and one server per arm ----------


def pinned_checkout(name: str, url: str, commit: str, cache: Path | None = None) -> Path:
    """A local checkout of `url` at exactly `commit`, fetched once and reused. Never HEAD.

    Same cache and folder naming as `structural_eval`, so the two share one clone. The checkout
    is verified, not trusted: if HEAD is not the commit asked for the run stops.
    """
    cache = cache or CHECKOUTS
    target = cache / f"{name}-{commit[:12]}"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"cloning {name} at {commit[:12]} ...", flush=True)
        for args in (
            ["init", "-q", str(target)],
            ["-C", str(target), "remote", "add", "origin", url],
            ["-C", str(target), "fetch", "-q", "--depth", "1", "origin", commit],
            ["-C", str(target), "checkout", "-q", "FETCH_HEAD"],
        ):
            subprocess.run(["git", *args], check=True)
    head = subprocess.run(
        ["git", "-C", str(target), "rev-parse", "HEAD"], check=True, capture_output=True, text=True
    ).stdout.strip()
    if not head.startswith(commit):
        raise SystemExit(f"{target} is at {head}, not the pinned {commit}; remove it and run again")
    return target


def server_env(settings: dict[str, str], arm_dir: Path) -> dict[str, str]:
    """The environment one arm's server is started with. Nothing here is a secret.

    Inherits the parent's environment (the key reaches the child that way, never by being read
    here), drops every arm setting that may be left over from a shell, then applies this arm's
    own, and gives the server its own index and state folders.
    """
    env = {k: v for k, v in os.environ.items() if k not in ARM_SETTINGS}
    env.update(
        CODEATLAS_INDEX_DIR=str(arm_dir / "indexes"),
        CODEATLAS_STATE_DIR=str(arm_dir / "state"),
        CODEATLAS_TOKEN_LEDGER=str(WRITES_UNDER / "token-spend.json"),
        CODEATLAS_CLONE_PER_CLIENT_PER_MINUTE="1000",
        CODEATLAS_CLONE_GLOBAL_PER_MINUTE="1000",
        CODEATLAS_LLM_PER_CLIENT_PER_MINUTE="1000",
        CODEATLAS_LLM_GLOBAL_PER_MINUTE="1000",
        PYTHONUTF8="1",
    )
    # Every arm setting is set explicitly, to its default when the arm says nothing: the app
    # runs load_dotenv() itself and a value left in .env would otherwise reach an arm that
    # never asked for it, because load_dotenv does not override a variable that is already set.
    env.update(CODEATLAS_CHAT_MODE=LEGACY, CODEATLAS_CITATION_VERIFIER="off", CODEATLAS_REASONING_EFFORT="")
    env.update(FEEDBACK_DEFAULTS)
    env.update(settings)
    return env


def index_pinned(repos: dict, arm_dir: Path) -> dict[str, str]:
    """Index each pinned repository into this process's own index and state; returns name -> repo id.

    Runs the app's own `_analyze` over a loader that hands back the pinned checkout, so the index
    is built by the same code as /analyze-repo, only from a fixed commit. The checkout is copied
    into this arm's folder first, so nothing the app does on failure can touch the shared cache.
    """
    from types import SimpleNamespace

    from codeatlas.app import di
    from codeatlas.controllers.analyze_controller import _analyze
    from codeatlas.models.repository import Repository
    from codeatlas.observability.timing import timed_request

    ids: dict[str, str] = {}
    for name, spec in repos.items():
        copy = arm_dir / "repos" / name
        if copy.exists():
            shutil.rmtree(copy, ignore_errors=True)
        shutil.copytree(spec["checkout"], copy, ignore=shutil.ignore_patterns(".git"))
        repo = Repository(
            repo_id=str(uuid.uuid4()),
            name=name,
            url=spec["url"],
            root_path=str(copy),
            ingested_at=datetime.now(UTC),
            commit=spec["commit"],
        )
        loader = SimpleNamespace(load=lambda url, repo=repo: repo)
        with timed_request() as timer:
            response = _analyze(
                SimpleNamespace(repo_url=spec["url"]),
                loader,
                di.get_ast_parser(),
                di.get_dependency_graph_builder(),
                di.get_index_service(),
                di.get_repo_state_store(),
                timer,
            )
        ids[name] = response.repository_id
        print(f"indexed {name} at {spec['commit'][:12]}: {response.file_count} files", flush=True)
    return ids


def serve_arm(args) -> int:
    """Child process: index the pinned repositories, then serve this arm. Not for people to call."""
    from dotenv import load_dotenv

    arm_dir = Path(args.dir)
    load_dotenv(PROJECT / ".env")  # never overrides what the parent set for this arm
    from codeatlas.app import di
    from codeatlas.app.main import create_app
    from scripts.mode_compare import serve

    ids = index_pinned(json.loads(args.repos_json), arm_dir)
    config = di.get_config()
    base_url, server = serve(create_app(config))
    (arm_dir / "ready.json").write_text(
        json.dumps({"base_url": base_url, "repos": ids, "chat_mode": config.chat_mode}), encoding="utf-8"
    )
    while not server.should_exit:
        time.sleep(0.5)
    return 0


@dataclass
class ArmServer:
    process: subprocess.Popen
    base_url: str
    repo_ids: dict[str, str]


def start_arm_server(name: str, settings: dict[str, str], repos: dict, root: Path, wait: float = 900.0) -> ArmServer:
    arm_dir = inside_writable_root(root / "servers" / name)
    arm_dir.mkdir(parents=True, exist_ok=True)
    ready = arm_dir / "ready.json"
    ready.unlink(missing_ok=True)
    log = (arm_dir / "server.log").open("w", encoding="utf-8")
    command = [sys.executable, str(Path(__file__).resolve()), "_serve-arm", "--dir", str(arm_dir)]
    command += ["--repos-json", json.dumps(repos)]
    process = subprocess.Popen(
        command,
        env=server_env(settings, arm_dir),
        stdout=log,
        stderr=subprocess.STDOUT,
        cwd=str(PROJECT),
    )
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if ready.exists():
            info = json.loads(ready.read_text(encoding="utf-8"))
            return ArmServer(process, info["base_url"], info["repos"])
        if process.poll() is not None:
            lines = (arm_dir / "server.log").read_text(encoding="utf-8", errors="replace").strip().splitlines()
            raise SystemExit(
                f"server for arm {name!r} exited with {process.returncode}: {lines[-1] if lines else '(no output)'}"
            )
        time.sleep(0.5)
    process.terminate()
    raise SystemExit(f"server for arm {name!r} was not ready after {wait:.0f}s; see {arm_dir / 'server.log'}")


# ---------- modes ----------


def run(args) -> int:
    arms = dict(DEFAULT_ARMS) if not args.arm else dict(parse_arm(text) for text in args.arm)
    if len(arms) > len(LABELS):
        raise SystemExit(f"at most {len(LABELS)} arms; got {len(arms)}")
    names = list(arms)
    items = load_questions(Path(args.questions), args.limit) if args.questions else questions_for(args.repo, args.limit)
    paths = paths_for(args.run_id)
    paths.prepare()

    # Whatever is in the environment must not decide what an arm sends; each arm states its own.
    for var in ARM_SETTINGS:
        os.environ.pop(var, None)
    os.environ["CODEATLAS_TOKEN_LEDGER"] = str(WRITES_UNDER / "token-spend.json")

    from dotenv import load_dotenv

    load_dotenv(PROJECT / ".env")
    # .env may set an arm setting; it must not decide what the arms are compared on.
    for var in ARM_SETTINGS:
        os.environ.pop(var, None)
    # By name only. No value is read into a variable, printed or written anywhere.
    if not (os.getenv("GROQ_API_KEY") or os.getenv("OPENAI_API_KEY")):
        raise SystemExit("no model key found in .env; this comparison needs a real model")

    import httpx

    from codeatlas.utils.config import load_config

    base_config = load_config()
    configs = {name: config_for(base_config, overrides) for name, overrides in arms.items()}
    refuse_identical_arms(configs)

    # One checkout per distinct (repo, commit), verified to be exactly that commit.
    repos: dict[str, dict] = {}
    for item in items:
        pin = {"url": item["repo_url"], "commit": item["commit"]}
        if repos.setdefault(item["repo"], pin) != pin:
            raise SystemExit(f"{item['repo']} is asked at two different commits; one run uses one commit per repo")
    for name, spec in repos.items():
        spec["checkout"] = str(pinned_checkout(name, spec["url"], spec["commit"]))

    print(f"model: {base_config.llm_provider} / {base_config.llm_model}")
    print(f"run folder: {paths.root}")
    for name, overrides in arms.items():
        print(f"arm {name:16s} {describe_arm(overrides)}")
    for name, spec in repos.items():
        print(f"repo {name:14s} pinned at {spec['commit']}")
    print(f"token cap for this invocation: {args.token_cap:,}\n")

    servers: dict[str, ArmServer] = {}
    try:
        for name in names:
            print(f"starting server for arm {name} ...", flush=True)
            servers[name] = start_arm_server(name, arms[name], repos, paths.root)
        clients = {
            name: httpx.Client(base_url=server.base_url, timeout=args.timeout) for name, server in servers.items()
        }
        rows, stopped = collect(
            clients,
            lambda arm, repo: servers[arm].repo_ids[repo],
            items,
            names,
            paths,
            token_cap=args.token_cap,
            tpm_limit=args.tpm_limit,
            seed=args.seed,
        )
    finally:
        for server in servers.values():
            server.process.terminate()
        for server in servers.values():
            try:
                server.process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.process.kill()

    shown = {name: {k: v for k, v in spec.items() if k != "checkout"} for name, spec in repos.items()}
    write_key(paths.key, rows, names, args.seed, arm_settings=arms, repos=shown)
    write_sheet_md(paths.sheet_md, rows, names, args.seed, references_of(items))
    target = write_fresh_sheet(paths.sheet_csv, sheet_rows(rows, names, args.seed))
    if target != paths.sheet_csv:
        print(f"\n{paths.sheet_csv.name} already has scores in it and was NOT touched; wrote {target.name} instead")

    complete = complete_questions(rows, names)
    print(f"\n{len(complete)} question(s) answered under every arm")
    if stopped:
        print(f"STOPPED: {stopped}")
    print(f"wrote {paths.sheet_md}")
    print(f"wrote {target}  <- copy it once per grader; fill in {', '.join(SCORE_COLUMNS)}, {INVENTED_COLUMN}, note")
    print(f"wrote {paths.key}  <- do not open this until every grader has finished")
    return 0


def write_fresh_sheet(path: Path, sheet: list[dict]) -> Path:
    """Write the grid to `path`, unless a person has already filled it in; then write beside it.

    A sheet with scores in it is somebody's work. It is never rewritten: the regenerated grid
    goes to `sheet.regenerated.csv` and the original is left exactly as it was.
    """
    target = path.with_name("sheet.regenerated.csv") if sheet_has_scores(path) else path
    write_sheet_csv(target, sheet)
    return target


def score(args) -> int:
    paths = paths_for(args.run_id)
    sheet = Path(args.sheet) if args.sheet else paths.sheet_csv
    if not sheet.exists() or not paths.key.exists():
        raise SystemExit(f"no filled sheet ({sheet}) and key ({paths.key}); run the comparison first")
    key = json.loads(paths.key.read_text(encoding="utf-8"))
    scored = unmask(read_sheet(sheet), key)
    summary = summarise(scored, key["arms"])
    summary["run_id"] = args.run_id
    summary["seed"] = key["seed"]
    summary["sheet"] = sheet.name
    summary["sample_size_note"] = sample_size_note(summary["questions_scored"])
    summary["recorded"] = datetime.now(UTC).strftime("%Y-%m-%d")

    print_summary(summary)
    notes = [row for row in scored if row["note"]]
    if notes:
        print("\nnotes:")
        for row in sorted(notes, key=lambda r: (r["question_id"], r["arm"])):
            print(f"  {row['question_id']:16s} {row['arm']:16s} {row['note']}")

    # One summary per sheet, so a second grader's score does not overwrite the first's.
    out = paths.summary if not args.sheet else paths.summary.with_name(f"summary-{sheet.stem}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({**summary, "rows": scored}, indent=2) + "\n", encoding="utf-8")
    print(f"\nwrote {out}")
    return 0


def compare(args) -> int:
    paths = paths_for(args.run_id)
    key = json.loads(paths.key.read_text(encoding="utf-8"))
    sheets = [Path(text) for text in args.sheet]
    summaries = [summarise(unmask(read_sheet(sheet), key), key["arms"]) for sheet in sheets]
    result = compare_graders(summaries, args.baseline)
    for sheet, summary in zip(sheets, summaries, strict=True):
        print(f"\n== {sheet.name}")
        print_summary(summary)
    print(f"\ndirections against {args.baseline} (threshold {DIRECTION_THRESHOLD}):")
    for arm, verdict in result["arms"].items():
        cells = ", ".join(f"{g['direction']} ({_or_dash(g['difference'])})" for g in verdict["per_grader"])
        print(
            f"  {arm:16s} graders: {cells}; agree: {verdict['graders_agree']}; invented {verdict['invented']} "
            f"vs {verdict['invented_baseline']}; pooled {_or_dash(verdict['pooled_difference'])} -> {verdict['verdict']}"
        )
    print(f"\n{sample_size_note(summaries[0]['questions_scored'], len(sheets))}")
    out = paths.root / "compare.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


def review(args) -> int:
    """Write the flagged-citation sheet, or score filled copies of it. Only after grading."""
    paths = paths_for(args.run_id)
    key = json.loads(paths.key.read_text(encoding="utf-8"))
    if args.sheet:
        result = false_positive_rate([read_sheet(Path(text)) for text in args.sheet])
        for text, grader in zip(args.sheet, result["per_grader"], strict=True):
            print(f"{Path(text).name}: {grader}")
        print(f"pooled false-positive rate: {_or_dash(result['pooled_false_positive_rate'])}")
        sheets = [read_sheet(Path(text)) for text in args.sheet]
        wrong = hard_wrong_answers(sheets, args.gate_arm)
        print(
            f"Edge A gate: {len(wrong)} answer(s) under {args.gate_arm} with a hard-flagged citation "
            f"every grader marked wrong (adopt only if at least 2): {', '.join(wrong) or '-'}"
        )
        return 0
    out = paths.root / "sheet" / "verifier-review.csv"
    if sheet_has_scores(out, ("verdict",)):
        raise SystemExit(f"{out} already has verdicts in it; copy it for a second grader instead of rewriting it")
    rows = flagged_citations(key)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REVIEW_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} flagged citation(s); wrote {out}; mark each verdict 'wrong' or 'fine'")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)

    asking = sub.add_parser("run", help="ask every arm every question, then write the sheet")
    asking.add_argument("--repo", default="itsdangerous", choices=sorted(REPOS))
    asking.add_argument("--questions", help="a questions file (overview, smoke or answer-quality shape); spans repos")
    asking.add_argument("--limit", type=int, default=0, help="first N questions")
    asking.add_argument("--run-id", default="default", help="the folder under .codeatlas/blind-compare; resumes it")
    asking.add_argument("--arm", action="append", help="name=VAR=value[,VAR=value]; repeatable")
    asking.add_argument("--seed", type=int, default=DEFAULT_SEED, help="the masking seed; two runs of it agree")
    asking.add_argument("--token-cap", type=int, default=40_000, help="hard cap on THIS invocation's tokens")
    asking.add_argument("--tpm-limit", type=int, default=8_000, help="the provider's per-minute token allowance")
    asking.add_argument("--timeout", type=float, default=600.0)
    asking.set_defaults(func=run)

    scoring = sub.add_parser("score", help="read a filled sheet and the key, and unmask it")
    scoring.add_argument("--run-id", default="default")
    scoring.add_argument("--sheet", help="this grader's own copy of sheet.csv")
    scoring.set_defaults(func=score)

    comparing = sub.add_parser("compare", help="do two graders' per-arm directions agree, and what the rule says")
    comparing.add_argument("--run-id", default="default")
    comparing.add_argument("--sheet", action="append", required=True, help="a grader's sheet; give it twice")
    comparing.add_argument("--baseline", default="default", help="the arm the others are measured against")
    comparing.set_defaults(func=compare)

    reviewing = sub.add_parser("review", help="the verifier's flagged citations: write the sheet, or score copies")
    reviewing.add_argument("--run-id", default="default")
    reviewing.add_argument("--sheet", action="append", help="a grader's filled copy; omit to write the sheet")
    reviewing.add_argument("--gate-arm", default="agents-verifier", help="the arm the Edge A gate counts over")
    reviewing.set_defaults(func=review)

    serving = sub.add_parser("_serve-arm", help=argparse.SUPPRESS)
    serving.add_argument("--dir", required=True)
    serving.add_argument("--repos-json", required=True)
    serving.set_defaults(func=serve_arm)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
