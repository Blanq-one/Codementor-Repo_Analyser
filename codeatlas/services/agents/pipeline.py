"""The `agents` chat mode: a fixed route, one model call, and a trace of what each step did.

**The router is not a model.** `route()` is the same list for every question: memory, retrieval,
analyst, mentor (and the verifier when it is switched on). Nothing chooses; each step decides
for itself whether it has anything to contribute, and says so:

* **memory** contributes only when the conversation has earlier turns;
* **retrieval** is a search with no summary call - the snippets are what the mentor reads;
* **analyst** contributes only when it found something, from the call graph, with no model call
  (`AgentOrchestrator.analyst_facts`); a true negative is "nothing to say";
* **mentor** is the one model call, over exactly the snippets in its prompt, so the citations
  and the prompt are the same list.

A follow-up that leans on earlier turns costs one more call, the rewrite the other paths make.
A step that had nothing to add is reported `skipped` and is **not** in `agents_used`: naming an
agent that did not contribute is the mistake `ask_controller.py` already guards against.

Event data follows the rule at `orchestration._detail`: counts, file locations and fixed phrases
only. Never the question, the answer, the facts or any code - these events are written into a
response body that a proxy may log.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from codeatlas.observability.agent_metrics import agent_run
from codeatlas.services.agents.verifier_agent import VerificationReport, verify_answer
from codeatlas.services.qa.answer_service import GroundedAnswer
from codeatlas.services.qa.grounded_chat import AGENTS
from codeatlas.services.qa.overview_context import keep_top

RAN = "ran"
SKIPPED = "skipped"

ROUTE = ("memory", "retrieval", "analyst", "mentor")


def route(verify: bool = False) -> list[str]:
    """The same steps for every question; the verifier is the one that a setting can add."""
    return [*ROUTE, "verifier"] if verify else list(ROUTE)


def agent_event(name: str, status: str, detail: str, ms: float, calls: int = 0, data: dict | None = None) -> dict:
    """One step of the trace. `ms` and `calls` are measured, not estimated."""
    return {
        "type": "agent",
        "name": name,
        "status": status,
        "detail": detail,
        "ms": round(ms),
        "calls": calls,
        "data": data or {},
    }


@dataclass(frozen=True)
class MentorOutcome:
    answer: str
    citations: list[str]
    note: str
    calls: int


class AgentsPipeline:
    """The steps of `agents` mode, one method each, so the controller can run them off the event loop."""

    def __init__(self, orchestrator) -> None:
        self._orchestrator = orchestrator

    # ---- memory ----
    @staticmethod
    def memory_event(turns: int, rewritten: bool, ms: float) -> dict:
        calls = 1 if rewritten else 0
        if turns:
            detail = f"used {turns} earlier turn(s) of this conversation"
            if rewritten:
                detail += "; rewrote the follow-up as a standalone question (1 model call)"
            return agent_event("memory", RAN, detail, ms, calls, {"turns_used": turns, "rewrote_follow_up": rewritten})
        return agent_event("memory", SKIPPED, "no earlier turns in this conversation", ms, 0, {"turns_used": 0})

    # ---- retrieval ----
    def retrieve(self, question: str, repo_id: str, brief: str = "") -> GroundedAnswer:
        """The search, with no model call; an overview question keeps only its top snippets."""
        retrieved = self._orchestrator.search(question, repo_id)
        return keep_top(retrieved) if brief else retrieved

    @staticmethod
    def retrieval_event(retrieved: GroundedAnswer, ms: float) -> dict:
        files = [{"path": s.path, "start_line": s.start_line, "end_line": s.end_line} for s in retrieved.snippets]
        data = {"snippets": len(files), "files": files, "fallback": bool(retrieved.note)}
        return agent_event("retrieval", RAN, f"read {len(files)} code snippet(s)", ms, 0, data)

    # ---- analyst ----
    def analyst(self, question: str, repo_id: str) -> str | None:
        return self._orchestrator.analyst_facts(question, repo_id)

    @staticmethod
    def analyst_event(facts: str | None, ms: float) -> dict:
        if facts is None:
            return agent_event("analyst", SKIPPED, "no structural answer for this question", ms, 0, {"facts": 0})
        rows = sum(1 for line in facts.splitlines() if line.startswith("- "))
        return agent_event("analyst", RAN, "computed structural facts from the call graph", ms, 0, {"facts": rows})

    # ---- verifier (no model call; only when the setting is on) ----
    @staticmethod
    def verify(answer: str, root: str | Path | None, snippets) -> VerificationReport | None:
        """The report on the finished answer, or None when the repository's files cannot be found."""
        if not root:
            return None
        with agent_run("verifier"):
            return verify_answer(answer, root, snippets)

    @staticmethod
    def verifier_event(report: VerificationReport | None, ms: float, attempt: int = 1) -> dict:
        """Counts only; which citations failed and why is in the done event's report.

        `attempt` is 2 only for the check of a retried answer, and is then the one extra key.
        """
        if report is None:
            return agent_event("verifier", SKIPPED, "the repository's files are not available to check against", ms)
        data = {
            "total": report.total,
            "passed": report.passed,
            "failed": report.failed,
            "identifiers_checked": report.identifiers_checked,
        }
        if attempt > 1:
            data["attempt"] = attempt
        return agent_event("verifier", RAN, report.detail(), ms, 0, data)

    # ---- mentor ----
    def mentor(self, question: str, retrieved: GroundedAnswer, repo_id: str, history_text: str, facts: str):
        """The one model call. It makes none when there is nothing to read (the mentor says so itself)."""
        result = self._orchestrator.answer_from(question, retrieved, repo_id, history=history_text, facts=facts)
        calls = 1 if (retrieved.snippets or facts) else 0
        return MentorOutcome(result.answer, result.citations, result.note, calls)

    @staticmethod
    def retry_mentor_event(outcome: MentorOutcome, hard_failed: int, ms: float) -> dict:
        """The mentor's second turn on the verifier-to-mentor edge. A count and fixed words only."""
        detail = f"asked again once, naming {hard_failed} citation(s) that point at nothing"
        return agent_event("mentor", RAN, detail, ms, outcome.calls, {"attempt": 2, "hard_failures": hard_failed})

    @staticmethod
    def mentor_event(outcome: MentorOutcome, retrieved: GroundedAnswer, has_facts: bool, turns: int, ms: float) -> dict:
        detail = (
            "wrote the answer from the retrieved snippets" if outcome.calls else "had nothing to read, so made no call"
        )
        data = {"snippets": len(retrieved.snippets), "facts": has_facts, "history_turns": turns}
        return agent_event("mentor", RAN, detail, ms, outcome.calls, data)


def verifier_enabled(config) -> bool:
    """True only when `CODEATLAS_CITATION_VERIFIER` reads "on". A missing attribute is "off"."""
    return getattr(config, "citation_verifier", "off") == "on"


def combine_facts(brief: str, analyst: str | None) -> str:
    """The mentor's facts slot: the overview brief, then the analyst's facts, whichever exist."""
    return "\n\n".join(part for part in (brief, analyst) if part)


def agents_mode(config) -> bool:
    """Whether this server answers repository questions in `agents` mode. Default: it does not."""
    return getattr(config, "chat_mode", "") == AGENTS
