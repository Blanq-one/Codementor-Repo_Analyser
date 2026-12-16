"""Bounded feedback edges between the agents of the `agents` chat mode. No model call is made here.

Edge A, verifier -> mentor. When the finished answer has a HARD citation failure (a file that does
not exist, a range that is inverted or past the end of its file; never a missing identifier) the
mentor is asked the same question once more, over the same snippets, facts and history, with a note
that lists exactly the failing citations. Which answer is kept is decided by `choose`: the one with fewer hard
failures, a tie keeping the first.

**One extra mentor call per question, at most.** `MAX_EXTRA_MENTOR_CALLS` is the shared budget for
every edge, and retrieval is not a model call, so it costs nothing. The functions here only decide;
`ask_controller._run_agents` makes the call, so the decision can be tested without a model.

**No retry on an answer that is not an answer**: a provider refusal (quota), an error, an empty
reply, a truncated one, or the mentor's "no context" sentence. A retry would repeat the same
failure at the same cost, or replace a truncated answer by a worse one.

Nothing here is logged or put in an event: the note carries citation text the model wrote, which is
sent to the model and nowhere else.
"""

from __future__ import annotations

from codeatlas.services.agents.coding_mentor_agent import EMPTY_ANSWER, NO_CONTEXT
from codeatlas.services.agents.orchestration import ANSWER_ERROR_PREFIX
from codeatlas.services.agents.verifier_agent import VerificationReport
from codeatlas.services.llm.quota import MESSAGES, TRUNCATED_NOTE

# The whole budget, shared by every edge.
MAX_EXTRA_MENTOR_CALLS = 1

KEPT_FIRST = "first"
KEPT_RETRY = "retry"

# At most this many failing citations are listed, each cut to this many characters, so a long
# answer full of bad citations cannot make the second prompt much larger than the first.
MAX_LISTED = 10
MAX_LISTED_CHARS = 200

NOTE_OPEN = "Note: your previous answer cited locations that do not exist in this repository: "
NOTE_CLOSE = (
    ". Cite only the numbered snippets above, copying each location exactly as it is given, and "
    "never a file or a line range that is not shown there. Answer the question again."
)


def feedback_enabled(config) -> bool:
    """True only when `CODEATLAS_FEEDBACK_EDGES` reads "on". A missing attribute is "off"."""
    return getattr(config, "feedback_edges", "off") == "on"


def verifier_edge_enabled(config) -> bool:
    """Edge A runs only with the master on, its own setting on, and the verifier on (it reads its report)."""
    return (
        feedback_enabled(config)
        and getattr(config, "feedback_edge_verifier", "on") == "on"
        and getattr(config, "citation_verifier", "off") == "on"
    )


def usable_answer(answer: str) -> bool:
    """False for a quota, error, empty, truncated or no-context answer: nothing to repair or to keep."""
    text = answer.strip()
    if not text or text in (EMPTY_ANSWER, NO_CONTEXT) or text.startswith(ANSWER_ERROR_PREFIX):
        return False
    if any(text.startswith(message) for message in MESSAGES.values()):
        return False
    return not text.endswith(TRUNCATED_NOTE.strip())


def should_retry(answer: str, report: VerificationReport | None) -> bool:
    """A usable answer whose report has at least one hard failure."""
    return report is not None and report.hard_failed > 0 and usable_answer(answer)


def retry_question(question: str, report: VerificationReport) -> str:
    """The same question with a note naming exactly the failing citations, in the answer's own order."""
    listed = []
    for item in report.hard_failures[:MAX_LISTED]:
        text = " ".join(item.citation.split())[:MAX_LISTED_CHARS]
        if text and text not in listed:
            listed.append(text)
    return f"{question}\n\n{NOTE_OPEN}{'; '.join(listed)}{NOTE_CLOSE}"


def choose(first: VerificationReport, retry_answer: str, retry: VerificationReport | None) -> str:
    """`KEPT_RETRY` only if the retry is a usable answer with strictly fewer hard failures than the first."""
    if retry is None or not usable_answer(retry_answer):
        return KEPT_FIRST
    return KEPT_RETRY if retry.hard_failed < first.hard_failed else KEPT_FIRST
