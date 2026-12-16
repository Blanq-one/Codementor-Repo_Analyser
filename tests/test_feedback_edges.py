"""The decisions of the feedback edges, with no model: when to retry, what to ask, which answer to keep."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from prometheus_client import REGISTRY

from codeatlas.observability.agent_metrics import (
    EDGE_KEPT_RETRY,
    EDGE_OUTCOMES,
    EDGE_VERIFIER_MENTOR,
    EDGES,
    UNATTRIBUTED,
    record_feedback,
)
from codeatlas.services.agents.coding_mentor_agent import EMPTY_ANSWER, NO_CONTEXT
from codeatlas.services.agents.feedback import (
    KEPT_FIRST,
    KEPT_RETRY,
    MAX_EXTRA_MENTOR_CALLS,
    MAX_LISTED,
    NOTE_CLOSE,
    NOTE_OPEN,
    choose,
    feedback_enabled,
    retry_question,
    should_retry,
    usable_answer,
    verifier_edge_enabled,
)
from codeatlas.services.agents.orchestration import ANSWER_ERROR_PREFIX
from codeatlas.services.agents.verifier_agent import CitationCheck, VerificationReport
from codeatlas.services.llm.quota import DAILY, MESSAGES, TRUNCATED_NOTE, quota_answer
from codeatlas.services.retrieval.snippets import Snippet


def report(*checks: CitationCheck) -> VerificationReport:
    return VerificationReport(tuple(checks))


GOOD = CitationCheck("a.py (lines 1-2)", True)
HARD = CitationCheck("gone.py (lines 1-2)", False, ("file_missing",))
HARD2 = CitationCheck("b.py (lines 90-99)", False, ("range_outside_file",))
SOFT = CitationCheck("a.py (lines 1-2)", False, ("identifier_missing:x",), 1)


def config(**fields):
    return SimpleNamespace(
        **{"feedback_edges": "on", "feedback_edge_verifier": "on", "citation_verifier": "on", **fields}
    )


# ---------- the switches ----------


def test_a_config_with_no_feedback_attributes_is_off() -> None:
    assert not feedback_enabled(SimpleNamespace()) and not verifier_edge_enabled(SimpleNamespace())


@pytest.mark.parametrize(
    "changes,expected",
    [
        ({}, True),
        ({"feedback_edges": "off"}, False),
        ({"feedback_edge_verifier": "off"}, False),
        ({"citation_verifier": "off"}, False),
    ],
)
def test_the_verifier_edge_needs_the_master_its_own_setting_and_the_verifier(changes, expected) -> None:
    assert verifier_edge_enabled(config(**changes)) is expected


# ---------- when to retry ----------


def test_one_extra_mentor_call_is_the_whole_budget() -> None:
    assert MAX_EXTRA_MENTOR_CALLS == 1


def test_a_hard_failure_in_a_usable_answer_retries() -> None:
    assert should_retry("An answer.", report(GOOD, HARD))


def test_an_identifier_only_failure_never_retries() -> None:
    assert not should_retry("An answer.", report(SOFT))
    assert not should_retry("An answer.", report(GOOD))
    assert not should_retry("An answer.", report())
    assert not should_retry("An answer.", None)


@pytest.mark.parametrize(
    "answer",
    [
        quota_answer(DAILY, [Snippet("a.py", 1, 2, "x")]),
        *MESSAGES.values(),
        f"{ANSWER_ERROR_PREFIX}: boom",
        EMPTY_ANSWER,
        NO_CONTEXT,
        "",
        "   ",
        "It was going well" + TRUNCATED_NOTE,
    ],
)
def test_no_retry_on_a_quota_error_empty_truncated_or_no_context_answer(answer) -> None:
    assert not usable_answer(answer)
    assert not should_retry(answer, report(HARD))


def test_an_ordinary_answer_is_usable() -> None:
    assert usable_answer("`f` is in a.py (lines 1-2).")


# ---------- what to ask ----------


def test_the_note_lists_exactly_the_failing_citations_and_nothing_else() -> None:
    asked = retry_question("How does it work?", report(GOOD, HARD, SOFT, HARD2))
    assert asked.startswith("How does it work?\n\n" + NOTE_OPEN)
    assert asked.endswith(NOTE_CLOSE)
    listed = asked[len("How does it work?\n\n" + NOTE_OPEN) : -len(NOTE_CLOSE)]
    assert listed == "gone.py (lines 1-2); b.py (lines 90-99)"


def test_the_note_is_bounded_in_count_length_and_repeats() -> None:
    many = report(*(CitationCheck(f"f{i}.py (lines 1-2)", False, ("file_missing",)) for i in range(MAX_LISTED + 5)))
    listed = retry_question("q", many).count(".py (lines")
    assert listed == MAX_LISTED
    twice = report(HARD, replace(HARD))
    assert retry_question("q", twice).count("gone.py") == 1
    long = report(CitationCheck("x" * 500 + ".py (lines 1-2)", False, ("file_missing",)))
    assert len(retry_question("q", long)) < 500


# ---------- which answer is kept ----------


def test_fewer_hard_failures_keeps_the_retry() -> None:
    assert choose(report(HARD, HARD2), "ok", report(HARD)) == KEPT_RETRY
    assert choose(report(HARD), "ok", report(GOOD)) == KEPT_RETRY


def test_a_tie_or_a_worse_retry_keeps_the_first() -> None:
    assert choose(report(HARD), "ok", report(HARD2)) == KEPT_FIRST
    assert choose(report(HARD), "ok", report(HARD, HARD2)) == KEPT_FIRST


def test_soft_failures_do_not_make_a_retry_better_or_worse() -> None:
    assert choose(report(HARD), "ok", report(HARD, SOFT, SOFT)) == KEPT_FIRST
    assert choose(report(HARD), "ok", report(SOFT)) == KEPT_RETRY


def test_a_retry_that_is_not_an_answer_is_never_kept() -> None:
    for bad in (EMPTY_ANSWER, f"{ANSWER_ERROR_PREFIX}: x", MESSAGES[DAILY], "cut" + TRUNCATED_NOTE):
        assert choose(report(HARD), bad, report(GOOD)) == KEPT_FIRST
    assert choose(report(HARD), "ok", None) == KEPT_FIRST


# ---------- the metric ----------


def value(**labels) -> float:
    return REGISTRY.get_sample_value("codeatlas_feedback_edges_total", labels) or 0.0


def test_the_counter_counts_by_edge_and_outcome() -> None:
    before = value(edge=EDGE_VERIFIER_MENTOR, outcome=EDGE_KEPT_RETRY)
    record_feedback(EDGE_VERIFIER_MENTOR, EDGE_KEPT_RETRY)
    assert value(edge=EDGE_VERIFIER_MENTOR, outcome=EDGE_KEPT_RETRY) == before + 1


def test_free_text_cannot_become_a_label() -> None:
    marker = "zzsecretzz src/private.py"
    record_feedback(marker, marker)
    for metric in REGISTRY.collect():
        if metric.name != "codeatlas_feedback_edges":
            continue
        for sample in metric.samples:
            assert sample.labels["edge"] in (*EDGES, UNATTRIBUTED)
            assert sample.labels["outcome"] in (*EDGE_OUTCOMES, UNATTRIBUTED)
            assert marker not in "".join(sample.labels.values())
