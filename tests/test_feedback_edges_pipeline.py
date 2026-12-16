"""Edge A (verifier -> mentor) in the `agents` mode, with a scripted fake model: nothing reaches a provider.

Two things are pinned. With CODEATLAS_FEEDBACK_EDGES off, every event and every prompt equals the
recording in tests/data/agents_events_golden.json, which was written before the edges existed. With
it on, a HARD citation failure sends the question back to the mentor once, and no more than once.
"""

import json
from types import SimpleNamespace
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from prometheus_client import REGISTRY

from codeatlas.services.agents.coding_mentor_agent import EMPTY_ANSWER
from codeatlas.services.agents.feedback import NOTE_CLOSE, NOTE_OPEN
from codeatlas.services.llm.quota import MESSAGES, PER_MINUTE, TRUNCATED_NOTE
from tests import agents_events_recorder as recorder
from tests import overview_prompt_harness as harness
from tests.test_agents_pipeline import SESSION, ask, done, make_client, prompts, steps

GOOD = recorder.GOOD
BAD = "`sign` is in pkg/signer.py (lines 6-7). See pkg/missing.py (lines 1-2)."  # one hard failure
WORSE = "See pkg/missing.py (lines 1-2) and pkg/gone.py (lines 3-4)."  # two
SOFT = "`nowhere` is in pkg/signer.py (lines 6-7)."  # identifier only
QUESTION = "How does the Signer sign a value?"
ON = {"citation_verifier": "on", "feedback_edges": "on"}


class Sequence(harness.RecordingModel):
    """Answers each mentor call from `replies` in turn, repeating the last. A rewrite is answered as usual."""

    replies: Any = None
    state: Any = None

    def __init__(self, replies, finish_reason=None, **kwargs) -> None:
        super().__init__(**kwargs)
        self.replies = list(replies)
        self.state = SimpleNamespace(calls=[], mentor=0, finish=finish_reason, boom=None)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop, run_manager, **kwargs)
        if "Rewrite the user's last question" in "\n".join(str(m.content) for m in messages):
            return result
        if self.state.boom:
            raise RuntimeError(self.state.boom)
        index = min(self.state.mentor, len(self.replies) - 1)
        self.state.mentor += 1
        meta = {"finish_reason": self.state.finish} if self.state.finish else {}
        message = AIMessage(content=self.replies[index], response_metadata=meta)
        return ChatResult(generations=[ChatGeneration(message=message)])


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return harness.build_repository(tmp_path_factory.mktemp("feedback-edges"))


def run(built, replies, question=QUESTION, finish_reason=None, boom=None, **config):
    model = Sequence(replies, finish_reason)
    model.state.boom = boom
    client, _ = make_client(built, model=model, **config)
    with client:
        events = ask(client, question)
    return events, model


def answer_of(events) -> str:
    return "".join(e["content"] for e in events if e["type"] == "token")


def metric(outcome: str) -> float:
    return (
        REGISTRY.get_sample_value("codeatlas_feedback_edges_total", {"edge": "verifier_mentor", "outcome": outcome})
        or 0
    )


# ---------------------------------------------------------------- off is byte-identical


def test_with_the_master_off_every_event_and_prompt_equals_the_recording(tmp_path) -> None:
    golden = json.loads(recorder.GOLDEN.read_text("utf-8"))
    assert recorder.record_all(tmp_path) == golden


@pytest.mark.parametrize(
    "changes",
    [
        {"feedback_edges": "off", "feedback_edge_verifier": "on", "feedback_edge_retrieval": "on"},
        {"feedback_edges": "off", "feedback_edge_verifier": "off"},
    ],
)
def test_the_narrower_settings_cannot_switch_anything_on_by_themselves(built, changes) -> None:
    name = "verifier-on-hard-failure"
    answer, base = recorder.SCENARIOS[name]
    golden = json.loads(recorder.GOLDEN.read_text("utf-8"))[name]
    assert recorder.record(built, name, answer, {**base, **changes}) == golden


def test_with_the_master_off_a_hard_failure_makes_no_second_call(built) -> None:
    events, model = run(built, [BAD], citation_verifier="on")
    assert len(model.calls) == 1 and "feedback" not in done(events)


# ---------------------------------------------------------------- Edge A, on


def test_a_hard_failure_asks_the_mentor_exactly_once_more_with_the_failing_citations(built) -> None:
    events, model = run(built, [BAD, GOOD], **ON)
    first, second = prompts(model)
    assert len(model.calls) == 2
    note = f"\n\n{NOTE_OPEN}pkg/missing.py (lines 1-2){NOTE_CLOSE}"
    assert second == first.replace(f"Question: {QUESTION}", f"Question: {QUESTION}{note}") and second != first
    assert answer_of(events) == GOOD
    assert done(events)["model_calls"] == 2
    assert done(events)["feedback"] == {"edge": "verifier_mentor", "retried": True, "kept": "retry", "extra_calls": 1}


def test_the_retry_is_over_the_same_snippets_so_the_citations_do_not_move(built) -> None:
    events, model = run(built, [BAD, GOOD], **ON)
    early = [e for e in events if e.get("stage") == "retrieved"]
    assert len(early) == 1, "the file list is sent once: the retry does not search again"
    assert early[0]["files"] and done(events)["citations"]
    snippets = lambda text: text.split("Code snippets:\n", 1)[1].split("\n\nQuestion:", 1)[0]  # noqa: E731
    first, second = prompts(model)
    assert snippets(first) == snippets(second)


def test_the_trace_shows_the_second_turn_and_the_kept_answers_report(built) -> None:
    events, _ = run(built, [BAD, GOOD], **ON)
    agent = [e for e in events if e["type"] == "agent"]
    assert [e["name"] for e in agent] == [
        "memory",
        "retrieval",
        "analyst",
        "mentor",
        "verifier",
        "mentor",
        "verifier",
    ]
    assert agent[3]["data"].get("attempt") is None and agent[5]["data"] == {"attempt": 2, "hard_failures": 1}
    assert agent[5]["calls"] == 1 and agent[6]["data"]["attempt"] == 2
    report = done(events)["verification"]
    assert report["failed"] == 0 and report["total"] == 1, "done.verification describes the answer that is shown"
    assert any("asked once more" in s and "second answer was kept" in s for s in done(events)["reasoning_steps"])
    assert done(events)["agents_used"].count("mentor") == 1 and done(events)["route"].count("mentor") == 1


def test_no_citation_text_or_question_reaches_the_trace_events(built) -> None:
    events, _ = run(built, [BAD, GOOD], **ON)
    text = json.dumps([e for e in events if e["type"] == "agent"])
    assert "missing.py" not in text and QUESTION not in text


def test_a_retry_that_is_no_better_keeps_the_first_answer(built) -> None:
    events, model = run(built, [BAD, BAD.replace("missing", "absent")], **ON)
    assert answer_of(events) == BAD and len(model.calls) == 2
    assert done(events)["feedback"]["kept"] == "first" and done(events)["verification"]["failed"] == 1
    events, _ = run(built, [BAD, WORSE], **ON)
    assert answer_of(events) == BAD and done(events)["feedback"]["kept"] == "first"


def test_a_retry_that_fixes_one_of_two_is_kept(built) -> None:
    events, _ = run(built, [WORSE, BAD], **ON)
    assert answer_of(events) == BAD and done(events)["feedback"]["kept"] == "retry"


def test_an_empty_retry_is_not_kept(built) -> None:
    events, _ = run(built, [BAD, ""], **ON)
    assert answer_of(events) == BAD and done(events)["feedback"]["kept"] == "first"


def test_never_more_than_one_extra_call_however_bad_the_answers_are(built) -> None:
    events, model = run(built, [BAD], **ON)
    assert len(model.calls) == 2 and done(events)["model_calls"] == 2


def test_a_follow_up_costs_the_rewrite_the_mentor_and_at_most_one_retry(built) -> None:
    model = Sequence([BAD])
    client, _ = make_client(built, model=model, **ON)
    with client:
        ask(client, QUESTION, session_id=SESSION)
        before = len(model.calls)
        events = ask(client, "what does it do?", session_id=SESSION)
    assert len(model.calls) - before == 3 and done(events)["model_calls"] == 3


def test_the_answer_that_is_kept_is_the_one_that_goes_into_the_history(built) -> None:
    model = Sequence([BAD, GOOD, "second turn"])
    client, _ = make_client(built, model=model, **ON)
    with client:
        ask(client, QUESTION, session_id=SESSION)
        ask(client, "How does the Serializer dump an object?", session_id=SESSION)
    assert GOOD in prompts(model)[-1] and "pkg/missing.py" not in prompts(model)[-1].split("Question:")[0]


# ---------------------------------------------------------------- when nothing is sent back


def test_a_good_answer_is_not_retried_and_says_so(built) -> None:
    before = metric("not_triggered")
    events, model = run(built, [GOOD], **ON)
    assert len(model.calls) == 1 and answer_of(events) == GOOD
    assert done(events)["feedback"] == {"edge": "verifier_mentor", "retried": False, "kept": None, "extra_calls": 0}
    assert metric("not_triggered") == before + 1


def test_a_missing_identifier_alone_is_never_retried(built) -> None:
    events, model = run(built, [SOFT], **ON)
    assert len(model.calls) == 1 and done(events)["verification"]["failed"] == 1
    assert done(events)["feedback"]["retried"] is False


def test_a_quota_error_an_empty_reply_and_a_truncated_one_are_not_retried(built) -> None:
    before = metric("excluded")
    events, model = run(built, [BAD], boom="Error code: 429 - rate limit", **ON)
    assert len(model.calls) == 1 and answer_of(events).startswith(MESSAGES[PER_MINUTE])
    events, model = run(built, [""], **ON)
    assert len(model.calls) == 1 and answer_of(events) == EMPTY_ANSWER
    events, model = run(built, [BAD], finish_reason="length", **ON)
    assert len(model.calls) == 1 and answer_of(events).endswith(TRUNCATED_NOTE.strip())
    assert done(events)["feedback"]["retried"] is False
    # Only the truncated answer had a hard failure to be excluded from; the quota and empty answers
    # name real files or none, so for them the edge simply was not triggered.
    assert metric("excluded") == before + 1


def test_the_edge_needs_its_own_setting_and_the_verifier(built) -> None:
    events, model = run(built, [BAD], **{**ON, "feedback_edge_verifier": "off"})
    assert len(model.calls) == 1 and "feedback" not in done(events) and done(events)["verification"]
    events, model = run(built, [BAD], feedback_edges="on")
    assert len(model.calls) == 1 and "feedback" not in done(events) and "verification" not in done(events)
    assert "verifier" not in steps(events)


def test_the_retry_counts_are_in_the_counter(built) -> None:
    kept_retry, kept_first = metric("kept_retry"), metric("kept_first")
    run(built, [BAD, GOOD], **ON)
    run(built, [BAD, WORSE], **ON)
    assert metric("kept_retry") == kept_retry + 1 and metric("kept_first") == kept_first + 1
