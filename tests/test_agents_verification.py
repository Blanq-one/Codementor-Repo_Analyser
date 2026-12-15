"""The verifier step of the `agents` mode: gated by CODEATLAS_CITATION_VERIFIER, no model call, answer untouched."""

import json

import pytest
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from codeatlas.services.qa.grounded_chat import LEGACY
from tests import overview_prompt_harness as harness
from tests.test_agents_pipeline import ask, done, make_client, steps


class ScriptedModel(harness.RecordingModel):
    """Records like the harness model but answers with whatever `script[0]` says."""

    script: list = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        super()._generate(messages, stop, run_manager, **kwargs)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.script[0]))])


GOOD = "`sign` is defined in pkg/signer.py (lines 6-7)."
MIXED = (
    "`sign` is in pkg/signer.py (lines 6-7). See pkg/missing.py (lines 1-2) and `nowhere` at pkg/signer.py (lines 6-7)."
)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return harness.build_repository(tmp_path_factory.mktemp("agents-verify"))


def client(built, answer, **config):
    model = ScriptedModel()
    model.script = [answer]
    c, _ = make_client(built, model=model, **config)
    return c, model


def tokens(events) -> str:
    return "".join(e["content"] for e in events if e["type"] == "token")


def test_with_the_setting_off_no_verification_data_is_sent_at_all(built) -> None:
    c, model = client(built, MIXED)
    with c:
        events = ask(c, "How does the Signer sign a value?")
    assert "verifier" not in steps(events)
    assert "verification" not in done(events)
    assert "verifier" not in done(events)["route"] and "verifier" not in done(events)["agents_used"]
    assert "verif" not in json.dumps(events).lower()
    assert len(model.calls) == 1


def test_with_the_setting_on_a_good_answer_passes_every_citation(built) -> None:
    c, model = client(built, GOOD, citation_verifier="on")
    with c:
        events = ask(c, "How does the Signer sign a value?")
    report = done(events)["verification"]
    assert (report["total"], report["passed"], report["failed"]) == (1, 1, 0)
    assert steps(events)["verifier"]["detail"] == "checked 1 citation(s): 1 passed, 0 failed"
    assert done(events)["agents_used"][-1] == "verifier" and done(events)["route"][-1] == "verifier"
    assert len(model.calls) == 1, "the verifier makes no model call"


def test_a_failing_citation_is_flagged_and_the_answer_is_not_changed(built) -> None:
    c, _ = client(built, MIXED, citation_verifier="on")
    with c:
        events = ask(c, "How does the Signer sign a value?")
    report = done(events)["verification"]
    assert (report["total"], report["passed"], report["failed"]) == (2, 0, 2)
    failed = [i for i in report["items"] if not i["ok"]]
    assert any("file_missing" in i["reasons"] for i in failed)
    assert tokens(events).strip() == MIXED, "the visitor sees the model's own words, whole"


def test_the_trace_event_is_counts_only_and_the_report_holds_no_prose(built) -> None:
    c, _ = client(built, MIXED, citation_verifier="on")
    with c:
        events = ask(c, "How does the Signer sign a value?")
    assert set(steps(events)["verifier"]["data"]) == {"total", "passed", "failed", "identifiers_checked"}
    assert "nowhere" not in json.dumps(steps(events)["verifier"])


def test_done_citations_are_still_the_retrieved_list(built) -> None:
    c, _ = client(built, MIXED, citation_verifier="on")
    with c:
        events = ask(c, "How does the Signer sign a value?")
    early = next(e for e in events if e.get("stage") == "retrieved")
    assert [c_.split(" | ")[0] for c_ in done(events)["citations"]] == [
        f"{f['path']} (lines {f['start_line']}-{f['end_line']})" for f in early["files"]
    ]


def test_an_answer_with_no_citations_reports_none_to_check(built) -> None:
    c, _ = client(built, "I could not find that.", citation_verifier="on")
    with c:
        events = ask(c, "How does the Signer sign a value?")
    assert done(events)["verification"]["total"] == 0
    assert "no citations" in steps(events)["verifier"]["detail"]


def test_the_stored_history_is_the_unverified_answer(built) -> None:
    c, model = client(built, GOOD, citation_verifier="on")
    with c:
        ask(c, "How does the Signer sign a value?", session_id="b" * 32)
        ask(c, "How does the Serializer dump an object?", session_id="b" * 32)
    assert GOOD in "\n".join(t for _, t in model.calls[1])


@pytest.mark.parametrize("chat_mode", [LEGACY, "grounded"])
def test_the_setting_does_nothing_in_the_other_chat_modes(built, chat_mode) -> None:
    c, _ = client(built, GOOD, citation_verifier="on", chat_mode=chat_mode)
    with c:
        events = ask(c, "How does the Signer sign a value?")
    assert "verif" not in json.dumps(events).lower()
