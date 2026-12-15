"""The `agents` chat mode over a real index with a recording fake model: nothing reaches a provider.

What is pinned: one model call per question (two with a follow-up rewrite), no summary or
phrasing call anywhere, the analyst's facts only when it found something, memory only with
history, and the mentor's prompt holding exactly the snippets that are cited. With no facts and
no history the one prompt is **the default path's prompt**, byte for byte, which is checked against
the golden file rather than restated here.
"""

import json
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from codeatlas.app.di import (
    get_agent_orchestrator,
    get_conversation_store,
    get_llm_provider,
    get_repo_state_store,
    get_retrieval_service,
)
from codeatlas.app.main import create_app
from codeatlas.services.agents.coding_mentor_agent import CodingMentorAgent
from codeatlas.services.agents.orchestration import AgentOrchestrator
from codeatlas.services.agents.planner_agent import PlannerAgent
from codeatlas.services.agents.repo_analyst_agent import RepoAnalystAgent, matches_a_pattern
from codeatlas.services.agents.retrieval_agent import RetrievalAgent
from codeatlas.services.memory.conversation import ConversationStore
from codeatlas.services.qa.grounded_chat import AGENTS, LEGACY
from tests import overview_prompt_harness as harness

SESSION = "a" * 32


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    return harness.build_repository(tmp_path_factory.mktemp("agents-mode"))


def make_client(built, model=None, **config_changes):
    root, answers = built
    model = model or harness.RecordingModel()
    config = replace(harness.CONFIG, **{"chat_mode": AGENTS, **config_changes})
    state = harness._Store(root)
    orchestrator = AgentOrchestrator(
        planner=PlannerAgent(llm=model),
        retrieval_agent=RetrievalAgent(answer_service=answers),
        analyst_agent=RepoAnalystAgent(state_store=state, llm=None),
        mentor_agent=CodingMentorAgent(llm=model),
        memory_agent=CodingMentorAgent(llm=model),
    )
    app = create_app(config)
    store = ConversationStore(max_turns=4, max_tokens=1500, ttl_seconds=1800, max_sessions=100)
    app.dependency_overrides[get_llm_provider] = lambda: harness._Provider(model)
    app.dependency_overrides[get_agent_orchestrator] = lambda: orchestrator
    app.dependency_overrides[get_retrieval_service] = lambda: answers
    app.dependency_overrides[get_repo_state_store] = lambda: state
    app.dependency_overrides[get_conversation_store] = lambda: store
    return TestClient(app), model


@pytest.fixture
def env(built):
    client, model = make_client(built)
    with client:
        yield client, model


def ask(client, question, **body):
    response = client.post("/ask/stream", json={"repo_id": harness.REPO, "question": question, **body})
    assert response.status_code == 200, response.text
    return [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]


def steps(events):
    return {e["name"]: e for e in events if e["type"] == "agent"}


def done(events):
    assert events[-1]["type"] == "done"
    return events[-1]


def prompts(model):
    return ["\n".join(text for _, text in call) for call in model.calls]


# ---------------------------------------------------------------- one call


def test_a_plain_question_makes_exactly_one_model_call(env) -> None:
    client, model = env
    events = ask(client, "How does the Signer sign a value?")
    assert len(model.calls) == 1
    assert done(events)["model_calls"] == 1
    # The one call is the mentor's: no summary, no planner, no phrasing.
    assert "Code snippets:" in prompts(model)[0] and "Rewrite the user's last question" not in prompts(model)[0]


def test_the_steps_arrive_in_the_fixed_route_order(env) -> None:
    client, _ = env
    events = ask(client, "How does the Signer sign a value?")
    assert [e["name"] for e in events if e["type"] == "agent"] == ["memory", "retrieval", "analyst", "mentor"]
    assert events[0]["route"] == ["memory", "retrieval", "analyst", "mentor"]
    assert done(events)["route"] == events[0]["route"]


def test_a_skipped_step_is_reported_and_is_not_in_agents_used(env) -> None:
    client, _ = env
    events = ask(client, "How does the Signer sign a value?")
    got = steps(events)
    assert (got["memory"]["status"], got["analyst"]["status"]) == ("skipped", "skipped")
    assert (got["retrieval"]["status"], got["mentor"]["status"]) == ("ran", "ran")
    assert done(events)["agents_used"] == ["retrieval", "mentor"]


def test_every_step_carries_measured_numbers_and_no_visitor_text(env) -> None:
    client, _ = env
    question = "How does the zzmarkerzz Signer sign a value?"
    events = ask(client, question)
    for e in (e for e in events if e["type"] == "agent"):
        assert set(e) == {"type", "name", "status", "detail", "ms", "calls", "data"}
        assert isinstance(e["ms"], int) and e["calls"] in (0, 1)
    assert "zzmarkerzz" not in json.dumps([e for e in events if e["type"] in ("agent", "status")])


# ---------------------------------------------------------------- the mentor reads what is cited


def test_the_early_file_list_the_prompt_and_the_citations_are_one_list(env) -> None:
    client, model = env
    events = ask(client, "How does the Signer sign a value?")
    early = next(e for e in events if e.get("stage") == "retrieved")
    cited = done(events)["citations"]
    assert [f"{f['path']} (lines {f['start_line']}-{f['end_line']})" for f in early["files"]] == [
        c.split(" | ")[0] for c in cited
    ]
    prompt = prompts(model)[0]
    assert all(c.split(" | ")[0] in prompt for c in cited)
    assert steps(events)["retrieval"]["data"]["files"] == early["files"]


# ---------------------------------------------------------------- the analyst


def test_a_structural_question_with_an_answer_adds_facts_and_still_one_call(env) -> None:
    client, model = env
    events = ask(client, "who calls want_bytes?")
    assert steps(events)["analyst"]["status"] == "ran" and steps(events)["analyst"]["data"]["facts"] > 0
    assert len(model.calls) == 1 and "Structural facts (exact, computed from the code):" in prompts(model)[0]
    assert done(events)["agents_used"] == ["retrieval", "analyst", "mentor"]


def test_a_structural_question_with_no_answer_adds_nothing(env) -> None:
    client, model = env
    events = ask(client, "who calls nonexistent_function?")
    assert steps(events)["analyst"]["status"] == "skipped"
    assert "Structural facts (exact, computed from the code):" not in prompts(model)[0] and len(model.calls) == 1


# ---------------------------------------------------------------- memory


def test_history_is_used_without_a_rewrite_when_the_question_stands_alone(env) -> None:
    client, model = env
    ask(client, "How does the Signer sign a value?", session_id=SESSION)
    events = ask(client, "How does the Serializer dump an object?", session_id=SESSION)
    assert steps(events)["memory"]["status"] == "ran" and steps(events)["memory"]["calls"] == 0
    assert len(model.calls) == 2 and "Earlier in this conversation:" in prompts(model)[1]
    assert done(events)["agents_used"][0] == "memory"


def test_a_follow_up_costs_exactly_one_more_call_and_names_it(env) -> None:
    client, model = env
    ask(client, "How does the Signer sign a value?", session_id=SESSION)
    before = len(model.calls)
    events = ask(client, "what does it do?", session_id=SESSION)
    assert len(model.calls) - before == 2
    assert steps(events)["memory"]["calls"] == 1 and done(events)["model_calls"] == 2
    assert any("rewritten as" in s for s in done(events)["reasoning_steps"])


def test_the_answer_goes_back_into_the_history(env) -> None:
    client, model = env
    ask(client, "How does the Signer sign a value?", session_id=SESSION)
    ask(client, "How does the Serializer dump an object?", session_id=SESSION)
    assert "An answer." in prompts(model)[1]


# ---------------------------------------------------------------- nothing else moved


def test_deep_mode_is_unchanged_on_an_agents_server(env) -> None:
    client, _ = env
    events = ask(client, "How does the Signer sign a value?", mode="deep")
    assert [e["name"] for e in events if e["type"] == "agent"][0] == "planner"
    assert "status" not in {e.get("status") for e in events if e["type"] == "agent"}


def test_a_legacy_server_never_enters_the_agents_branch(built) -> None:
    client, model = make_client(built, chat_mode=LEGACY)
    with client:
        events = ask(client, "How does the Signer sign a value?")
    assert all("route" not in e for e in events) and "model_calls" not in events[-1]


GOLDEN = json.loads(harness.GOLDEN.read_text("utf-8"))


def test_with_no_facts_and_no_history_the_prompt_is_the_default_paths_prompt(built) -> None:
    """Checked against the golden file, over every question whose analyst has nothing to say."""
    client, model = make_client(built)
    checked = 0
    with client:
        for key, question in harness.all_questions():
            if matches_a_pattern(question):
                continue
            before = len(model.calls)
            ask(client, question)
            assert harness.digest(model.calls[before:]) == GOLDEN["paths"]["default"][key], question
            checked += 1
    assert checked >= 150
