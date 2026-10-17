"""Every route that takes a repository ID, discovered from the app, answering one sentence.

tests/test_session_expired.py lists its endpoints by hand, which is the right way to assert
what each of them does but the wrong way to notice a new one. This finds them instead: it
walks `app.routes`, reads each route's request body model, and keeps the ones with a `repo_id`
field. A route added later is in the list the moment it exists, and it either answers
`SESSION_EXPIRED` for an unknown ID or it has to be written into `EXEMPT` below with a reason.

The bodies are built from the models too, so a route with a new required field does not need
this file edited to keep passing - only a route that wants to answer differently does.
"""

from types import SimpleNamespace
from typing import get_args, get_origin

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from pydantic import BaseModel

from codeatlas.app.di import (
    get_agent_orchestrator,
    get_code_retriever,
    get_embedder,
    get_explain_service,
    get_llm_provider,
    get_repo_state_store,
)
from codeatlas.app.main import create_app
from codeatlas.controllers.repo_guard import SESSION_EXPIRED
from codeatlas.utils.config import AppConfig

CONFIG = AppConfig(
    embedding_provider="hash",
    embedding_model="",
    index_dir=".codeatlas/indexes",
    state_dir=".codeatlas/state",
    llm_provider="groq",
    llm_model="",
    llm_temperature=0.2,
    api_key=None,
    auth_enabled=False,
)

GONE = "indexed-before-the-restart"

# The one route that takes a repository ID and deliberately does not answer the sentence,
# with the reason it does not. Adding to this is the deliberate act the test exists to force:
# it is not a list of routes nobody got round to, it is a list of decisions.
EXEMPT = {
    ("POST", "/search"): (
        "Raw vector search never looks the repository up in the state store: it embeds the "
        "query and asks the index, which is the whole point of the endpoint (see the module "
        "docstring in search_controller.py). An unknown ID gets 200 with no results, and "
        "gating an index-level debug tool on something other than the index would be wrong."
    ),
}


class EmptyStateStore:
    """A server that has forgotten everything - which is what a restart leaves behind."""

    def get(self, repo_id: str):
        return None

    def list_repo_ids(self):
        return []


class Unused:
    """Anything reaching the model or the index is a guard that did not fire first."""

    def __getattr__(self, name: str):
        def fail(*args, **kwargs):
            raise AssertionError(f"{name} was called for a repository the server does not have")

        return fail


def _app():
    app = create_app(CONFIG)
    app.dependency_overrides[get_repo_state_store] = EmptyStateStore
    app.dependency_overrides[get_agent_orchestrator] = Unused
    app.dependency_overrides[get_llm_provider] = Unused
    app.dependency_overrides[get_explain_service] = Unused
    # /search is exempt and is still called below, so these two answer rather than refuse.
    app.dependency_overrides[get_embedder] = lambda: SimpleNamespace(embed_query=lambda q: [0.0])
    app.dependency_overrides[get_code_retriever] = lambda: SimpleNamespace(search=lambda *a, **k: [])
    return app


@pytest.fixture
def client() -> TestClient:
    return TestClient(_app())


def _body_model(route: APIRoute) -> type[BaseModel] | None:
    body_field = getattr(route, "body_field", None)
    model = getattr(body_field, "type_", None)
    return model if isinstance(model, type) and issubclass(model, BaseModel) else None


def routes_taking_a_repo_id(app) -> dict[tuple[str, str], type[BaseModel]]:
    """Every (method, path) whose request body has a `repo_id` field, and that body's model."""
    found: dict[tuple[str, str], type[BaseModel]] = {}
    for route in app.routes:
        if not isinstance(route, APIRoute):
            continue
        model = _body_model(route)
        if model is None or "repo_id" not in model.model_fields:
            continue
        for method in sorted(route.methods - {"HEAD", "OPTIONS"}):
            found[(method, route.path)] = model
    return found


def _placeholder(annotation):
    """Something a required field of this type will accept. Only the repo_id matters here."""
    if get_origin(annotation) is not None:  # str | None, list[str], ...
        args = [a for a in get_args(annotation) if a is not type(None)]
        return _placeholder(args[0]) if args else "x"
    if annotation is int:
        return 1
    if annotation is float:
        return 1.0
    if annotation is bool:
        return False
    if annotation is list:
        return []
    return "x"


def body_for(model: type[BaseModel], repo_id: str) -> dict:
    """The smallest body this model accepts, carrying `repo_id`.

    Built from the model rather than written out, so adding a required field to a request
    does not quietly turn one of these assertions into a 422 that passes for the wrong reason
    - which `test_no_route_answers_422` is here to catch if it ever does.
    """
    body = {name: _placeholder(field.annotation) for name, field in model.model_fields.items() if field.is_required()}
    body["repo_id"] = repo_id
    return body


APP = _app()
DISCOVERED = routes_taking_a_repo_id(APP)
ANSWERS_THE_SENTENCE = sorted(set(DISCOVERED) - set(EXEMPT))


# ---------- the discovery itself ----------


def test_the_routes_found_are_the_routes_classified() -> None:
    """A new route taking a repository ID lands in one of the two sets, or this fails."""
    assert set(DISCOVERED) == set(ANSWERS_THE_SENTENCE) | set(EXEMPT)


def test_the_known_repository_routes_are_all_here() -> None:
    """A floor under the discovery: if `_body_model` ever stops working it returns nothing,
    and a test over an empty list passes while asserting about no route at all."""
    assert set(DISCOVERED) >= {
        ("POST", "/ask"),
        ("POST", "/ask/stream"),
        ("POST", "/explain"),
        ("POST", "/generate-code"),
        ("POST", "/files"),
        ("POST", "/files/content"),
        ("POST", "/repo-overview"),
        ("POST", "/dependencies"),
        ("POST", "/dependencies/graph"),
        ("POST", "/search"),
    }
    assert len(ANSWERS_THE_SENTENCE) == 9


def test_every_exemption_is_a_route_that_exists() -> None:
    """An exemption for a route that was renamed or removed is a hole nobody is watching."""
    assert set(EXEMPT) <= set(DISCOVERED)
    for route, reason in EXEMPT.items():
        assert len(reason) > 40, f"{route} is exempt without a reason worth reading"


def test_a_route_with_no_body_is_not_in_the_list() -> None:
    """/repos and /healthz take no repository ID; /analyze-repo takes a URL, not an ID."""
    paths = {path for _, path in DISCOVERED}
    assert "/repos" not in paths
    assert "/healthz" not in paths
    assert "/analyze-repo" not in paths


# ---------- and what each one answers ----------


@pytest.mark.parametrize("method,path", ANSWERS_THE_SENTENCE)
def test_an_unknown_repository_gets_the_same_sentence(client: TestClient, method: str, path: str) -> None:
    response = client.request(method, path, json=body_for(DISCOVERED[(method, path)], GONE))
    assert response.status_code == 404, response.text
    assert response.json() == {"detail": SESSION_EXPIRED}


@pytest.mark.parametrize("method,path", ANSWERS_THE_SENTENCE)
def test_no_route_answers_422(client: TestClient, method: str, path: str) -> None:
    """The generated body really is valid: a 422 would mean the guard was never reached and
    the assertion above was about schema validation instead."""
    response = client.request(method, path, json=body_for(DISCOVERED[(method, path)], GONE))
    assert response.status_code != 422, response.text


def test_the_sentence_is_said_exactly_once_per_wording() -> None:
    """One string, from one place: the set of replies has a single element."""
    details = {
        client.json()["detail"]
        for client in (
            TestClient(_app()).request(method, path, json=body_for(DISCOVERED[(method, path)], GONE))
            for method, path in ANSWERS_THE_SENTENCE
        )
    }
    assert details == {SESSION_EXPIRED}


def test_the_streaming_route_still_answers_before_the_stream(client: TestClient) -> None:
    response = client.post("/ask/stream", json=body_for(DISCOVERED[("POST", "/ask/stream")], GONE))
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
    assert "data:" not in response.text


def test_the_exempt_route_answers_as_its_docstring_says(client: TestClient) -> None:
    """Named, so that the exemption is checked rather than only asserted about."""
    response = client.post("/search", json=body_for(DISCOVERED[("POST", "/search")], GONE))
    assert response.status_code == 200
    assert response.json() == {"results": []}
