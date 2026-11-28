"""The liveness probe: 200 for GET and for HEAD, open, and as close to free as a route gets.

A platform asks this every few seconds and restarts the container when it stops answering, so
the two things worth pinning are that it answers both methods without a credential, and that
it cannot start failing for a reason unrelated to the process being alive. The second is what
the "no dependencies, no parameters, no state" tests are for: the route is cheap because there
is nothing in it, and a dependency added later is what would quietly change that.
"""

from dataclasses import replace

import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

from codeatlas.app.main import create_app
from codeatlas.controllers.health_controller import HEALTH_BODY, HEALTH_PATH
from codeatlas.utils.config import AppConfig

KEY = "test-admin-key"

CONFIG = AppConfig(
    embedding_provider="hash",
    embedding_model="",
    index_dir=".codeatlas/indexes",
    state_dir=".codeatlas/state",
    llm_provider="groq",
    llm_model="",
    llm_temperature=0.2,
    api_key=KEY,
    auth_enabled=True,
)


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app(CONFIG))


def _route(app) -> APIRoute:
    found = [r for r in app.routes if getattr(r, "path", None) == HEALTH_PATH]
    assert len(found) == 1, "the probe is one route, not one per method"
    return found[0]


# ---------- it answers ----------


def test_get_is_200_with_a_tiny_plain_body(client: TestClient) -> None:
    response = client.get(HEALTH_PATH)
    assert response.status_code == 200
    assert response.text == HEALTH_BODY
    assert response.headers["content-type"].startswith("text/plain")


def test_head_is_200_too(client: TestClient) -> None:
    """Several platforms probe with HEAD, and FastAPI adds no HEAD of its own for a GET
    route - without it declared, a healthy server answers a probe with 405."""
    response = client.head(HEALTH_PATH)
    assert response.status_code == 200
    assert response.content == b""


def test_both_methods_are_declared_on_the_route() -> None:
    assert _route(create_app(CONFIG)).methods == {"GET", "HEAD"}


# ---------- without a credential ----------


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_no_key_is_needed_even_with_auth_on(client: TestClient, method: str) -> None:
    assert client.request(method, HEALTH_PATH).status_code == 200


@pytest.mark.parametrize("method", ["GET", "HEAD"])
def test_it_answers_when_no_key_is_configured_at_all(method: str) -> None:
    """The admin routes fail closed with a 503 in this configuration. A probe that did the
    same would have the platform restarting a server whose only fault is an unset variable."""
    client = TestClient(create_app(replace(CONFIG, api_key=None)))
    assert client.request(method, HEALTH_PATH).status_code == 200


def test_a_wrong_key_is_ignored_rather_than_rejected(client: TestClient) -> None:
    assert client.get(HEALTH_PATH, headers={"X-API-Key": "wrong"}).status_code == 200


# ---------- and costs nothing ----------


def test_the_route_has_no_dependencies() -> None:
    """No auth check, no rate limit, nothing to resolve per request."""
    route = _route(create_app(CONFIG))
    assert route.dependant.dependencies == []
    assert route.dependencies == []


def test_the_handler_takes_no_parameters() -> None:
    """A Request or a config parameter is how reading state gets in; there is nowhere to put one."""
    import inspect

    from codeatlas.controllers.health_controller import healthz

    assert inspect.signature(healthz).parameters == {}


def test_it_reports_nothing_about_the_server(client: TestClient) -> None:
    """Not a status page. No version, no counts, no repository ids, no settings."""
    body = client.get(HEALTH_PATH).text
    assert body == "ok"
    assert len(body) < 16


def test_it_does_not_touch_the_repository_state(client: TestClient) -> None:
    """The probe answers the same whether or not anything has ever been indexed, and asking
    it does not create or load the store."""
    app = client.app
    before = dict(app.state.__dict__)
    assert client.get(HEALTH_PATH).status_code == 200
    assert dict(app.state.__dict__) == before


def test_answering_repeatedly_changes_nothing(client: TestClient) -> None:
    """No counter, no cache, no rate-limit bucket: the hundredth probe is the first one."""
    responses = [client.get(HEALTH_PATH) for _ in range(100)]
    assert {r.status_code for r in responses} == {200}
    assert {r.text for r in responses} == {HEALTH_BODY}
