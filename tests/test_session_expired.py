"""The 404 a tab gets when the server no longer has the repository it is pointing at.

The index lives in the server process and `current_repo_id` lives in the browser, so the id
outlives the index: a restart - a free-tier sleep, a deploy - leaves a workspace whose every
chat and file request is for a repository that is gone. These tests pin what the server says
about it, and that the chat and the file list say the same thing in the same way.

tests/test_unknown_repo.py covers the other half of the guard: that none of this reaches the
language model. codementor-ui/lib/sessionExpired.test.ts reads the sentence out of
repo_guard.py and fails if the website's copy of it drifts.
"""

from types import SimpleNamespace

import networkx as nx
import pytest
from fastapi.testclient import TestClient

from codeatlas.app.di import (
    get_agent_orchestrator,
    get_explain_service,
    get_llm_provider,
    get_repo_state_store,
)
from codeatlas.app.main import create_app
from codeatlas.controllers.repo_guard import SESSION_EXPIRED
from codeatlas.models.parsed_repository import ParsedRepository
from codeatlas.models.source_file import SourceFile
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

KNOWN = "known-repo"
GONE = "indexed-before-the-restart"


class FakeStateStore:
    """One repository, so the "gone" and "still here" paths are the same code either way."""

    def get(self, repo_id: str):
        if repo_id != KNOWN:
            return None
        return SimpleNamespace(
            parsed_repo=ParsedRepository(
                repository_id=KNOWN,
                files=[SourceFile(path="src/app.py", language="python", size_bytes=6)],
                functions=[],
            ),
            import_graph=nx.DiGraph([("src/app.py", "src/db.py")]),
            root_path="",
        )


@pytest.fixture
def client() -> TestClient:
    app = create_app(CONFIG)
    app.dependency_overrides[get_repo_state_store] = FakeStateStore
    # Nothing here should reach any of these; a call would be a TypeError, not a silent pass.
    app.dependency_overrides[get_agent_orchestrator] = lambda: None
    app.dependency_overrides[get_llm_provider] = lambda: None
    app.dependency_overrides[get_explain_service] = lambda: None
    return TestClient(app)


# Every endpoint that takes a repo_id and guards it: the chat paths, the file paths, and the
# two panels beside them. tests/test_repo_id_routes.py discovers this list from the app itself
# rather than restating it, so a new route cannot quietly answer with a wording of its own.
GUARDED = [
    ("/ask", {"question": "what does this do?"}),
    ("/ask/stream", {"question": "what does this do?"}),
    ("/explain", {"node_id": "src/app.py:1-5"}),
    ("/generate-code", {"prompt": "add a test"}),
    ("/files", {}),
    ("/files/content", {"file_path": "src/app.py"}),
    ("/repo-overview", {}),
    ("/dependencies/graph", {}),
    ("/dependencies", {"node_id": "src/app.py"}),
]


# ---------- the message ----------


def test_the_message_says_what_happened_and_what_to_do() -> None:
    assert SESSION_EXPIRED == "This session expired, please index the repository again."


def test_the_message_is_for_a_visitor_not_an_operator() -> None:
    """No status code, no identifier, no mention of the server's internals."""
    for jargon in ("404", "repo_id", "index_dir", "state", "None", "restart", "localStorage"):
        assert jargon not in SESSION_EXPIRED


# ---------- what every guarded endpoint answers ----------


@pytest.mark.parametrize("path,body", GUARDED)
def test_a_repository_the_server_no_longer_has_gets_the_message(client: TestClient, path: str, body: dict) -> None:
    response = client.post(path, json={**body, "repo_id": GONE})
    assert response.status_code == 404
    assert response.json() == {"detail": SESSION_EXPIRED}


def test_the_chat_and_the_file_list_say_exactly_the_same_thing(client: TestClient) -> None:
    """The website matches on the whole sentence, so one endpoint wording it differently
    would be an endpoint whose failure offers no way out."""
    details = {client.post(path, json={**body, "repo_id": GONE}).json()["detail"] for path, body in GUARDED}
    assert details == {SESSION_EXPIRED}


def test_the_404_arrives_before_any_stream_event(client: TestClient) -> None:
    """A 200 with an error event inside it would be a stream the browser has to parse to
    discover it failed, and `response.ok` on the website would be true."""
    response = client.post("/ask/stream", json={"question": "q", "repo_id": GONE})
    assert response.status_code == 404
    assert response.headers["content-type"].startswith("application/json")
    assert "data:" not in response.text
    assert response.json() == {"detail": SESSION_EXPIRED}


# ---------- what it does not cover ----------


def test_a_repository_that_is_still_here_is_served(client: TestClient) -> None:
    response = client.post("/files", json={"repo_id": KNOWN})
    assert response.status_code == 200
    # No root_path on this state, so the controller's fallback names the file rather than
    # the path it was stored under; what matters here is that it answered at all.
    assert [f["path"] for f in response.json()["files"]] == ["app.py"]


def test_a_missing_file_in_a_live_repository_is_still_a_missing_file(client: TestClient) -> None:
    """Both are 404s from the same endpoint, and only one of them is fixed by re-indexing."""
    response = client.post("/files/content", json={"repo_id": KNOWN, "file_path": "nope.py"})
    assert response.status_code == 404
    assert response.json() == {"detail": "File not found"}


def test_a_missing_node_in_a_live_repository_is_still_a_missing_node(client: TestClient) -> None:
    """The same shape again on /dependencies: the repository is here, the node is not."""
    response = client.post("/dependencies", json={"repo_id": KNOWN, "node_id": "nope.py"})
    assert response.status_code == 404
    assert response.json() == {"detail": "Node not found"}


@pytest.mark.parametrize("path", ["/repo-overview", "/dependencies/graph"])
def test_the_two_panels_are_served_for_a_live_repository(client: TestClient, path: str) -> None:
    """The guard replaced a lookup these two were already doing; they still answer."""
    assert client.post(path, json={"repo_id": KNOWN}).status_code == 200
