"""Every prompt the three repository chat paths send to the model, for every question set.

Used by tests/test_overview_prompt_identity.py to prove that the overview brief changes no prompt
it should not. Each question is sent through `POST /ask/stream` on a real app, over a real hash
index of a small repository written to a temporary folder, with a recording fake model. Every
message the model receives in that request (rewrite, planner, mentor or grounded call) is joined
into one transcript and hashed.

The golden file `tests/data/overview_prompts_golden.json` was written by this module **before any
chat path read the overview setting** (`--write`), so it is today's prompts, not a copy of the
code under test:

    .venv/bin/python -m tests.overview_prompt_harness --write

The repository sits under `.codeatlas/repos/<id>/` inside the temporary folder, as a real clone
does, so snippet paths are shown relative and the transcripts do not depend on where the
temporary folder is. Backslashes are folded to slashes and line endings are written as `\\n`, so
the hashes are the same on Windows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from fastapi.testclient import TestClient
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from codeatlas.app.di import (
    get_agent_orchestrator,
    get_conversation_store,
    get_llm_provider,
    get_repo_state_store,
    get_retrieval_service,
)
from codeatlas.app.main import create_app
from codeatlas.models.function_node import FunctionNode
from codeatlas.models.parsed_repository import ParsedRepository
from codeatlas.models.repository import Repository
from codeatlas.models.source_file import SourceFile
from codeatlas.services.agents.coding_mentor_agent import CodingMentorAgent
from codeatlas.services.agents.orchestration import AgentOrchestrator
from codeatlas.services.agents.planner_agent import PlannerAgent
from codeatlas.services.agents.retrieval_agent import RetrievalAgent
from codeatlas.services.memory.conversation import ConversationStore
from codeatlas.services.qa.answer_service import AnswerService, RetrievalSettings
from codeatlas.services.qa.grounded_chat import GROUNDED, LEGACY
from codeatlas.services.retrieval.faiss_retriever import FaissCodeRetriever
from codeatlas.services.retrieval.hash_embedder import HashEmbeddingService
from codeatlas.services.retrieval.indexing import CodeIndexService
from codeatlas.utils.config import AppConfig

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "tests" / "data" / "overview_prompts_golden.json"
REPO = "repo-overview-1"
PATHS = ("default", "deep", "grounded")

CONFIG = AppConfig(
    embedding_provider="hash",
    embedding_model="",
    index_dir=".codeatlas/indexes",
    state_dir=".codeatlas/state",
    llm_provider="none",
    llm_model="",
    llm_temperature=0.2,
    api_key=None,
    auth_enabled=False,
    # Over a thousand requests in a few seconds; the limiter is not what is under test.
    llm_per_client_per_minute=1_000_000,
    llm_global_per_minute=1_000_000,
)

FILES = {
    "README.md": "# Tokens\n\nSign values so they cannot be changed in transit, and check them later.\n",
    "pyproject.toml": '[project]\nname = "tokens"\ndependencies = ["hashlib-compat", "click"]\n',
    "pkg/__init__.py": "from .signer import Signer\nfrom .serializer import Serializer\n",
    "pkg/exc.py": "class BadSignature(Exception):\n    pass\n\n\nclass BadTimeSignature(BadSignature):\n    pass\n",
    "pkg/encoding.py": "import base64\n\n\ndef want_bytes(s):\n    return s if isinstance(s, bytes) else s.encode()\n",
    "pkg/signer.py": (
        "from .encoding import want_bytes\nfrom .exc import BadSignature\n\n\nclass Signer:\n"
        "    def sign(self, value):\n        return want_bytes(value) + b'.sig'\n\n"
        "    def unsign(self, value):\n        if not value.endswith(b'.sig'):\n"
        "            raise BadSignature('no signature')\n        return value[:-4]\n"
    ),
    "pkg/timed.py": (
        "from .exc import BadTimeSignature\nfrom .signer import Signer\n\n\nclass TimestampSigner(Signer):\n"
        "    def unsign(self, value, max_age=None):\n        if max_age is not None and max_age < 0:\n"
        "            raise BadTimeSignature('expired')\n        return super().unsign(value)\n"
    ),
    "pkg/serializer.py": (
        "import json\n\nfrom .encoding import want_bytes\nfrom .signer import Signer\n\n\nclass Serializer:\n"
        "    def dumps(self, obj):\n        return Signer().sign(json.dumps(obj))\n\n"
        "    def loads(self, s):\n        return json.loads(Signer().unsign(want_bytes(s)))\n"
    ),
}

FUNCTIONS = [
    ("pkg/signer.py", "sign", 6, 7),
    ("pkg/signer.py", "unsign", 9, 12),
    ("pkg/timed.py", "unsign", 6, 9),
    ("pkg/serializer.py", "dumps", 8, 9),
    ("pkg/serializer.py", "loads", 11, 12),
    ("pkg/encoding.py", "want_bytes", 4, 5),
]

# The follow-up the rewrite turns each short question into. A follow-up not listed is rewritten to
# itself, which still exercises the rewrite call.
REWRITES = {
    "what does it do?": "What does Signer.sign do?",
    "and the dependencies?": "What does this project depend on?",
}

# (name, [questions in one conversation]). The last question's transcript is the one that counts.
FOLLOW_UPS = [
    ("rewrite to a code question", ["How does Signer.sign work?", "what does it do?"]),
    ("rewrite to an overview question", ["How does Signer.sign work?", "and the dependencies?"]),
    ("overview as the first question", ["what does this project do?"]),
    ("overview, then a code follow-up", ["what does this project do?", "what does it do?"]),
]


def standalone(conversation: list[str]) -> str:
    """The question search sees for the last turn: the rewrite for a follow-up, else the question."""
    from codeatlas.services.memory.conversation import Turn
    from codeatlas.services.qa.followup import needs_rewrite

    last = conversation[-1]
    history = [Turn(question=q, answer="An answer.") for q in conversation[:-1]]
    return REWRITES.get(last, last) if needs_rewrite(last, history) else last


class RecordingModel(BaseChatModel):
    """Records every prompt it is sent and answers deterministically. Never reaches a provider."""

    state: Any = None

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.state = SimpleNamespace(calls=[])

    @property
    def calls(self) -> list[list[tuple[str, str]]]:
        return self.state.calls

    @property
    def _llm_type(self) -> str:
        return "overview-recording"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.state.calls.append([(type(m).__name__, str(m.content)) for m in messages])
        text = "\n".join(str(m.content) for m in messages)
        if "Rewrite the user's last question" in text:
            last = text.rsplit("Last question: ", 1)[-1].strip()
            content = REWRITES.get(last, last)
        else:
            content = "An answer."
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])


class _Provider:
    def __init__(self, model) -> None:
        self._model = model

    def get_chat_model(self):
        return self._model


class _Store:
    def __init__(self, root: Path) -> None:
        self._state = SimpleNamespace(root_path=str(root))

    def get(self, repo_id):
        return self._state if repo_id == REPO else None

    def has(self, repo_id):
        return repo_id == REPO


def build_repository(base: Path) -> tuple[Path, AnswerService]:
    """The small repository under base/.codeatlas/repos/<id>/, indexed with the hash embedder."""
    root = base / ".codeatlas" / "repos" / REPO
    sources, functions = [], []
    for relative, text in FILES.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
        if relative.endswith(".py"):
            sources.append(SourceFile(path=str(path), language="python", size_bytes=len(text)))
    for relative, name, start, end in FUNCTIONS:
        path = root / relative
        functions.append(
            FunctionNode(name=name, file_path=str(path), start_line=start, end_line=end, signature=f"def {name}():")
        )
    repository = Repository(
        repo_id=REPO, name="tokens", url="u", root_path=str(root), ingested_at=datetime.now(UTC), commit="c"
    )
    parsed = ParsedRepository(repository_id=REPO, files=sources, functions=functions)
    embedder = HashEmbeddingService(subtokens=True)
    retriever = FaissCodeRetriever()
    CodeIndexService(embedder=embedder, retriever=retriever).index_repository(repository, parsed)
    answers = AnswerService(
        retriever=retriever,
        embedder=embedder,
        llm=None,
        settings=RetrievalSettings(candidates=20, rerank_weight=1.0, drop_stopwords=True),
    )
    return root, answers


class Harness:
    """One app per (path, setting), reused for every question; a fresh model call log per request."""

    def __init__(self, base: Path) -> None:
        self.base = base
        self.root, self.answers = build_repository(base)

    def client(self, path: str, overview_brief: str = "off"):
        model = RecordingModel()
        mode = GROUNDED if path == "grounded" else LEGACY
        config = replace(CONFIG, chat_mode=mode, overview_brief=overview_brief)
        mentor = CodingMentorAgent(llm=model)
        orchestrator = AgentOrchestrator(
            planner=PlannerAgent(llm=model),
            retrieval_agent=RetrievalAgent(answer_service=self.answers),
            analyst_agent=mentor,
            mentor_agent=mentor,
            memory_agent=mentor,
        )
        store = ConversationStore(max_turns=4, max_tokens=1500, ttl_seconds=1800, max_sessions=100)
        app = create_app(config)
        app.dependency_overrides[get_llm_provider] = lambda: _Provider(model)
        app.dependency_overrides[get_agent_orchestrator] = lambda: orchestrator
        app.dependency_overrides[get_retrieval_service] = lambda: self.answers
        state = _Store(self.root)
        app.dependency_overrides[get_repo_state_store] = lambda: state
        app.dependency_overrides[get_conversation_store] = lambda: store
        return TestClient(app), model

    @staticmethod
    def ask(client, model, path: str, question: str, session_id: str | None = None) -> dict:
        """One request. Returns the transcript of every model call it made, and its events."""
        before = len(model.calls)
        body: dict = {"repo_id": REPO, "question": question}
        if path == "deep":
            body["mode"] = "deep"
        if session_id:
            body["session_id"] = session_id
        response = client.post("/ask/stream", json=body)
        if response.status_code != 200:
            raise RuntimeError(f"{path}: {question!r} answered {response.status_code}")
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        if not events or events[-1].get("type") != "done":
            raise RuntimeError(f"{path}: {question!r} did not end with a done event: {events[-1:]}")
        return {"calls": model.calls[before:], "events": events}


def transcript(calls: list[list[tuple[str, str]]]) -> str:
    text = "\n\x1e\n".join("\n\x1f\n".join(f"{role}:{content}" for role, content in call) for call in calls)
    return text.replace("\r\n", "\n").replace("\\", "/")


def digest(calls) -> str:
    return hashlib.sha256(transcript(calls).encode("utf-8")).hexdigest()


def question_sets() -> list[tuple[str, str, list[str]]]:
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_overview_detector

    return eval_overview_detector.question_sets()


def all_questions() -> list[tuple[str, str]]:
    """(key, question) for every question in every set, each distinct text once."""
    seen: dict[str, str] = {}
    for name, _expected, questions in question_sets():
        for question in questions:
            seen.setdefault(question, f"{name}:{len(seen)}")
    return [(key, question) for question, key in seen.items()]


def run_all(base: Path, overview_brief: str = "off") -> dict[str, dict[str, Any]]:
    """{path: {key: {"digest", "calls", "events"}}} for every question and every follow-up."""
    harness = Harness(base)
    out: dict[str, dict[str, Any]] = {}
    for path in PATHS:
        client, model = harness.client(path, overview_brief)
        results: dict[str, Any] = {}
        with client:
            for key, question in all_questions():
                result = harness.ask(client, model, path, question)
                results[key] = {
                    "question": question,
                    "standalone": question,
                    "digest": digest(result["calls"]),
                    **result,
                }
            for index, (name, conversation) in enumerate(FOLLOW_UPS):
                session = f"follow-up-{path}-{index}"
                for question in conversation:
                    result = harness.ask(client, model, path, question, session_id=session)
                key = f"follow-up:{name}"
                results[key] = {
                    "question": conversation[-1],
                    "standalone": standalone(conversation),
                    "digest": digest(result["calls"]),
                    **result,
                }
        out[path] = results
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write the golden file from the current code")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="overview-prompts-") as folder:
        results = run_all(Path(folder))
    golden = {
        "note": (
            "sha256 of every prompt sent to the model per question, per chat path, written by "
            "tests/overview_prompt_harness.py --write before any chat path read CODEATLAS_OVERVIEW_BRIEF."
        ),
        "paths": {path: {key: r["digest"] for key, r in rows.items()} for path, rows in results.items()},
        "questions": {key: r["question"] for key, r in results["default"].items()},
    }
    counts = {path: len(rows) for path, rows in golden["paths"].items()}
    if args.write:
        GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        GOLDEN.write_text(json.dumps(golden, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {GOLDEN.relative_to(ROOT)}: {counts}")
    else:
        print(counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
