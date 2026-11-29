"""Time the overview brief as it runs inside a chat request, on a pinned checkout. No model is called.

One fresh process per run. The checkout is indexed first (not timed), then `POST /ask/stream` is sent on
the default path with CODEATLAS_OVERVIEW_BRIEF=on and a recording fake model, twice: the first request
builds the brief (the per-process cache is empty), the second is served from the cache. The brief's own
stage, `overview_brief`, and the request's `total` are read from the `done` event's `timings_ms`.

    .venv/bin/python -W ignore scripts/time_overview_request.py --repo itsdangerous
    .venv/bin/python -W ignore scripts/time_overview_request.py --repo flask
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import eval_overview as eo  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from codeatlas.app.di import (  # noqa: E402
    get_agent_orchestrator,
    get_conversation_store,
    get_llm_provider,
    get_repo_state_store,
    get_retrieval_service,
)
from codeatlas.app.main import create_app  # noqa: E402
from codeatlas.services.agents.coding_mentor_agent import CodingMentorAgent  # noqa: E402
from codeatlas.services.agents.orchestration import AgentOrchestrator  # noqa: E402
from codeatlas.services.agents.planner_agent import PlannerAgent  # noqa: E402
from codeatlas.services.agents.retrieval_agent import RetrievalAgent  # noqa: E402
from codeatlas.services.memory.conversation import ConversationStore  # noqa: E402
from tests.overview_prompt_harness import CONFIG, RecordingModel, _Provider  # noqa: E402

QUESTION = "What does this project do?"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", choices=("itsdangerous", "flask"), required=True)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / ".codeatlas" / "eval-repos")
    args = parser.parse_args()
    logging.disable(logging.INFO)

    question_set = eo.load_overview_set(eo.QUESTIONS_DIR / f"{args.repo}.json")
    root = eo.find_checkout(question_set, args.cache_dir)
    repo_id = f"overview-{args.repo}"
    answers, *_ = eo.build_answers(root, repo_id, question_set.name, question_set.commit)

    model = RecordingModel()
    mentor = CodingMentorAgent(llm=model)
    orchestrator = AgentOrchestrator(
        planner=PlannerAgent(llm=model),
        retrieval_agent=RetrievalAgent(answer_service=answers),
        analyst_agent=mentor,
        mentor_agent=mentor,
        memory_agent=mentor,
    )

    class Store:
        def get(self, rid):
            return type("S", (), {"root_path": str(root)})() if rid == repo_id else None

        def has(self, rid):
            return rid == repo_id

    app = create_app(replace(CONFIG, overview_brief="on"))
    app.dependency_overrides[get_llm_provider] = lambda: _Provider(model)
    app.dependency_overrides[get_agent_orchestrator] = lambda: orchestrator
    app.dependency_overrides[get_retrieval_service] = lambda: answers
    app.dependency_overrides[get_repo_state_store] = Store
    app.dependency_overrides[get_conversation_store] = lambda: ConversationStore(4, 1500, 1800, 10)
    with TestClient(app) as client:
        for label in ("first request (builds the brief)", "second request (cache)"):
            response = client.post("/ask/stream", json={"repo_id": repo_id, "question": QUESTION})
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            timings = events[-1]["timings_ms"]
            brief = timings.get("overview_brief")
            print(f"{args.repo}: {label}: overview_brief {brief} ms, request total {timings.get('total')} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
