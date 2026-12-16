"""Records the `agents` mode's event streams and prompts, with no model, for the byte-identity test.

    .venv/bin/python -m tests.agents_events_recorder --write

writes tests/data/agents_events_golden.json. It was first written BEFORE the feedback edges
existed, so it is the streams and prompts as they were: with the master setting off, every event
the browser would be sent and every prompt the model would be given must equal it. Only the two
measured-time fields are dropped, because they differ on every run.
"""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tests import overview_prompt_harness as harness
from tests.test_agents_pipeline import ask, make_client

GOLDEN = Path(__file__).resolve().parent / "data" / "agents_events_golden.json"

GOOD = "`sign` is defined in pkg/signer.py (lines 6-7)."
MIXED = (
    "`sign` is in pkg/signer.py (lines 6-7). See pkg/missing.py (lines 1-2) and `nowhere` at pkg/signer.py (lines 6-7)."
)
# (name, the answer the fake mentor gives, config changes)
SCENARIOS = {
    "verifier-off": (GOOD, {}),
    "verifier-on-good": (GOOD, {"citation_verifier": "on"}),
    "verifier-on-hard-failure": (MIXED, {"citation_verifier": "on"}),
}
FOLLOW_UP = ["How does the Signer sign a value?", "what does it do?"]
SESSION = "b" * 32


class Scripted(harness.RecordingModel):
    """Records like the harness model; answers with `reply` unless it is asked to rewrite a question."""

    reply: str = GOOD

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        result = super()._generate(messages, stop, run_manager, **kwargs)
        if "Rewrite the user's last question" in "\n".join(str(m.content) for m in messages):
            return result
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])


def questions() -> list[str]:
    every = [question for _, question in harness.all_questions()]
    return [*every[::25], FOLLOW_UP[0]]


def stable(events: list[dict]) -> list[dict]:
    """The events without the measured-time fields."""
    out = []
    for event in events:
        event = dict(event)
        event.pop("ms", None)
        event.pop("timings_ms", None)
        out.append(event)
    return out


def digest(model) -> str:
    return hashlib.sha256(json.dumps(model.calls).encode("utf-8")).hexdigest()


def record(built, name: str, answer: str, changes: dict) -> dict:
    """Every question of the set, plus a follow-up conversation, under one scenario."""
    out: dict = {}
    for index, question in enumerate(questions()):
        model = Scripted(reply=answer)
        client, _ = make_client(built, model=model, **changes)
        with client:
            events = ask(client, question)
        out[f"q{index}"] = {"events": stable(events), "prompts": digest(model), "calls": len(model.calls)}
    model = Scripted(reply=answer)
    client, _ = make_client(built, model=model, **changes)
    with client:
        followed = [stable(ask(client, q, session_id=SESSION)) for q in FOLLOW_UP]
    out["follow-up"] = {"events": followed, "prompts": digest(model), "calls": len(model.calls)}
    return out


def record_all(base: Path) -> dict:
    built = harness.build_repository(base)
    return {name: record(built, name, answer, changes) for name, (answer, changes) in SCENARIOS.items()}


def main() -> int:
    if "--write" not in sys.argv:
        print(__doc__)
        return 2
    with tempfile.TemporaryDirectory() as tmp:
        data = record_all(Path(tmp))
    GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {GOLDEN}: {sum(len(v) for v in data.values())} recordings")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
