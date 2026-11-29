"""The overview brief must not change any prompt it was not meant to change.

`tests/data/overview_prompts_golden.json` holds a hash of every prompt the model was sent, per
question, on each of the three repository chat paths (default, deep, grounded), for every question
in every question set and four follow-up conversations, two of which run the follow-up rewrite. It
was written by `tests/overview_prompt_harness.py --write` before any chat path read
CODEATLAS_OVERVIEW_BRIEF, so it is the prompts as they were.

* With the setting **off**, every prompt on every path must hash to the golden value.
* With the setting **on**, every prompt for a question whose standalone search question is not an
  overview question must hash to the golden value too.
"""

import json
import logging

import pytest

from codeatlas.services.qa.overview_detector import is_overview_question
from tests import overview_prompt_harness as harness

GOLDEN = json.loads(harness.GOLDEN.read_text("utf-8"))


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    logging.disable(logging.INFO)
    try:
        return {
            setting: harness.run_all(tmp_path_factory.mktemp(f"prompts-{setting}"), overview_brief=setting)
            for setting in ("off", "on")
        }
    finally:
        logging.disable(logging.NOTSET)


def test_the_golden_file_covers_every_question_and_every_path():
    expected = {key for key, _ in harness.all_questions()} | {f"follow-up:{n}" for n, _ in harness.FOLLOW_UPS}
    assert set(GOLDEN["paths"]) == set(harness.PATHS)
    for path in harness.PATHS:
        assert set(GOLDEN["paths"][path]) == expected
    assert len(expected) > 200


def test_the_follow_ups_really_ran_the_rewrite(runs):
    for path in harness.PATHS:
        for name, conversation in harness.FOLLOW_UPS:
            row = runs["off"][path][f"follow-up:{name}"]
            rewrites = [c for c in row["calls"] if any("Rewrite the user's last question" in m for _, m in c)]
            assert len(rewrites) == (1 if len(conversation) > 1 else 0), (path, name)


@pytest.mark.parametrize("path", harness.PATHS)
def test_with_the_setting_off_every_prompt_is_unchanged(runs, path):
    rows = runs["off"][path]
    bad = [f"{k}: {r['question']!r}" for k, r in rows.items() if r["digest"] != GOLDEN["paths"][path][k]]
    assert bad == [], f"{len(bad)} prompt(s) changed on the {path} path with the setting off"


@pytest.mark.parametrize("path", harness.PATHS)
def test_with_the_setting_on_every_non_overview_prompt_is_unchanged(runs, path):
    rows = runs["on"][path]
    checked = [k for k, r in rows.items() if not is_overview_question(r["standalone"])]
    bad = [f"{k}: {rows[k]['question']!r}" for k in checked if rows[k]["digest"] != GOLDEN["paths"][path][k]]
    assert len(checked) >= 150
    assert bad == [], f"{len(bad)} non-overview prompt(s) changed on the {path} path with the setting on"


def test_the_follow_up_that_reads_like_an_overview_question_is_judged_on_its_rewrite():
    """Raw "what does it do?" matches the detector; its rewrite about Signer does not."""
    assert is_overview_question("what does it do?")
    assert harness.standalone(["How does Signer.sign work?", "what does it do?"]) == "What does Signer.sign do?"
    assert not is_overview_question("What does Signer.sign do?")
    assert is_overview_question(harness.standalone(["what does this project do?"]))
    assert not is_overview_question("and the dependencies?")
    assert is_overview_question(harness.standalone(["How does Signer.sign work?", "and the dependencies?"]))
