"""The overview brief must not change any prompt it was not meant to change.

`tests/data/overview_prompts_golden.json` holds a hash of every prompt the model was sent, per
question, on each of the three repository chat paths (default, deep, grounded), for every question
in every question set and four follow-up conversations, two of which run the follow-up rewrite. It
was written by `tests/overview_prompt_harness.py --write` before any chat path read
CODEATLAS_OVERVIEW_BRIEF, so it is the prompts as they were.

* With the setting **off**, every prompt on every path must hash to the golden value.
* With the setting **on**, every prompt for a question whose standalone search question is not an
  overview question must hash to the golden value too; and every overview question's last prompt
  carries the framed brief once, holds at most two snippets, and those are exactly the citations,
  the top of today's list, and (on the default and grounded paths) the early file list.
"""

import json
import logging
import re

import pytest

from codeatlas.services.qa.grounded_chat import OVERVIEW_SYSTEM_NOTE, STAGE_RETRIEVED, SYSTEM_PROMPT
from codeatlas.services.qa.overview_brief import HEADER, README_OPEN
from codeatlas.services.qa.overview_context import OVERVIEW_CLOSE, OVERVIEW_OPEN, OVERVIEW_SNIPPETS, REASONING_STEP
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


# ---- with the setting on, what an overview question gets -------------------------------------

LOCATION = re.compile(r"([^\s\[\]]+ \(lines \d+-\d+\))")


def _overview_rows(runs, path):
    rows = runs["on"][path]
    return {k: r for k, r in rows.items() if is_overview_question(r["standalone"])}


def _final_prompt(row) -> str:
    """Every message of the last model call: the mentor's or the grounded one."""
    return "\n".join(content for _, content in row["calls"][-1])


@pytest.mark.parametrize("path", harness.PATHS)
def test_every_overview_prompt_changes_and_carries_the_framed_brief_once(runs, path):
    rows = _overview_rows(runs, path)
    assert len(rows) >= 30
    for key, row in rows.items():
        assert row["digest"] != GOLDEN["paths"][path][key], key
        prompt = _final_prompt(row)
        assert prompt.count(OVERVIEW_OPEN) == 1, key
        assert prompt.count(HEADER) == 1, key
        assert prompt.index(OVERVIEW_OPEN) < prompt.index(HEADER) < prompt.index(OVERVIEW_CLOSE), key
        # Only the last call carries it; the rewrite and the planner see what they always saw.
        for call in row["calls"][:-1]:
            assert OVERVIEW_OPEN not in "\n".join(content for _, content in call), key


@pytest.mark.parametrize("path", harness.PATHS)
def test_an_overview_prompt_holds_at_most_two_snippets_and_they_are_the_citations(runs, path):
    for key, row in _overview_rows(runs, path).items():
        done = row["events"][-1]
        citations = done["citations"]
        assert 1 <= len(citations) <= OVERVIEW_SNIPPETS, key
        in_prompt = LOCATION.findall(_final_prompt(row))
        cited = [c.split(" | ", 1)[0] for c in citations]
        assert sorted(set(in_prompt)) == sorted(set(cited)), key
        assert len(in_prompt) == len(cited), key
        # They are the top of today's list, not some other two.
        off_cited = [c.split(" | ", 1)[0] for c in runs["off"][path][key]["events"][-1]["citations"]]
        assert cited == off_cited[: len(cited)], key
        assert len(off_cited) > len(cited), key


@pytest.mark.parametrize("path", harness.PATHS)
def test_the_brief_is_never_cited(runs, path):
    for key, row in _overview_rows(runs, path).items():
        done = row["events"][-1]
        text = json.dumps(done["citations"])
        for marker in (OVERVIEW_OPEN, HEADER, README_OPEN, "Most imported files", "Dependencies (names only)"):
            assert marker not in text, key
        assert all(LOCATION.match(c.split(" | ", 1)[0]) for c in done["citations"]), key


@pytest.mark.parametrize("path", ["default", "grounded"])
def test_the_early_file_list_still_equals_the_final_citations(runs, path):
    for setting in ("off", "on"):
        for key, row in runs[setting][path].items():
            early = next(e for e in row["events"] if e.get("stage") == STAGE_RETRIEVED)
            citations = row["events"][-1]["citations"]
            assert len(early["files"]) == len(citations), (setting, key)
            for entry, citation in zip(early["files"], citations, strict=True):
                assert citation.startswith(f"{entry['path']} (lines {entry['start_line']}-{entry['end_line']})")


def test_deep_mode_still_sends_no_file_list(runs):
    for setting in ("off", "on"):
        for row in runs[setting]["deep"].values():
            assert all("files" not in e for e in row["events"] if e["type"] == "status")


@pytest.mark.parametrize("path", harness.PATHS)
def test_the_overview_step_is_reported_only_when_the_brief_was_added(runs, path):
    for setting in ("off", "on"):
        for key, row in runs[setting][path].items():
            added = setting == "on" and is_overview_question(row["standalone"])
            assert (REASONING_STEP in row["events"][-1]["reasoning_steps"]) is added, (setting, path, key)


@pytest.mark.parametrize("path", harness.PATHS)
def test_the_follow_ups_get_the_brief_by_their_rewrite_not_their_raw_text(runs, path):
    rows = runs["on"][path]
    code = rows["follow-up:rewrite to a code question"]
    assert code["digest"] == GOLDEN["paths"][path]["follow-up:rewrite to a code question"]
    assert OVERVIEW_OPEN not in _final_prompt(code)
    assert OVERVIEW_OPEN not in _final_prompt(rows["follow-up:overview, then a code follow-up"])
    assert OVERVIEW_OPEN in _final_prompt(rows["follow-up:rewrite to an overview question"])
    assert OVERVIEW_OPEN in _final_prompt(rows["follow-up:overview as the first question"])


def test_the_grounded_system_prompt_changes_only_with_a_brief(runs):
    for setting in ("off", "on"):
        for row in runs[setting]["grounded"].values():
            system = row["calls"][-1][0][1]
            added = setting == "on" and is_overview_question(row["standalone"])
            assert system == (SYSTEM_PROMPT + OVERVIEW_SYSTEM_NOTE if added else SYSTEM_PROMPT)
