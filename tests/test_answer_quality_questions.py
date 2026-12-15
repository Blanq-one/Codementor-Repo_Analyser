"""eval/questions/answer_quality/questions.json: its shape, its pins, and its structural references.

The references were written from the pinned source before any model answered. These tests keep
the file loadable by the harness, keep it at the commits `structural_eval` uses, and (when the
pinned checkouts are already on disk, which this test never fetches) check that each structural
question's reference set is exactly what the `ast` side of `structural_eval` computes.
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import blind_compare as bc  # noqa: E402
from scripts import structural_eval as se  # noqa: E402

PATH = ROOT / "eval" / "questions" / "answer_quality" / "questions.json"
REQUIRED = ("id", "repo", "commit", "question", "reference", "supporting_files", "wrong_answer_facts", "files_read")


@pytest.fixture(scope="module")
def items():
    return bc.load_questions(PATH)


def test_ten_questions_in_the_planned_mix(items):
    assert len(items) == 10
    kinds = [i["kind"] for i in items]
    assert (kinds.count("smoke"), kinds.count("structural"), kinds.count("overview")) == (4, 4, 2)
    for kind in ("smoke", "structural"):
        assert sorted(i["repo"] for i in items if i["kind"] == kind) == [
            "flask",
            "flask",
            "itsdangerous",
            "itsdangerous",
        ]
    assert {i["repo"] for i in items if i["kind"] == "overview"} == {"itsdangerous", "flask"}
    structural = [i for i in items if i["kind"] == "structural"]
    for repo in ("itsdangerous", "flask"):
        questions = " ".join(i["question"].lower() for i in structural if i["repo"] == repo)
        assert "call" in questions and "import" in questions


def test_every_question_has_the_fields_written_before_any_model_ran(items):
    for item in items:
        for field in REQUIRED:
            assert item.get(field), f"{item['question_id']} is missing {field}"
        assert len(item["reference"].splitlines()) <= 3 and len(item["reference"]) > 80


def test_commits_are_the_ones_structural_eval_pins(items):
    for item in items:
        url, commit = se.REPOS[item["repo"]]
        assert (item["repo_url"], item["commit"]) == (url, commit)


def test_the_questions_are_unique_and_the_smoke_ones_come_from_the_smoke_file(items):
    assert len({i["question"] + i["repo"] for i in items if i["kind"] != "overview"}) == 8
    smoke = json.loads((ROOT / "eval" / "answer_smoke_questions.json").read_text(encoding="utf-8"))
    known = {(s["repo"], s["question"]) for s in smoke}
    for item in items:
        if item["kind"] == "smoke":
            assert (item["repo"], item["question"]) in known


def test_the_overview_questions_are_the_starter_question_from_the_overview_set(items):
    for repo in ("itsdangerous", "flask"):
        starter = json.loads((ROOT / "eval" / "questions" / "overview" / f"{repo}.json").read_text(encoding="utf-8"))
        first = starter["questions"][0]["question"]
        (mine,) = [i for i in items if i["kind"] == "overview" and i["repo"] == repo]
        assert mine["question"] == first


def _checkout(item):
    path = se.CACHE / f"{item['repo']}-{item['commit'][:12]}"
    return path if path.exists() else None


def test_structural_references_equal_the_ast_sets_when_the_checkouts_are_present(items):
    structural = [i for i in items if i["kind"] == "structural"]
    assert all(i["reference_set"] for i in structural)
    checked = 0
    for item in structural:
        root = _checkout(item)
        if root is None:
            continue
        truth = se.Truth.build(root)
        text = item["question"]
        subject = text.split(" call ")[1].split(" in ")[0] if " call " in text else text.split("import ")[1].rstrip("?")
        if " call " in text:
            expected = set(truth.call_sites[subject])
        else:
            expected = set(truth.importers[subject])
        assert set(item["reference_set"]) == expected, item["question_id"]
        checked += 1
    if checked == 0:
        pytest.skip("the pinned checkouts are not on disk; run scripts/structural_eval.py once to fetch them")


def test_supporting_files_exist_at_the_pinned_commit_when_the_checkouts_are_present(items):
    seen = 0
    for item in items:
        root = _checkout(item)
        if root is None:
            continue
        for name in item["supporting_files"]:
            assert (root / name).is_file(), f"{item['question_id']}: {name}"
            seen += 1
    if not seen:
        pytest.skip("the pinned checkouts are not on disk")
