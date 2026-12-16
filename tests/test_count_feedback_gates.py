"""scripts/count_feedback_gates.py: reads a runs file, calls nothing, writes nothing."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import count_feedback_gates as cg  # noqa: E402

SAY_MISSING = [
    "The snippets do not contain the code for Signer.sign, so I cannot say how it signs.",
    "The provided context does not include the definition of `loads`.",
    "`derive_key` is not present in the given snippets.",
    "The body is missing from the snippets.",
    "I cannot determine from the provided code what the default is.",
    "There is not enough context to answer fully.",
    "I could not find code in this repository that answers that. Try naming a file.",
]
FINE = [
    "Signer.sign appends a signature to the value.",
    "The snippets show how Serializer.dumps works, and it signs the payload.",
    "```\n# the snippets do not contain this line\n```\nIt returns bytes.",
    "A missing key raises BadSignature.",
]


@pytest.mark.parametrize("answer", SAY_MISSING)
def test_these_phrasings_are_read_as_saying_context_is_missing(answer):
    assert cg.says_context_is_missing(answer), answer


@pytest.mark.parametrize("answer", FINE)
def test_ordinary_answers_and_fenced_code_are_not(answer):
    assert cg.says_context_is_missing(answer) == []


def test_each_match_carries_its_sentence_for_hand_review():
    (match,) = cg.says_context_is_missing("It signs. The snippets do not contain the loader. Done.")
    assert match["sentence"] == "The snippets do not contain the loader."
    assert match["phrase"] == "subject-negation-verb"


def test_hard_and_identifier_only_failures_are_told_apart():
    report = {
        "items": [
            {"citation": "a", "ok": False, "reasons": ["file_missing"]},
            {"citation": "b", "ok": False, "reasons": ["identifier_missing:x"]},
            {"citation": "c", "ok": True, "reasons": []},
            {"citation": "d", "ok": False, "reasons": ["range_outside_file", "identifier_missing:y"]},
        ]
    }
    assert cg.hard_and_soft(report) == (2, 1)
    assert cg.hard_and_soft(None) is None and cg.hard_and_soft({}) is None


def _row(arm, qid, answer, verification=None, **extra):
    return {"arm": arm, "question_id": qid, "answer": answer, "verification": verification, "status": 200, **extra}


HARD = {"items": [{"citation": "x.py (lines 1-2)", "ok": False, "reasons": ["file_missing"]}]}
SOFT = {"items": [{"citation": "y.py (lines 1-2)", "ok": False, "reasons": ["identifier_missing:q"]}]}


def test_counts_per_arm_and_the_matches_are_listed():
    rows = [
        _row("agents", "q1", SAY_MISSING[0]),
        _row("agents", "q2", FINE[0]),
        _row("agents-verifier", "q1", FINE[0], HARD),
        _row("agents-verifier", "q2", FINE[1], SOFT),
        _row("agents-edges", "q1", FINE[0], HARD, feedback={"retried": True}),
        _row("agents-edges", "q2", SAY_MISSING[1], {"items": []}, feedback={"retried": False}),
        {**_row("agents", "q3", "boom"), "refused": "model error"},
    ]
    result = cg.count(rows)
    assert result["agents"]["answers"] == 2 and result["agents"]["refused"] == 1
    assert result["agents"]["says_missing"] == 1 and result["agents"]["matches"][0]["question_id"] == "q1"
    assert result["agents"]["with_report"] == 0 and result["agents"]["hard_answers"] == 0
    assert (result["agents-verifier"]["hard_answers"], result["agents-verifier"]["identifier_only_answers"]) == (1, 1)
    assert result["agents-edges"]["retried"] == 1 and result["agents-edges"]["says_missing"] == 1


def test_recheck_runs_the_verifier_on_arms_without_a_report(tmp_path):
    checkout = tmp_path / "flask-abcdef123456"
    (checkout / "src").mkdir(parents=True)
    (checkout / "src" / "app.py").write_text("def a():\n    pass\n", encoding="utf-8")
    rows = [
        _row("agents", "q1", "See src/gone.py (lines 1-2).", repo="flask", commit="abcdef1234567890"),
        _row("agents", "q2", "`a` is in src/app.py (lines 1-2).", repo="flask", commit="abcdef1234567890"),
        _row("agents", "q3", "See src/gone.py (lines 1-2).", repo="flask", commit="999999999999"),
    ]
    off = cg.count(rows)
    assert off["agents"]["hard_answers"] == 0 and off["agents"]["recomputed"] == 0
    on = cg.count(rows, True, tmp_path)
    assert on["agents"]["hard_answers"] == 1 and on["agents"]["recomputed"] == 2, "no checkout means not checked"


def test_the_cli_reads_a_runs_file_prints_the_matches_and_writes_nothing(tmp_path, capsys):
    runs = tmp_path / "runs.json"
    runs.write_text(json.dumps([_row("agents", "q1", SAY_MISSING[0])]), encoding="utf-8")
    before = sorted(p.name for p in tmp_path.iterdir())
    assert cg.main(["--runs", str(runs)]) == 0
    out = capsys.readouterr().out
    assert "[agents] q1 (subject-negation-verb)" in out and "hand review" in out
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_exactly_one_source_is_required_and_a_bad_file_is_a_plain_error(tmp_path):
    with pytest.raises(SystemExit):
        cg.main([])
    with pytest.raises(SystemExit):
        cg.main(["--runs", str(tmp_path / "none.json")])


def test_the_script_never_touches_the_key_or_a_model():
    source = (ROOT / "scripts" / "count_feedback_gates.py").read_text(encoding="utf-8")
    assert "key.json" not in source.replace("never opens `raw/key.json`", "")
    for forbidden in ("httpx", "requests", "subprocess", "get_chat_model", "os.environ", "getenv", ".write_text"):
        assert forbidden not in source, forbidden
