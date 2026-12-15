"""The fake-answer measurement: what it claims, and that the committed result is what the script prints.

No model is called. The script writes answers whose truth is known by construction and asks the
verifier about each, so these numbers say whether the verifier follows its own rules - not how
often a real model cites wrongly, which needs a model.
"""

import json
import logging
from pathlib import Path

import pytest

from scripts import verify_fake_answers as fake

COMMITTED = Path(__file__).resolve().parent.parent / "eval" / "results" / "experiments" / "verifier-fake-answers.json"

# The one variant that is *expected* to disagree with its label; see the script's docstring.
KNOWN_WEAKNESS = "known weakness: class named for its method"


@pytest.fixture(scope="module")
def result():
    logging.disable(logging.INFO)
    try:
        return fake.run()
    finally:
        logging.disable(logging.NOTSET)


def test_every_variant_applies_to_a_real_number_of_snippets(result) -> None:
    assert result["questions"] > 150 and result["snippets"] > 500
    assert all(row["n"] > 100 for name, row in result["variants"].items() if "shifted" not in name)


def test_every_correct_citation_format_passes_except_the_known_weakness(result) -> None:
    for name, row in result["variants"].items():
        if fake.VARIANTS[name][0] == fake.PASS and name != KNOWN_WEAKNESS:
            assert row["as_expected"] == row["n"], name


def test_the_known_weakness_is_real_and_stays_reported(result) -> None:
    """Naming a method's class cites a line outside the range. If this ever passes, the verifier
    changed on purpose and the README of the result has to say so - it is not a number to tune."""
    row = result["variants"][KNOWN_WEAKNESS]
    assert row["n"] > 100 and row["as_expected"] == 0


def test_every_deliberately_wrong_citation_is_caught_and_every_non_citation_ignored(result) -> None:
    for name, row in result["variants"].items():
        if fake.VARIANTS[name][0] in (fake.FAIL, fake.IGNORED):
            assert row["as_expected"] == row["n"], name


def test_no_variant_hides_citations_the_extractor_missed(result) -> None:
    for name, row in result["variants"].items():
        assert row["extracted"] == row["n"], name


def test_the_committed_result_is_what_the_script_prints_now(result) -> None:
    committed = json.loads(COMMITTED.read_text("utf-8"))
    assert committed["questions"] == result["questions"] and committed["snippets"] == result["snippets"]
    assert committed["variants"] == result["variants"]


def test_the_table_has_one_line_per_variant(result) -> None:
    lines = fake.table(result).splitlines()
    assert len(lines) == 2 + len(fake.VARIANTS)
