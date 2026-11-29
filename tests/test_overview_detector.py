"""The rule-based overview detector: starters and paraphrases match, code questions never do."""

import json
import sys
from pathlib import Path

import pytest

from codeatlas.services.qa.overview_detector import MAX_CHARS, MAX_WORDS, is_overview_question, normalise

ROOT = Path(__file__).resolve().parent.parent
CASES = json.loads((ROOT / "eval" / "overview_detector_cases.json").read_text("utf-8"))

STARTERS = [
    "Summarize what this codebase does",
    "What are the most important files?",
    "Show me the architecture overview",
    "What frameworks and libraries are used?",
]


def test_the_four_starter_chips_match():
    for question in STARTERS:
        assert is_overview_question(question), question


def test_the_starters_are_still_the_ones_the_site_shows():
    sidebar = (ROOT / "codementor-ui" / "components" / "Sidebar" / "Sidebar.tsx").read_text("utf-8")
    for question in STARTERS:
        assert f'"{question}"' in sidebar


@pytest.mark.parametrize(
    "question",
    [
        "what does this project do",
        "how is it organised",
        "what does it depend on",
        "which modules should I read first",
    ],
)
def test_the_named_paraphrases_match(question):
    assert is_overview_question(question)
    assert is_overview_question(question.capitalize() + "?")


@pytest.mark.parametrize("question", CASES["positive"])
def test_constructed_positives_match(question):
    assert is_overview_question(question)


@pytest.mark.parametrize("question", CASES["negative"])
def test_constructed_code_questions_do_not_match(question):
    assert not is_overview_question(question)


@pytest.mark.parametrize(
    "question",
    [
        "summarise what Signer.sign does",
        "where is the architecture of the cache defined?",
    ],
)
def test_the_two_named_code_questions_do_not_match(question):
    assert not is_overview_question(question)


@pytest.mark.parametrize(
    "question",
    [
        "WHAT DOES THIS PROJECT DO???",
        "what does this project do.",
        "  What,  does this project do ?! ",
        "What’s the architecture of this project?",
        "what's the architecture of this project",
        "Give me a high-level overview",
    ],
)
def test_case_and_punctuation_are_normalised(question):
    assert is_overview_question(question)


@pytest.mark.parametrize(
    "question",
    [
        "Please what does this project do?",
        "Please, what does this project do?",
        "Can you summarise this repo?",
        "can you please show me the architecture overview",
        "Could you describe the project?",
        "Which files should I read first, please?",
        "Explain this project to me",
    ],
)
def test_polite_openers_and_closers_are_removed(question):
    assert is_overview_question(question)


def test_a_long_question_is_not_an_overview_question():
    long = "What does this project do, " + "and also " * 12 + "how is it organised?"
    assert len(long) > MAX_CHARS
    assert not is_overview_question(long)
    assert normalise(long) is None


def test_too_many_words_is_not_an_overview_question():
    words = " ".join(["what"] * (MAX_WORDS + 1))
    assert len(words) <= MAX_CHARS
    assert normalise(words) is None


@pytest.mark.parametrize(
    "question",
    ["What does `dumps` do?", "what does app.py depend on", "What does want_bytes do?", "summarise src/flask",
     "what does f() do", "What does Signer.sign depend on?"],
)  # fmt: skip
def test_anything_that_names_code_is_screened_before_the_templates(question):
    assert normalise(question) is None
    assert not is_overview_question(question)


@pytest.mark.parametrize("value", ["", "   ", "?", None, 42, "please", "can you"])
def test_empty_or_odd_input_is_not_an_overview_question(value):
    assert not is_overview_question(value)


@pytest.mark.parametrize(
    "question",
    [
        # Deliberate misses: each could be an overview question, but none can be told apart from a code
        # question by words alone, so the detector leaves them to ordinary search.
        "What is this?",
        "What is it?",
        "What does the code do?",
        "How is the app set up?",
        "What does flask do?",
        "How is flask organised?",
        "What is the entry point?",
        "What is the main file?",
        "How do the modules relate to each other?",
        "What dependencies does this have?",
        "Can you give me a tour of the code?",
    ],
)
def test_deliberate_misses(question):
    assert not is_overview_question(question)


def test_the_detector_never_says_yes_on_any_code_question_set():
    sys.path.insert(0, str(ROOT / "scripts"))
    import eval_overview_detector as eod

    for row in eod.measure():
        if row["expected"] == "code":
            assert row["yes"] == 0, (row["set"], row["wrong"])
        else:
            assert row["wrong"] == [], (row["set"], row["wrong"])
