"""The citation verifier: pure, no model, no network. Reads files under a temporary root only."""

import pytest

from codeatlas.services.agents.verifier_agent import (
    FILE_MISSING,
    IDENTIFIER_MISSING,
    RANGE_INVALID,
    RANGE_OUTSIDE_FILE,
    extract_citations,
    verify_answer,
)
from codeatlas.services.retrieval.snippets import Snippet

SIGNER = "\n".join(
    [
        "import hmac",
        "",
        "class Signer:",
        "    def sign(self, value):",
        "        return self.derive_key() + value",
        "",
        "    def derive_key(self):",
        "        return hmac.new(b'k')",
        "",
        "def helper():",
        "    return 1",
    ]
)  # 11 lines


@pytest.fixture
def root(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "signer.py").write_text(SIGNER, encoding="utf-8")
    (tmp_path / "src" / "other.py").write_text("def other():\n    pass\n", encoding="utf-8")
    return tmp_path


def reasons(report):
    return [item.reasons for item in report.items]


def test_a_correct_citation_passes_with_its_identifiers_checked(root) -> None:
    report = verify_answer("`Signer.sign` is defined in src/signer.py (lines 3-5).", root)
    assert (report.total, report.passed, report.failed) == (1, 1, 0)
    assert report.items[0].identifiers_checked == 1


def test_a_missing_file_fails(root) -> None:
    report = verify_answer("See src/nowhere.py (lines 1-2).", root)
    assert reasons(report) == [(FILE_MISSING,)]


def test_a_range_past_the_end_of_the_file_fails(root) -> None:
    assert reasons(verify_answer("See src/signer.py (lines 9-40).", root)) == [(RANGE_OUTSIDE_FILE,)]


@pytest.mark.parametrize("text", ["src/signer.py (lines 5-3)", "src/signer.py (lines 0-3)"])
def test_an_inverted_or_zero_range_is_invalid(root, text) -> None:
    assert reasons(verify_answer(text, root)) == [(RANGE_INVALID,)]


def test_an_identifier_not_in_the_range_fails(root) -> None:
    report = verify_answer("`helper` is in src/signer.py (lines 3-5).", root)
    assert reasons(report) == [(f"{IDENTIFIER_MISSING}:helper",)]
    assert report.failed == 1


def test_a_dotted_name_is_checked_by_its_last_part(root) -> None:
    assert verify_answer("`Signer.derive_key()` is at src/signer.py (lines 7-8).", root).passed == 1


def test_path_escapes_are_refused_not_read(root, tmp_path) -> None:
    outside = tmp_path.parent / "secret.txt"
    outside.write_text("x", encoding="utf-8")
    for text in ("../secret.txt (lines 1-1)", f"{outside}:1-1"):
        assert reasons(verify_answer(text, root)) == [(FILE_MISSING,)]


@pytest.mark.parametrize(
    "text",
    [
        "src/signer.py (lines 3-5)",
        "`src/signer.py (lines 3-5)`",
        "src/signer.py:3-5",
        "src/signer.py, lines 3-5",
        "src/signer.py (line 3)",
    ],
)
def test_the_citation_formats_the_prompt_asks_for_and_their_neighbours_are_read(root, text) -> None:
    found = extract_citations(f"The class: {text}.")
    assert len(found) == 1 and found[0].path == "src/signer.py"
    assert verify_answer(f"The class: {text}.", root).passed == 1


def test_a_citation_in_a_code_fence_is_not_read(root) -> None:
    answer = "Example:\n```\nsrc/nowhere.py (lines 1-2)\n```\nDone."
    assert verify_answer(answer, root).total == 0


def test_a_bare_file_name_is_a_mention_not_a_citation(root) -> None:
    assert verify_answer("It lives in signer.py and calls e.g. hmac, version 3.11.", root).total == 0


def test_a_basename_with_a_range_resolves_when_it_is_unique(root) -> None:
    assert verify_answer("`Signer` is in signer.py (lines 3-5).", root).passed == 1


def test_a_basename_resolves_through_the_prompt_snippets_first(root) -> None:
    snippet = Snippet(path="src/signer.py", start_line=3, end_line=8, text="")
    report = verify_answer("`Signer` is in signer.py (lines 3-5).", root, [snippet])
    assert report.passed == 1 and report.items[0].in_prompt


def test_a_citation_outside_the_shown_snippets_is_flagged_but_not_failed(root) -> None:
    snippet = Snippet(path="src/signer.py", start_line=3, end_line=5, text="")
    item = verify_answer("`helper` is src/signer.py (lines 10-11).", root, [snippet]).items[0]
    assert item.ok and not item.in_prompt


def test_two_citations_in_one_sentence_share_their_names(root) -> None:
    answer = "`Signer` (src/signer.py (lines 3-3)) and `other` (src/other.py (lines 1-2)) differ."
    assert verify_answer(answer, root).passed == 2


def test_a_repeated_citation_counts_once_and_fails_if_any_mention_fails(root) -> None:
    answer = "`Signer` is at src/signer.py (lines 3-5). Later, `helper` is at src/signer.py (lines 3-5)."
    report = verify_answer(answer, root)
    assert report.total == 1 and report.failed == 1


def test_no_citations_is_an_empty_report_with_a_plain_detail(root) -> None:
    report = verify_answer("I could not find that in the snippets.", root)
    assert (report.total, report.passed, report.failed) == (0, 0, 0)
    assert "no citations" in report.detail()


def test_the_detail_is_counts_only(root) -> None:
    detail = verify_answer("`helper` at src/signer.py (lines 3-5).", root).detail()
    assert detail == "checked 1 citation(s): 0 passed, 1 failed"


def test_a_missing_root_never_raises(tmp_path) -> None:
    report = verify_answer("See src/signer.py (lines 1-2).", tmp_path / "gone")
    assert reasons(report) == [(FILE_MISSING,)]


def test_as_dict_shape(root) -> None:
    data = verify_answer("`Signer` at src/signer.py (lines 3-5).", root).as_dict()
    assert set(data) == {"total", "passed", "failed", "identifiers_checked", "items"}
    assert set(data["items"][0]) == {"citation", "ok", "reasons", "identifiers_checked", "in_prompt"}


# ---------- a name may also be the definition whose body contains the range ----------

NESTED = "\n".join(
    [
        "class Outer:",  # 1
        "    def method(self):",  # 2
        "        def inner():",  # 3
        "            return 1",  # 4
        "        return inner()",  # 5
        "",  # 6
        "    def second(self):",  # 7
        "        return 2",  # 8
        "",  # 9
        "class Other:",  # 10
        "    def third(self):",  # 11
        "        return 3",  # 12
        "",  # 13
        "def top():",  # 14
        "    return 4",  # 15
    ]
)


@pytest.fixture
def nested(tmp_path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "nested.py").write_text(NESTED, encoding="utf-8")
    (tmp_path / "pkg" / "elsewhere.py").write_text("class Foreign:\n    pass\n", encoding="utf-8")
    return tmp_path


def result(answer, root):
    return verify_answer(answer, root).items[0]


def test_the_class_whose_body_holds_a_methods_range_is_accepted(root) -> None:
    item = result("`Signer` is in src/signer.py (lines 4-5).", root)
    assert item.ok and item.identifiers_checked == 1


def test_the_class_and_the_method_together_are_accepted(root) -> None:
    assert result("`Signer.sign` is in src/signer.py (lines 4-5).", root).ok


def test_a_range_inside_a_method_accepts_the_method_and_the_class(nested) -> None:
    for name in ("Outer", "method", "inner"):
        assert result(f"`{name}` is in pkg/nested.py (lines 4-4).", nested).ok, name


def test_a_name_from_a_different_class_still_fails(nested) -> None:
    item = result("`Other` is in pkg/nested.py (lines 8-8).", nested)
    assert not item.ok and item.reasons == (f"{IDENTIFIER_MISSING}:Other",)
    assert not result("`third` is in pkg/nested.py (lines 8-8).", nested).ok


def test_a_sibling_method_is_not_an_enclosing_definition(nested) -> None:
    assert not result("`second` is in pkg/nested.py (lines 4-4).", nested).ok


def test_a_name_from_another_file_still_fails(nested) -> None:
    assert not result("`Foreign` is in pkg/nested.py (lines 8-8).", nested).ok


def test_a_class_is_not_enclosing_a_range_that_begins_after_it_ends(nested) -> None:
    assert not result("`Outer` is in pkg/nested.py (lines 15-15).", nested).ok
    assert result("`top` is in pkg/nested.py (lines 15-15).", nested).ok


def test_a_module_level_range_has_no_enclosing_names(root) -> None:
    assert not result("`Signer` is in src/signer.py (lines 10-11).", root).ok


def test_a_range_spanning_two_methods_is_enclosed_by_the_class_only(nested) -> None:
    assert result("`Outer` is in pkg/nested.py (lines 2-8).", nested).ok
    assert result("`method` is in pkg/nested.py (lines 2-8).", nested).ok  # it is in the range itself


def test_the_hard_failures_are_unchanged_by_it(nested) -> None:
    assert result("`Outer` is in pkg/missing.py (lines 4-4).", nested).reasons == (FILE_MISSING,)
    assert result("`Outer` is in pkg/nested.py (lines 4-400).", nested).reasons == (RANGE_OUTSIDE_FILE,)
    assert result("`Outer` is in pkg/nested.py (lines 5-4).", nested).reasons == (RANGE_INVALID,)


# ---------- hard failures: the ones that point at nothing ----------


def test_a_missing_file_and_both_bad_ranges_are_hard(root) -> None:
    for text in ("See src/nowhere.py (lines 1-2).", "See src/signer.py (lines 9-40).", "src/signer.py (lines 5-3)"):
        report = verify_answer(text, root)
        assert report.hard_failed == 1 and report.hard_failures[0].hard


def test_an_identifier_only_failure_is_never_hard(root) -> None:
    report = verify_answer("`nonexistent_name` is in src/signer.py (lines 3-5).", root)
    assert report.failed == 1 and reasons(report)[0][0].startswith(IDENTIFIER_MISSING)
    assert report.hard_failed == 0 and report.hard_failures == ()


def test_hard_failures_keep_the_answers_order_and_exclude_passes(root) -> None:
    answer = "Ok: src/signer.py (lines 3-5). Bad: src/gone.py (lines 1-2). Also `zzz` in src/other.py (lines 1-2)."
    report = verify_answer(answer, root)
    assert report.total == 3 and report.failed == 2
    assert [item.citation for item in report.hard_failures] == ["src/gone.py (lines 1-2)"]


def test_the_hard_flag_is_not_part_of_the_reports_dict(root) -> None:
    """The done event's verification shape is unchanged by the predicate."""
    report = verify_answer("See src/nowhere.py (lines 1-2).", root)
    assert set(report.as_dict()) == {"total", "passed", "failed", "identifiers_checked", "items"}
    assert set(report.items[0].as_dict()) == {"citation", "ok", "reasons", "identifiers_checked", "in_prompt"}
