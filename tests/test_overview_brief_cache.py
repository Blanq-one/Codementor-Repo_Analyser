"""The per-process cache in front of build_overview_brief: hits, invalidation, the cap, and no raising."""

import os
from pathlib import Path

import pytest

from codeatlas.services.qa import overview_brief as ob
from codeatlas.services.qa.overview_brief import build_overview_brief


@pytest.fixture(autouse=True)
def _empty_cache():
    ob.clear_cache()
    yield
    ob.clear_cache()


@pytest.fixture
def builds(monkeypatch):
    """Count the real builds underneath the cache."""
    calls: list[Path] = []
    real = ob._build

    def counting(root, max_chars):
        calls.append(Path(root))
        return real(root, max_chars)

    monkeypatch.setattr(ob, "_build", counting)
    return calls


def make(root: Path, extra: str = "") -> Path:
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (root / "pkg" / "core.py").write_text("X = 1\n", encoding="utf-8")
    (root / "pkg" / "use.py").write_text("from pkg import core\n", encoding="utf-8")
    (root / "README.md").write_text("# Demo\n\nA demo." + extra, encoding="utf-8")
    return root


def bump(path: Path, text: str) -> None:
    """Rewrite a file and move its modification time clearly forward, whatever the clock resolution."""
    before = path.stat().st_mtime_ns
    path.write_text(text, encoding="utf-8")
    os.utime(path, ns=(before + 5_000_000_000, before + 5_000_000_000))


def test_a_second_call_is_served_from_the_cache(tmp_path, builds):
    root = make(tmp_path / "r")
    first = build_overview_brief(root)
    assert build_overview_brief(root) == first
    assert build_overview_brief(str(root)) == first
    assert len(builds) == 1


def test_the_same_folder_by_another_spelling_is_the_same_entry(tmp_path, builds):
    root = make(tmp_path / "r")
    build_overview_brief(root)
    build_overview_brief(tmp_path / "r" / "pkg" / "..")
    assert len(builds) == 1


def test_editing_a_file_rebuilds(tmp_path, builds):
    root = make(tmp_path / "r")
    build_overview_brief(root)
    bump(root / "README.md", "# Demo\n\nNow it says something new.")
    assert "something new" in build_overview_brief(root)
    assert len(builds) == 2


def test_adding_a_file_rebuilds(tmp_path, builds):
    root = make(tmp_path / "r")
    build_overview_brief(root)
    (root / "pkg" / "added.py").write_text("from pkg import core\n", encoding="utf-8")
    assert "pkg/added.py" in build_overview_brief(root)
    assert len(builds) == 2


def test_removing_a_file_rebuilds(tmp_path, builds):
    root = make(tmp_path / "r")
    assert "pkg/use.py" in build_overview_brief(root)
    (root / "pkg" / "use.py").unlink()
    assert "pkg/use.py" not in build_overview_brief(root)
    assert len(builds) == 2


def test_a_change_in_a_skipped_folder_does_not_rebuild(tmp_path, builds):
    """Tests and hidden folders are not in the brief, so what is inside them is not in the stamp either."""
    root = make(tmp_path / "r")
    (root / "tests").mkdir()
    (root / ".git").mkdir()
    build_overview_brief(root)
    before = len(builds)
    (root / "tests" / "test_x.py").write_text("def test(): pass\n", encoding="utf-8")
    (root / ".git" / "HEAD").write_text("ref\n", encoding="utf-8")
    build_overview_brief(root)
    assert len(builds) == before


def test_a_different_cap_is_a_different_entry(tmp_path, builds):
    root = make(tmp_path / "r", extra="\n" + "words " * 400)
    long = build_overview_brief(root)
    short = build_overview_brief(root, max_chars=900)
    assert len(short) <= 900 < len(long)
    assert build_overview_brief(root) == long
    assert build_overview_brief(root, max_chars=900) == short
    assert len(builds) == 2


def test_the_cache_is_capped_and_drops_the_least_recently_used(tmp_path, builds, monkeypatch):
    monkeypatch.setattr(ob, "CACHE_MAX_ENTRIES", 2)
    a, b, c = (make(tmp_path / name) for name in "abc")
    build_overview_brief(a)
    build_overview_brief(b)
    build_overview_brief(a)  # a is now the most recently used
    build_overview_brief(c)  # over the cap: b goes
    assert len(ob._CACHE) == 2
    assert len(builds) == 3
    build_overview_brief(a)
    assert len(builds) == 3
    build_overview_brief(b)
    assert len(builds) == 4


def test_a_failed_build_returns_empty_and_is_not_cached(tmp_path, monkeypatch):
    root = make(tmp_path / "r")

    def broken(root, max_chars):
        raise RuntimeError("boom")

    monkeypatch.setattr(ob, "_build", broken)
    assert build_overview_brief(root) == ""
    assert ob._CACHE == {}
    monkeypatch.undo()
    assert "pkg/core.py" in build_overview_brief(root)


def test_a_stamp_that_fails_returns_empty_rather_than_raising(tmp_path, monkeypatch):
    root = make(tmp_path / "r")

    def broken(root):
        raise RuntimeError("boom")

    monkeypatch.setattr(ob, "_tree_stamp", broken)
    assert build_overview_brief(root) == ""


def test_a_missing_folder_is_empty_and_not_cached(tmp_path):
    assert build_overview_brief(tmp_path / "nowhere") == ""
    assert ob._CACHE == {}


def test_odd_input_never_raises():
    for value in (None, 42, "\x00"):
        assert build_overview_brief(value) == ""  # type: ignore[arg-type]


def test_the_cached_brief_equals_a_fresh_build(tmp_path):
    root = make(tmp_path / "r")
    assert build_overview_brief(root) == build_overview_brief(root) == ob._build_uncached(root)


def test_the_stamp_reads_a_symlink_itself_not_its_target(tmp_path):
    root = make(tmp_path / "r")
    outside = tmp_path / "outside.txt"
    outside.write_text("x", encoding="utf-8")
    try:
        os.symlink(outside, root / "link.txt")
    except (OSError, NotImplementedError):
        pytest.skip("this system will not create symlinks here")
    stamp = ob._tree_stamp(root.resolve())
    later = outside.stat().st_mtime_ns + 60_000_000_000
    os.utime(outside, ns=(later, later))
    assert ob._tree_stamp(root.resolve()) == stamp
