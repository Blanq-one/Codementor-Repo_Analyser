"""Time `build_overview_brief` on a synthetic repository of about N files.

The tree is generated deterministically (seeded) in a temporary folder that is deleted afterwards:
mostly Python modules spread over nested packages, each importing a few others by absolute and
relative name, plus some JavaScript, Markdown, JSON and test files, a README and a pyproject.toml.
The first call in the process carries one-off imports (the parser, networkx), so it is reported
separately from the later calls.

    .venv/bin/python scripts/time_overview_brief.py --files 5000 --runs 5
"""

from __future__ import annotations

import argparse
import random
import statistics
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from codeatlas.services.qa import overview_brief as ob  # noqa: E402


def make_tree(root: Path, files: int, seed: int = 7) -> int:
    """Write about `files` files under `root`; returns the number written."""
    rng = random.Random(seed)
    (root / "README.md").write_text("# Synthetic\n\nA generated repository for timing.\n" * 20, encoding="utf-8")
    (root / "pyproject.toml").write_text(
        '[project]\nname = "synthetic"\ndependencies = ["requests", "click>=8", "pydantic"]\n', encoding="utf-8"
    )
    written = 2
    packages = [f"pkg/sub{a}/mod{b}" for a in range(25) for b in range(8)]  # 200 package folders
    modules: list[str] = []
    while written < files:
        package = rng.choice(packages)
        kind = rng.random()
        index = written
        if kind < 0.75:
            name = f"{package}/m{index}.py"
            dotted = name[:-3].replace("/", ".")
            imports = [f"import {rng.choice(modules)}" for _ in range(min(len(modules), rng.randint(1, 4)))]
            if modules and rng.random() < 0.3:
                imports.append(f"from . import m{rng.randint(0, index)}")
            body = "\n".join(imports) + f"\n\n\ndef f{index}(x):\n    return x + {index}\n" * 3
            modules.append(dotted)
        elif kind < 0.85:
            name = f"web/{package}/c{index}.js"
            body = f"import x from './c{rng.randint(0, index)}';\nexport const v{index} = {index};\n"
        elif kind < 0.92:
            name = f"tests/{package}/test_m{index}.py"
            body = f"def test_{index}():\n    assert True\n"
        elif kind < 0.97:
            name = f"{package}/notes{index}.md"
            body = "notes\n" * 30
        else:
            name = f"{package}/data{index}.json"
            body = '{"a": 1}\n'
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
        written += 1
    for folder in {p.parent for p in root.rglob("*.py") if "tests" not in p.parts}:
        init = folder / "__init__.py"
        if not init.exists():
            init.write_text("", encoding="utf-8")
            written += 1
    return written


def time_calls(root: Path, runs: int, build=ob.build_overview_brief) -> tuple[float, list[float], int]:
    start = time.perf_counter()
    brief = build(root)
    first = (time.perf_counter() - start) * 1000
    later = []
    for _ in range(runs):
        start = time.perf_counter()
        build(root)
        later.append((time.perf_counter() - start) * 1000)
    return first, later, len(brief)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=int, default=5000)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--uncached", action="store_true", help="time the build without the per-process cache")
    args = parser.parse_args()
    build = getattr(ob, "_build_uncached", None) if args.uncached else ob.build_overview_brief
    if build is None:
        build = ob.build_overview_brief
    with tempfile.TemporaryDirectory(prefix="overview-brief-timing-") as folder:
        root = Path(folder)
        written = make_tree(root, args.files)
        eligible = len(ob.eligible_files(root))
        first, later, chars = time_calls(root, args.runs, build)
    print(f"files written: {written}; eligible for the brief: {eligible}; brief characters: {chars}")
    print(f"first call: {first:.0f} ms (includes one-off imports)")
    print(f"later calls ({len(later)}): median {statistics.median(later):.0f} ms, max {max(later):.0f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
