"""The answer-quality additions to scripts/blind_compare.py: arms, servers, questions, pins, sheets.

Nothing here calls a model or a provider. HTTP goes through `httpx.MockTransport`; the one test
that indexes a repository does it in a child process over a throwaway directory with the hash
embedder, so no network and no key is involved.
"""

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import blind_compare as bc  # noqa: E402

ARMS = ["default", "agents", "agents-verifier"]
ARM_ARGS = {
    "default": {"CODEATLAS_CHAT_MODE": "legacy"},
    "agents": {"CODEATLAS_CHAT_MODE": "agents"},
    "agents-verifier": {"CODEATLAS_CHAT_MODE": "agents", "CODEATLAS_CITATION_VERIFIER": "on"},
}


def _config(overrides):
    from codeatlas.utils.config import load_config

    return bc.config_for(load_config(), overrides)


# ---------- arms ----------


def test_agents_mode_and_the_verifier_are_accepted_arm_settings():
    assert bc.ARM_SETTINGS["CODEATLAS_CHAT_MODE"] == "chat_mode"
    assert bc.ARM_SETTINGS["CODEATLAS_CITATION_VERIFIER"] == "citation_verifier"
    name, overrides = bc.parse_arm("av=CODEATLAS_CHAT_MODE=agents,CODEATLAS_CITATION_VERIFIER=on")
    config = _config(overrides)
    assert (name, config.chat_mode, config.citation_verifier) == ("av", "agents", "on")


def test_a_bad_verifier_value_is_refused():
    with pytest.raises(SystemExit):
        _config({"CODEATLAS_CITATION_VERIFIER": "maybe"})


def test_servers_are_keyed_on_the_whole_effective_configuration():
    configs = {name: _config(overrides) for name, overrides in ARM_ARGS.items()}
    keys = {bc.server_key(c) for c in configs.values()}
    assert len(keys) == 3, "agents and agents+verifier differ only in the verifier and must not share a server"
    effort = _config({"CODEATLAS_CHAT_MODE": "agents", "CODEATLAS_REASONING_EFFORT": "low"})
    assert bc.server_key(effort) not in keys


def test_two_arms_with_the_same_effective_configuration_are_refused():
    same = {"a": _config({"CODEATLAS_CHAT_MODE": "agents"}), "b": _config({"CODEATLAS_CHAT_MODE": "agents"})}
    with pytest.raises(SystemExit, match="same effective configuration"):
        bc.refuse_identical_arms(same)
    bc.refuse_identical_arms({name: _config(o) for name, o in ARM_ARGS.items()})


def test_a_server_environment_states_every_arm_setting_so_dotenv_cannot_add_one(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEATLAS_CITATION_VERIFIER", "on")  # left over from a shell
    monkeypatch.setenv("CODEATLAS_REASONING_EFFORT", "high")
    env = bc.server_env({"CODEATLAS_CHAT_MODE": "agents"}, tmp_path / "servers" / "agents")
    assert env["CODEATLAS_CHAT_MODE"] == "agents"
    assert env["CODEATLAS_CITATION_VERIFIER"] == "off"
    assert env["CODEATLAS_REASONING_EFFORT"] == ""
    assert env["CODEATLAS_INDEX_DIR"].endswith("indexes") and "agents" in env["CODEATLAS_INDEX_DIR"]
    assert env["CODEATLAS_STATE_DIR"].endswith("state") and "agents" in env["CODEATLAS_STATE_DIR"]
    verifier_on = bc.server_env(ARM_ARGS["agents-verifier"], tmp_path / "x")
    assert verifier_on["CODEATLAS_CITATION_VERIFIER"] == "on"
    assert (
        bc.server_env({}, tmp_path / "a")["CODEATLAS_INDEX_DIR"]
        != bc.server_env({}, tmp_path / "b")["CODEATLAS_INDEX_DIR"]
    )


def test_each_arm_server_lives_under_its_own_folder_inside_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "WRITES_UNDER", tmp_path)
    with pytest.raises(SystemExit):
        bc.start_arm_server("../../escape", {}, {}, tmp_path / "blind-compare" / "r", wait=0.1)


# ---------- questions ----------


def _write(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_the_smoke_shape_gets_per_item_repo_and_the_pinned_commit(tmp_path):
    path = _write(
        tmp_path,
        "smoke.json",
        [
            {"repo": "itsdangerous", "question": "q1", "expected_file": "a.py", "fact": "x"},
            {"repo": "flask", "question": "q2", "expected_file": "b.py", "fact": "y"},
            {"repo": "flask", "question": "q3", "expected_file": "b.py", "fact": "y"},
        ],
    )
    items = bc.load_questions(path)
    assert [i["question_id"] for i in items] == ["itsdangerous-1", "flask-1", "flask-2"]
    assert items[0]["commit"].startswith("672971d66a2e") and items[1]["commit"].startswith("d73fa1cdcbd8")
    assert items[1]["repo_url"].endswith("/pallets/flask")


def test_the_overview_shape_uses_the_file_name_url_and_commit(tmp_path):
    path = _write(
        tmp_path,
        "ov.json",
        {
            "name": "itsdangerous",
            "repo_url": "https://github.com/pallets/itsdangerous",
            "commit": "672971d66a2ef9f85151e53283113f33d642dabd",
            "questions": [{"id": "ov-1", "question": "Summarize", "expected_files": ["a.py"]}],
        },
    )
    (item,) = bc.load_questions(path)
    assert item["question_id"] == "ov-1" and item["repo"] == "itsdangerous"
    assert item["commit"] == "672971d66a2ef9f85151e53283113f33d642dabd"


def test_an_item_may_carry_its_own_commit_and_reference(tmp_path):
    path = _write(
        tmp_path,
        "aq.json",
        [
            {
                "id": "aq-1",
                "repo": "flask",
                "commit": "d73fa1cdcbd8b1465c151db8924ba58b1dd14e35",
                "question": "q",
                "reference": "r",
            }
        ],
    )
    (item,) = bc.load_questions(path)
    assert item["commit"] == "d73fa1cdcbd8b1465c151db8924ba58b1dd14e35" and item["reference"] == "r"


def test_a_branch_name_or_an_unknown_repo_without_a_pin_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="not a hex commit"):
        bc.load_questions(_write(tmp_path, "a.json", [{"repo": "flask", "commit": "main", "question": "q"}]))
    with pytest.raises(SystemExit, match="no repository url or pinned commit"):
        bc.load_questions(_write(tmp_path, "b.json", [{"repo": "requests", "question": "q"}]))


def test_duplicate_ids_are_refused(tmp_path):
    rows = [{"id": "x", "repo": "flask", "question": "a"}, {"id": "x", "repo": "flask", "question": "b"}]
    with pytest.raises(SystemExit, match="not unique"):
        bc.load_questions(_write(tmp_path, "d.json", rows))


def test_the_default_questions_are_pinned_too():
    items = bc.questions_for("itsdangerous", 2)
    assert len(items) == 2 and all(i["commit"].startswith("672971d66a2e") for i in items)


# ---------- pinned checkouts ----------


def _git(*args, cwd=None):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _origin(tmp_path):
    origin = tmp_path / "origin"
    origin.mkdir()
    _git("init", "-q", cwd=origin)
    _git("config", "user.email", "t@example.invalid", cwd=origin)
    _git("config", "user.name", "t", cwd=origin)
    _git("config", "uploadpack.allowAnySHA1InWant", "true", cwd=origin)
    (origin / "f.txt").write_text("one", encoding="utf-8")
    _git("add", ".", cwd=origin)
    _git("commit", "-q", "-m", "one", cwd=origin)
    first = _git("rev-parse", "HEAD", cwd=origin)
    (origin / "f.txt").write_text("two", encoding="utf-8")
    _git("commit", "-q", "-am", "two", cwd=origin)
    return origin, first


def test_the_checkout_is_the_pinned_commit_and_not_the_head_of_the_host(tmp_path):
    origin, first = _origin(tmp_path)
    target = bc.pinned_checkout("demo", origin.as_uri(), first, cache=tmp_path / "cache")
    assert _git("rev-parse", "HEAD", cwd=target) == first
    assert (target / "f.txt").read_text(encoding="utf-8") == "one"
    again = bc.pinned_checkout("demo", origin.as_uri(), first, cache=tmp_path / "cache")
    assert again == target


def test_a_cached_checkout_at_another_commit_is_refused(tmp_path):
    origin, first = _origin(tmp_path)
    head = _git("rev-parse", "HEAD", cwd=origin)
    wrong = tmp_path / "cache" / f"demo-{first[:12]}"
    _git("clone", "-q", str(origin), str(wrong))
    assert _git("rev-parse", "HEAD", cwd=wrong) == head
    with pytest.raises(SystemExit, match="not the pinned"):
        bc.pinned_checkout("demo", origin.as_uri(), first, cache=tmp_path / "cache")


def test_indexing_a_pinned_checkout_records_its_commit_in_an_isolated_process(tmp_path):
    source = tmp_path / "src"
    source.mkdir()
    (source / "m.py").write_text(
        "def hello():\n    return 1\n\n\ndef caller():\n    return hello()\n", encoding="utf-8"
    )
    arm = tmp_path / "arm"
    repos = {"demo": {"url": "https://github.com/example/demo", "commit": "a" * 40, "checkout": str(source)}}
    driver = tmp_path / "driver.py"
    driver.write_text(
        textwrap.dedent(
            f"""
            import json, sys
            sys.path.insert(0, {str(ROOT)!r})
            from pathlib import Path
            from scripts import blind_compare as bc
            from codeatlas.app import di
            ids = bc.index_pinned({repos!r}, Path({str(arm)!r}))
            state = di.get_repo_state_store().get(ids["demo"])
            print(json.dumps({{"commit": state.commit, "files": len(state.parsed_repo.files), "root": state.root_path}}))
            """
        ),
        encoding="utf-8",
    )
    env = bc.server_env({}, arm)
    done = subprocess.run([sys.executable, str(driver)], env=env, capture_output=True, text=True, cwd=str(ROOT))
    assert done.returncode == 0, done.stderr[-600:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out["commit"] == "a" * 40 and out["files"] == 1
    assert Path(out["root"]).is_relative_to(arm)  # the arm indexed its own copy, not the shared checkout
    assert (arm / "state").exists() and (arm / "indexes").exists()


# ---------- asking across repositories and recording the verifier ----------


def _sse(answer, verification=None):
    done = {"type": "done", "citations": ["a.py (lines 1-2) | x"], "agents_used": ["mentor"], "timings_ms": {}}
    if verification is not None:
        done["verification"] = verification
    events = [{"type": "token", "content": answer}, done]
    return "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()


VERIFICATION = {
    "total": 3,
    "passed": 2,
    "failed": 1,
    "identifiers_checked": 4,
    "items": [
        {"citation": "a.py (lines 1-2)", "ok": True, "reasons": []},
        {"citation": "b.py (lines 9-12)", "ok": False, "reasons": ["lines are past the end of the file"]},
        {"citation": "c.py", "ok": True, "reasons": []},
    ],
}


def _client(seen, verification=None):
    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, content=_sse("Alpha.", verification), headers={"content-type": "text/event-stream"})

    return httpx.Client(base_url="http://arm.invalid", transport=httpx.MockTransport(handler))


def _paths(tmp_path, monkeypatch):
    monkeypatch.setattr(bc, "WRITES_UNDER", tmp_path)
    paths = bc.Paths(tmp_path / "blind-compare" / "r")
    paths.prepare()
    return paths


def test_one_run_spans_repositories_and_each_arm_uses_its_own_repo_ids(tmp_path, monkeypatch):
    paths = _paths(tmp_path, monkeypatch)
    seen = {a: [] for a in ARMS}
    clients = {a: _client(seen[a], VERIFICATION if a == "agents-verifier" else None) for a in ARMS}
    items = [
        {"question_id": "i-1", "repo": "itsdangerous", "question": "q1", "commit": "c1"},
        {"question_id": "f-1", "repo": "flask", "question": "q2", "commit": "c2"},
    ]
    rows, stopped = bc.collect(
        clients,
        lambda arm, repo: f"{arm}:{repo}",
        items,
        ARMS,
        paths,
        token_cap=10**9,
        ledger=tmp_path / "ledger.json",
        tpm_limit=10**9,
        report=lambda *a: None,
    )
    assert stopped == "" and len(rows) == 6
    assert [b["repo_id"] for b in seen["agents"]] == ["agents:itsdangerous", "agents:flask"]
    assert seen["default"][0]["repo_id"] == "default:itsdangerous"
    assert {r["commit"] for r in rows} == {"c1", "c2"}

    bc.write_key(paths.key, rows, ARMS, 1315, arm_settings=ARM_ARGS, repos={"flask": {"commit": "c2"}})
    key = json.loads(paths.key.read_text(encoding="utf-8"))
    assert key["arm_settings"] == ARM_ARGS
    assert key["verifier"]["i-1"]["agents-verifier"] == {
        "checked": 3,
        "passed": 2,
        "failed": 1,
        "failed_citations": [{"citation": "b.py (lines 9-12)", "reasons": ["lines are past the end of the file"]}],
    }
    assert "default" not in key["verifier"]["i-1"]  # arms without a verifier have no result

    # And none of it reaches the sheet a person reads.
    bc.write_sheet_md(
        paths.sheet_md, rows, ARMS, 1315, {"i-1": {"reference": "must say sha1", "wrong_answer_facts": ["the digest"]}}
    )
    bc.write_sheet_csv(paths.sheet_csv, bc.sheet_rows(rows, ARMS, 1315))
    text = (paths.sheet_md.read_text(encoding="utf-8") + paths.sheet_csv.read_text(encoding="utf-8")).lower()
    for forbidden in (
        *ARMS,
        "verif",
        "agents-",
        "chat_mode",
        "citation_verifier",
        "past the end of the file",
        "legacy",
    ):
        assert forbidden not in text, forbidden
    assert "must say sha1" in text and "the digest" in text


def test_the_sheet_has_an_invented_column(tmp_path, monkeypatch):
    assert "invented" in bc.SHEET_COLUMNS
    paths = _paths(tmp_path, monkeypatch)
    rows = [
        {"question_id": "q", "arm": a, "question": "?", "cited_files": [], "answer": "x", "label": "A", "refused": ""}
        for a in ARMS
    ]
    (row,) = bc.sheet_rows(rows, ARMS, 1)[:1]
    assert row["invented"] == ""
    del paths


# ---------- never overwriting a graded sheet ----------


def test_a_sheet_with_scores_is_never_rewritten(tmp_path):
    csv_path = tmp_path / "sheet.csv"
    grid = [{c: "" for c in bc.SHEET_COLUMNS} | {"question_id": "q", "label": "A", "question": "?"}]
    assert bc.write_fresh_sheet(csv_path, grid) == csv_path
    filled = csv_path.read_text(encoding="utf-8").replace(",,,,", ",2,1,0,", 1)
    csv_path.write_text(filled, encoding="utf-8")
    assert bc.sheet_has_scores(csv_path)
    before = csv_path.read_bytes()
    target = bc.write_fresh_sheet(csv_path, grid)
    assert target.name == "sheet.regenerated.csv" and csv_path.read_bytes() == before


def test_a_note_alone_counts_as_work_and_an_empty_grid_does_not(tmp_path):
    path = tmp_path / "sheet.csv"
    bc.write_sheet_csv(path, [{c: "" for c in bc.SHEET_COLUMNS}])
    assert not bc.sheet_has_scores(path)
    bc.write_sheet_csv(path, [{c: "" for c in bc.SHEET_COLUMNS} | {"note": "hmm"}])
    assert bc.sheet_has_scores(path)


# ---------- scoring ----------


def _scored(arm_scores):
    """arm_scores: {arm: [(correctness, invented), ...]} one entry per question."""
    rows = []
    for arm, scores in arm_scores.items():
        for n, (correct, invented) in enumerate(scores):
            rows.append(
                {
                    "question_id": f"q{n}",
                    "arm": arm,
                    "label": "A",
                    "note": "",
                    "correctness": correct,
                    "cited_support": 1,
                    "invented": invented,
                }
            )
    return rows


def _summary(arm_scores):
    return bc.summarise(_scored(arm_scores), list(arm_scores))


def test_invented_is_counted_per_arm_and_a_blank_is_not_a_zero():
    scored = _scored({"default": [(1, 1), (1, 0)], "agents": [(2, 0), (2, None)]})
    summary = bc.summarise(scored, ["default", "agents"])
    assert summary["per_arm"]["default"]["invented"] == 1
    assert summary["per_arm"]["agents"]["invented"] == 0 and summary["per_arm"]["agents"]["invented_blank"] == 1


def test_invented_must_be_zero_or_one():
    with pytest.raises(SystemExit, match="0 or 1"):
        bc.parse_score("2", "q/A", "invented", top=1)
    assert bc.parse_score("1", "q/A", "invented", top=1) == 1


def test_directions_use_the_recorded_threshold_inclusively():
    assert bc.direction(0.25) == "better" and bc.direction(0.24) == "none"
    assert bc.direction(-0.25) == "worse" and bc.direction(-0.2) == "none" and bc.direction(None) == "none"


def test_agents_is_better_only_when_the_gap_holds_invented_does_not_rise_and_graders_agree():
    base = [(1, 0)] * 10
    better = [(2, 0)] * 4 + [(1, 0)] * 6  # +0.4
    one = _summary({"default": base, "agents": better})
    two = _summary({"default": base, "agents": better})
    result = bc.compare_graders([one, two], "default")["arms"]["agents"]
    assert result["verdict"] == "better" and result["graders_agree"] and result["pooled_difference"] == 0.4


def test_an_invented_rise_blocks_better():
    base = [(1, 0)] * 10
    better = [(2, 1)] + [(2, 0)] * 3 + [(1, 0)] * 6
    s = _summary({"default": base, "agents": better})
    assert bc.compare_graders([s, s], "default")["arms"]["agents"]["verdict"] == "no detectable difference"


def test_graders_who_disagree_block_better_even_when_the_pooled_gap_is_large():
    base = [(1, 0)] * 10
    big = _summary({"default": base, "agents": [(2, 0)] * 10})  # +1.0
    flat = _summary({"default": base, "agents": [(1, 0)] * 10})  # 0.0
    result = bc.compare_graders([big, flat], "default")["arms"]["agents"]
    assert result["pooled_difference"] == 0.5 and not result["graders_agree"]
    assert result["verdict"] == "no detectable difference"


def test_lower_by_the_threshold_is_recorded_as_worse_and_a_small_gap_as_no_difference():
    base = [(2, 0)] * 8
    worse = _summary({"default": base, "agents": [(1, 0)] * 4 + [(2, 0)] * 4})  # -0.5
    near = _summary({"default": base, "agents": [(1, 0)] + [(2, 0)] * 7})  # -0.12
    assert bc.compare_graders([worse, worse], "default")["arms"]["agents"]["verdict"] == "worse"
    assert bc.compare_graders([near, near], "default")["arms"]["agents"]["verdict"] == "no detectable difference"


def test_compare_refuses_an_unknown_baseline():
    s = _summary({"default": [(1, 0)], "agents": [(1, 0)]})
    with pytest.raises(SystemExit, match="baseline"):
        bc.compare_graders([s], "nope")


# ---------- the verifier, judged separately ----------


def test_flagged_citations_come_from_the_key_and_the_false_positive_rate_from_the_verdicts():
    key = {
        "verifier": {
            "q1": {
                "agents-verifier": {
                    "failed_citations": [{"citation": "a.py", "reasons": ["r1"]}, {"citation": "b.py", "reasons": []}]
                }
            },
            "q2": {"agents-verifier": {"failed_citations": [{"citation": "c.py", "reasons": ["r3"]}]}},
        }
    }
    flagged = bc.flagged_citations(key)
    assert [f["citation"] for f in flagged] == ["a.py", "b.py", "c.py"] and all(f["verdict"] == "" for f in flagged)

    one = [dict(f, verdict=v) for f, v in zip(flagged, ["wrong", "fine", "fine"], strict=True)]
    two = [dict(f, verdict=v) for f, v in zip(flagged, ["wrong", "wrong", ""], strict=True)]
    rate = bc.false_positive_rate([one, two])
    assert rate["per_grader"][0]["false_positive_rate"] == round(2 / 3, 3)
    assert rate["per_grader"][1] == {"flagged": 3, "wrong": 2, "fine": 0, "blank": 1, "false_positive_rate": 0.0}
    assert rate["pooled_false_positive_rate"] == round(2 / 5, 3)
    with pytest.raises(SystemExit, match="'wrong' or 'fine'"):
        bc.false_positive_rate([[dict(flagged[0], verdict="maybe")]])


# ---------- score --sheet, end to end over files ----------


def test_each_grader_scores_a_separate_copy_and_gets_a_separate_summary(tmp_path, monkeypatch):
    paths = _paths(tmp_path, monkeypatch)
    monkeypatch.setattr(bc, "RUNS_ROOT", tmp_path / "blind-compare")
    arms = ["default", "agents"]
    key = bc.key_for(["q1"], arms, 7)
    paths.key.write_text(json.dumps(key), encoding="utf-8")
    labels = key["labels"]["q1"]
    grid = [
        {c: "" for c in bc.SHEET_COLUMNS} | {"question_id": "q1", "label": label, "question": "?"}
        for label in sorted(labels)
    ]
    sheets = []
    for grader, points in (("a", {"default": 1, "agents": 2}), ("b", {"default": 1, "agents": 1})):
        filled = [
            dict(row, correctness=str(points[labels[row["label"]]]), cited_support="1", invented="0") for row in grid
        ]
        path = paths.root / "sheet" / f"sheet-{grader}.csv"
        bc.write_sheet_csv(path, filled)
        sheets.append(path)
        assert bc.main(["score", "--run-id", "r", "--sheet", str(path)]) == 0
    assert (paths.root / "summary-sheet-a.json").exists() and (paths.root / "summary-sheet-b.json").exists()
    assert not paths.summary.exists()  # the shared file is not clobbered by a per-grader score
    assert (
        bc.main(
            ["compare", "--run-id", "r", "--baseline", "default", "--sheet", str(sheets[0]), "--sheet", str(sheets[1])]
        )
        == 0
    )
    compared = json.loads((paths.root / "compare.json").read_text(encoding="utf-8"))
    assert compared["arms"]["agents"]["graders_agree"] is False


# ---------- the fourth arm: agents-edges ----------

FOUR = list(bc.ANSWER_QUALITY_ARMS)


def test_the_feedback_settings_are_arm_settings_and_are_validated():
    assert bc.ARM_SETTINGS["CODEATLAS_FEEDBACK_EDGES"] == "feedback_edges"
    assert bc.ARM_SETTINGS["CODEATLAS_FEEDBACK_EDGE_VERIFIER"] == "feedback_edge_verifier"
    config = _config({"CODEATLAS_FEEDBACK_EDGES": "on", "CODEATLAS_FEEDBACK_EDGE_VERIFIER": "off"})
    assert (config.feedback_edges, config.feedback_edge_verifier) == ("on", "off")
    for var in ("CODEATLAS_FEEDBACK_EDGES", "CODEATLAS_FEEDBACK_EDGE_VERIFIER", "CODEATLAS_FEEDBACK_EDGE_RETRIEVAL"):
        with pytest.raises(SystemExit, match=var):
            _config({var: "true"})


def test_the_four_answer_quality_arms_are_four_different_servers():
    assert FOUR == ["default", "agents", "agents-verifier", "agents-edges"]
    configs = {name: _config(o) for name, o in bc.ANSWER_QUALITY_ARMS.items()}
    bc.refuse_identical_arms(configs)
    assert len({bc.server_key(c) for c in configs.values()}) == 4
    assert len(bc.LABELS) >= 4 and sorted(bc.labels_for("q", FOUR, 1315).values()) == sorted(FOUR)


def test_agents_edges_differs_from_agents_verifier_in_the_master_switch_alone():
    a, b = _config(bc.ANSWER_QUALITY_ARMS["agents-verifier"]), _config(bc.ANSWER_QUALITY_ARMS["agents-edges"])
    differing = [f for f in a.__dataclass_fields__ if getattr(a, f) != getattr(b, f)]
    assert differing == ["feedback_edges"] and b.feedback_edges == "on"


def test_the_arm_strings_in_the_protocol_parse_to_the_arms():
    text = "agents-edges=CODEATLAS_CHAT_MODE=agents,CODEATLAS_CITATION_VERIFIER=on,CODEATLAS_FEEDBACK_EDGES=on"
    assert bc.parse_arm(text) == ("agents-edges", bc.ANSWER_QUALITY_ARMS["agents-edges"])


def test_a_server_environment_states_the_feedback_settings_and_drops_leftovers(monkeypatch, tmp_path):
    monkeypatch.setenv("CODEATLAS_FEEDBACK_EDGES", "on")  # left over from a shell
    monkeypatch.setenv("CODEATLAS_FEEDBACK_EDGE_VERIFIER", "off")
    env = bc.server_env(bc.ANSWER_QUALITY_ARMS["agents-verifier"], tmp_path / "a")
    assert env["CODEATLAS_FEEDBACK_EDGES"] == "off" and env["CODEATLAS_FEEDBACK_EDGE_VERIFIER"] == "on"
    assert env["CODEATLAS_FEEDBACK_EDGE_RETRIEVAL"] == "on"
    assert bc.server_env(bc.ANSWER_QUALITY_ARMS["agents-edges"], tmp_path / "b")["CODEATLAS_FEEDBACK_EDGES"] == "on"


def test_four_arms_record_calls_and_the_edges_result_in_the_runs_and_the_key_but_not_on_the_sheet(
    tmp_path, monkeypatch
):
    paths = _paths(tmp_path, monkeypatch)
    feedback = {"edge": "verifier_mentor", "retried": True, "kept": "retry", "extra_calls": 1}

    def client(arm):
        def handler(request):
            done = {"type": "done", "citations": ["a.py (lines 1-2) | x"], "agents_used": ["mentor"], "timings_ms": {}}
            if arm == "agents-edges":
                done.update(model_calls=2, feedback=feedback, verification=VERIFICATION)
            events = [{"type": "token", "content": "Alpha."}, done]
            body = "".join(f"data: {json.dumps(e)}\n\n" for e in events).encode()
            return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

        return httpx.Client(base_url="http://arm.invalid", transport=httpx.MockTransport(handler))

    items = [{"question_id": "i-1", "repo": "itsdangerous", "question": "q1", "commit": "c1"}]
    rows, stopped = bc.collect(
        {a: client(a) for a in FOUR},
        lambda arm, repo: f"{arm}:{repo}",
        items,
        FOUR,
        paths,
        token_cap=10**9,
        ledger=tmp_path / "ledger.json",
        tpm_limit=10**9,
        report=lambda *a: None,
    )
    assert stopped == "" and len(rows) == 4
    by_arm = {r["arm"]: r for r in rows}
    assert by_arm["agents-edges"]["model_calls"] == 2 and by_arm["agents-edges"]["feedback"] == feedback
    assert by_arm["default"]["model_calls"] is None and by_arm["default"]["feedback"] is None

    bc.write_key(paths.key, rows, FOUR, 1315, arm_settings=bc.ANSWER_QUALITY_ARMS)
    key = json.loads(paths.key.read_text(encoding="utf-8"))
    assert key["feedback"] == {"i-1": {"agents-edges": feedback}}

    bc.write_sheet_md(paths.sheet_md, rows, FOUR, 1315, {})
    bc.write_sheet_csv(paths.sheet_csv, bc.sheet_rows(rows, FOUR, 1315))
    text = (paths.sheet_md.read_text(encoding="utf-8") + paths.sheet_csv.read_text(encoding="utf-8")).lower()
    for forbidden in (*FOUR, "feedback", "retried", "edge", "verif", "model_calls"):
        assert forbidden not in text, forbidden


# ---------- the Edge A gate: hard-flagged citations both graders marked wrong ----------


def _review(rows, verdicts):
    return [dict(r, verdict=v) for r, v in zip(bc.flagged_citations(rows), verdicts, strict=True)]


GATE_KEY = {
    "verifier": {
        "q1": {
            "agents-verifier": {
                "failed_citations": [
                    {"citation": "gone.py (lines 1-2)", "reasons": ["file_missing"]},
                    {"citation": "a.py (lines 3-4)", "reasons": ["identifier_missing:x"]},
                ]
            }
        },
        "q2": {
            "agents-verifier": {
                "failed_citations": [{"citation": "b.py (lines 90-99)", "reasons": ["range_outside_file"]}]
            }
        },
        "q3": {
            "agents-verifier": {"failed_citations": [{"citation": "c.py (lines 5-1)", "reasons": ["range_invalid"]}]}
        },
        "q4": {"agents-edges": {"failed_citations": [{"citation": "d.py", "reasons": ["file_missing"]}]}},
    }
}


def test_the_review_rows_say_which_flags_are_hard():
    rows = bc.flagged_citations(GATE_KEY)
    assert [(r["citation"], r["hard"]) for r in rows] == [
        ("gone.py (lines 1-2)", "yes"),
        ("a.py (lines 3-4)", "no"),
        ("b.py (lines 90-99)", "yes"),
        ("c.py (lines 5-1)", "yes"),
        ("d.py", "yes"),
    ]
    assert "hard" in bc.REVIEW_COLUMNS


def test_the_gate_counts_answers_with_a_hard_flag_that_every_grader_marked_wrong():
    one = _review(GATE_KEY, ["wrong", "wrong", "wrong", "fine", "wrong"])
    two = _review(GATE_KEY, ["wrong", "wrong", "fine", "wrong", "wrong"])
    # q1 counts through its hard flag (the identifier-only flag is ignored); q2 fails on grader two's
    # `fine`; q3 on grader one's; q4 is another arm.
    assert bc.hard_wrong_answers([one, two]) == ["q1"]
    assert bc.hard_wrong_answers([one, two], "agents-edges") == ["q4"]


def test_a_blank_verdict_or_a_missing_grader_never_counts_and_identifier_flags_never_count():
    blank = _review(GATE_KEY, ["wrong", "wrong", "", "wrong", "wrong"])
    full = _review(GATE_KEY, ["wrong"] * 5)
    assert bc.hard_wrong_answers([full, blank]) == ["q1", "q3"]
    only_identifier = _review(GATE_KEY, ["fine", "wrong", "fine", "fine", "fine"])
    assert bc.hard_wrong_answers([only_identifier, only_identifier]) == []
