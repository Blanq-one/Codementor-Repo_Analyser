"""`scripts/eval_retrieval_signals.py`: what it records per question, with no model and no network."""

from dataclasses import replace

from codeatlas.services.eval.retrieval_eval import EvalSettings, IndexSettings, Question, QuestionSet
from codeatlas.services.qa.answer_service import RetrievalSettings
from codeatlas.services.retrieval.fusion import reciprocal_rank_fusion
from codeatlas.services.retrieval.hash_embedder import HashEmbeddingService
from codeatlas.services.retrieval.record_format import STRUCTURED, with_record_format
from scripts import eval_retrieval_signals as script


def test_classify_separates_hit_near_miss_and_miss():
    pool = ["a.py", "b.py", "c.py", "d.py", "e.py", "f.py", "g.py"]
    assert script.classify(pool[:5], pool, {"c.py"}) == script.HIT
    assert script.classify(pool[:5], pool, {"g.py"}) == script.NEAR_MISS
    assert script.classify(pool[:5], pool, {"zzz.py"}) == script.MISS
    # Any expected file counts, so one of two in the top five is a hit.
    assert script.classify(pool[:5], pool, {"g.py", "a.py"}) == script.HIT


def test_fusion_scores_are_the_arithmetic_of_reciprocal_rank_fusion():
    class R:
        def __init__(self, record_id):
            self.record_id = record_id

    first, second = ["a", "b", "c"], ["c", "a", "d"]
    scores = script.fusion_scores([first, second], k=60)
    assert scores["a"] == 1 / 61 + 1 / 62
    assert scores["d"] == 1 / 63
    fused = [r.record_id for r in reciprocal_rank_fusion([[R(i) for i in first], [R(i) for i in second]], k=60)]
    assert fused == sorted(scores, key=lambda i: -scores[i])


def _repo(tmp_path):
    (tmp_path / "signing.py").write_text(
        "def sign_value(value, secret):\n    return value + secret\n\n\ndef verify_signature(value, secret):\n"
        "    return sign_value(value, secret) == value\n"
    )
    (tmp_path / "cookies.py").write_text("def set_cookie(name, value):\n    return name + '=' + value\n")
    (tmp_path / "routing.py").write_text("def add_route(path, view):\n    return path, view\n")
    return tmp_path


def test_collect_set_records_ranks_scores_and_status(tmp_path):
    root = _repo(tmp_path)
    question_set = QuestionSet(
        name="tiny",
        repo_url="https://example.invalid/tiny",
        commit="0" * 40,
        questions=[
            Question("q1", "dev", "How is a value signed with the secret?", frozenset({"signing.py"})),
            Question("q2", "dev", "Where is a cookie set?", frozenset({"missing.py"})),
        ],
    )
    settings = EvalSettings(
        retrieval=replace(RetrievalSettings(), candidates=20, bm25_enabled=True, drop_stopwords=True),
        index=IndexSettings(record_format=STRUCTURED),
    )
    embedder = with_record_format(HashEmbeddingService(), STRUCTURED)

    records = script.collect_set("dev", question_set, "dev", root, embedder, settings)

    assert [r.id for r in records] == ["q1", "q2"]
    q1, q2 = records
    assert q1.status == script.HIT and q1.hit_rank is not None and q1.hit_rank <= 5
    assert q2.status == script.MISS and q2.hit_rank is None and q2.rr == 0.0
    # Ranks are positions in the two searches; a fused candidate carries a score.
    top = q1.candidates[0]
    assert top.final_rank == 1
    assert top.vector_rank is not None or top.bm25_rank is not None
    assert top.fusion_score is not None and top.fusion_score > 0
    assert q1.texts is not None and len(q1.texts) == len(q1.candidates)
    # The JSON form carries no repository text.
    assert "texts" not in q1.as_dict() and "top5_snippets" not in q1.as_dict()


def test_status_table_counts_each_set_and_the_pool(tmp_path):
    def record(set_name, status, rr):
        return script.QuestionRecord(
            set=set_name,
            id="x",
            repo="r",
            question="q",
            expected=["a"],
            status=status,
            hit_rank=None,
            rr=rr,
            candidates=[],
            vector_pool=[],
            bm25_pool=[],
            fused_unit_scores=[],
        )

    rows = script.status_table(
        [record("dev", script.HIT, 1.0), record("dev", script.NEAR_MISS, 0.0), record("h2", script.MISS, 0.0)]
    )
    by_set = {r["set"]: r for r in rows}
    assert by_set["dev"]["n"] == 2 and by_set["dev"]["hit@5"] == 0.5 and by_set["dev"]["misses"] == 1
    assert by_set["pooled"]["n"] == 3 and by_set["pooled"][script.MISS] == 1


def test_question_identifiers_finds_names_and_skips_the_first_word_and_plain_words():
    ids = script.question_identifiers
    assert ids("What is the difference between Serializer and URLSafeTimedSerializer?") == [
        "URLSafeTimedSerializer",
        "Serializer",
    ]
    assert ids("Why does it catch OSError and OverflowError?") == ["OSError", "OverflowError"]
    assert ids("How are FLASK_ variables read, and what does send_from_directory() do?") == [
        "send_from_directory",
        "FLASK_",
    ]
    assert ids("How does `Signer.sign` work with request.files?") == ["Signer.sign", "request.files", "Signer"]
    # The first word is always capitalised and is not a name; ordinary words and JSON are not names.
    assert ids("Signature check: how does the JSON encoder order keys?") == []
    assert ids("Where is the session cookie signed?") == []


def test_identifier_match_is_exact_and_abstains_without_identifiers():
    assert script.identifier_match([], "anything") == ([], None)
    assert script.identifier_match(["Signer", "signer"], "class Signer:") == (["Signer"], 0.5)
    assert script.identifier_match(["Signer"], "class Other:") == ([], 0.0)


def test_keyword_coverage_reads_words_and_identifier_parts():
    text = "def verify_signature(value):\n    return unsign(value)"
    assert script.keyword_coverage("verify signature", text) == 1.0
    assert script.keyword_coverage("verify the cookie", text) == 0.5
    assert script.keyword_coverage("how does the", text) is None


def test_list_overlap_counts_shared_records_in_the_best_k():
    assert script.list_overlap(["a", "b", "c"], ["c", "a", "x"], 3) == 2 / 3
    assert script.list_overlap(["a", "b", "c"], ["c", "x", "y"], 1) == 0.0
    assert script.list_overlap([], [], 5) == 0.0


def test_signals_for_reads_composition_fusion_and_identifiers():
    def cand(rank, path):
        return script.Candidate(rank, path, f"r{rank}", "function", 1, 2, rank, rank, rank, 0.03)

    def record(paths, units, question="How does Signer sign?", snippets=("class Signer",)):
        return script.QuestionRecord(
            set="dev", id="x", repo="r", question=question, expected=["a"], status=script.MISS, hit_rank=None,
            rr=0.0, candidates=[cand(i, p) for i, p in enumerate(paths, start=1)], vector_pool=["r1", "r2"],
            bm25_pool=["r2", "r9"], fused_unit_scores=units, top5_snippets=list(snippets),
        )  # fmt: skip

    one = script.signals_for(record(["src/a.py"] * 5, [0.032, 0.030]))
    assert one.one_file and not one.all_tests and one.top5_files == 1
    assert one.id_match == 1.0 and one.identifiers_found == ["Signer"]
    assert one.top_fusion == 0.032 and one.fusion_gap == 0.002
    assert one.overlap5 == 0.2  # r2 is in both top fives

    tests = script.signals_for(
        record(["tests/test_a.py", "tests/test_b.py", "conftest.py", "tests/c.py", "a/tests/d.py"], [], snippets=())
    )
    assert tests.all_tests and tests.top5_test_files == 5 and not tests.one_file
    assert tests.id_match == 0.0 and tests.top_fusion is None and tests.fusion_gap is None


def _sig(**kw):
    base = dict(
        identifiers=[], identifiers_found=[], id_match=None, kw_cover=1.0, overlap5=1.0, overlap20=1.0,
        top_fusion=0.03, fusion_gap=0.01, top5_files=3, top5_test_files=0, all_tests=False, one_file=False,
    )  # fmt: skip
    return script.Signals(**{**base, **kw})


def _rec(set_name, status, expected=("a.py",), paths=(), texts=None, question="q"):
    cands = [script.Candidate(i, p, f"r{i}", "function", 1, 2, i, i, i, 0.03) for i, p in enumerate(paths, start=1)]
    return script.QuestionRecord(
        set=set_name, id="x", repo="r", question=question, expected=list(expected), status=status, hit_rank=None,
        rr=0.0, candidates=cands, vector_pool=[], bm25_pool=[], fused_unit_scores=[], texts=texts,
    )  # fmt: skip


def test_score_detector_precision_recall_rate_and_near_miss_split():
    records = [
        _rec("dev", script.HIT), _rec("dev", script.NEAR_MISS), _rec("h2", script.MISS), _rec("h2", script.HIT),
    ]  # fmt: skip
    sigs = [_sig(kw_cover=0.9), _sig(kw_cover=0.1), _sig(kw_cover=0.2), _sig(kw_cover=0.3)]
    det = script.Detector("kw", "<0.5", script._below(lambda s: s.kw_cover, 0.5))
    row = script.score_detector(det, records, sigs)
    assert (row["fired"], row["tp"], row["rate"]) == (3, 2, 0.75)
    assert row["precision"] == 0.667 and row["recall"] == 1.0
    assert (row["caught_near"], row["caught_absent"]) == (1, 1)
    assert row["rate_by_set"] == {"dev": 0.5, "h2": 1.0} and not row["under_cap"]


def test_an_abstaining_signal_never_fires():
    det = script.Detector("id", "<1", script._below(lambda s: s.id_match, 1.0))
    assert not det.fires(_sig(id_match=None)) and det.fires(_sig(id_match=0.5))


def test_promotion_moves_a_candidate_holding_the_identifier_into_the_top_five():
    paths = ["a.py", "b.py", "c.py", "d.py", "e.py", "f.py"]
    texts = ["x", "x", "x", "x", "x", "def verify_signature(): pass"]
    near = _rec("dev", script.NEAR_MISS, expected=("f.py",), paths=paths, texts=texts, question="verify_signature?")
    quiet = _rec("dev", script.HIT, expected=("a.py",), paths=paths, texts=texts, question="no names here")
    sigs = [
        _sig(identifiers=["verify_signature"], id_match=0.0),
        _sig(),
    ]
    out = script.promotion_experiment([near, quiet], sigs)
    assert out["all"]["near_misses_fixed"] == 1 and out["all"]["hits_broken"] == 0
    assert out["fired"]["near_misses_fixed"] == 1
    # A question whose identifiers are all already in the top five is left alone when only firing ones move.
    held = [_sig(identifiers=["verify_signature"], id_match=1.0), _sig()]
    assert script.promotion_experiment([near, quiet], held)["fired"]["near_misses_fixed"] == 0


def test_recorded_cloudflare_counts_misses_near_misses_and_absent(tmp_path):
    flat = tmp_path / "flat.json"
    flat.write_text('{"overall": {"current": {"questions": 20, "hit@5": 0.8, "recall@20": 0.95}}}')
    results = tmp_path / "results.json"
    results.write_text(
        '{"results": [{"repos": {"a": {"questions": 10, "orderings": {"keyword": {"hit@5": 0.9, "recall@20": 1.0}}},'
        ' "b": {"questions": 10, "orderings": {"keyword": {"hit@5": 0.9, "recall@20": 1.0}}}}}]}'
    )
    rows = script.recorded_cloudflare(
        [("s", "whole", flat, "overall.current"), ("t", "whole", results, "results.keyword")]
    )
    assert rows[0]["misses"] == 4 and rows[0]["near_misses"] == 3 and rows[0]["absent"] == 1
    assert rows[1]["misses"] == 2 and rows[1]["near_misses"] == 2 and rows[1]["absent"] == 0


def _detector_rows(*rows):
    return [
        {"signal": "s", "rule": f"r{i}", "rate": r, "recall": rec, "precision": 0.3} for i, (r, rec) in enumerate(rows)
    ]


def test_kill_verdict_needs_most_misses_inside_the_cap():
    # Recall 0.64 but over the cap does not count; 0.5 is not "most"; above half inside the cap is.
    assert script.kill_verdict(_detector_rows((0.38, 0.64), (0.2, 0.5)))["kill"]
    assert not script.kill_verdict(_detector_rows((0.38, 0.64), (0.25, 0.57)))["kill"]
    assert script.kill_verdict([])["kill"]


def _sets(**changes):
    base = {
        n: {"n": 20, "hit@5": 0.8, "mrr@10": 0.7, "triggered": 4}
        for n in ("dev", "heldout", "holdout2", "holdout3", "holdout4")
    }
    for name, change in changes.items():
        base[name] = {**base[name], **change}
    return {"sets": base}


def test_decide_adopts_only_when_every_condition_holds():
    off = _sets()
    assert script.decide(off, _sets(holdout4={"hit@5": 0.85, "mrr@10": 0.72}))["adopt"]


def test_decide_refuses_each_failed_condition():
    off = _sets()
    up = {"hit@5": 0.85, "mrr@10": 0.72}
    flat = script.decide(off, _sets(holdout4={"hit@5": 0.85}))  # mrr@10 unchanged on holdout4
    assert not flat["adopt"] and "holdout4 mrr@10 did not rise" in flat["reasons"][0]
    fell = script.decide(off, _sets(holdout4=up, holdout2={"mrr@10": 0.69}))
    assert not fell["adopt"] and "holdout2 mrr@10 fell" in fell["reasons"][0]
    busy = script.decide(off, _sets(holdout4={**up, "triggered": 6}))
    assert not busy["adopt"] and "trigger rate 0.300" in busy["reasons"][0]
    five_of_twenty = script.decide(off, _sets(holdout4={**up, "triggered": 5}))
    assert five_of_twenty["adopt"]


def test_decide_rejects_a_file_missing_a_set():
    import pytest

    off = _sets()
    del off["sets"]["holdout4"]
    with pytest.raises(ValueError, match="holdout4"):
        script.decide(off, _sets())


def test_decide_command_exit_status(tmp_path, monkeypatch, capsys):
    import json

    off, on = tmp_path / "off.json", tmp_path / "on.json"
    off.write_text(json.dumps(_sets()))
    on.write_text(json.dumps(_sets(holdout4={"hit@5": 0.85, "mrr@10": 0.72})))
    monkeypatch.setattr("sys.argv", ["x", "decide", "--baseline", str(off), "--retry", str(on)])
    assert script.main() == 0 and "ADOPT" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["x", "decide", "--baseline", str(off), "--retry", str(off)])
    assert script.main() == 1 and "DO NOT ADOPT" in capsys.readouterr().out
    monkeypatch.setattr("sys.argv", ["x", "decide", "--baseline", str(off), "--retry", str(tmp_path / "none.json")])
    assert script.main() == 2
