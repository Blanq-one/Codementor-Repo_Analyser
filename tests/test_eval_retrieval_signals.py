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
        )

    rows = script.status_table(
        [record("dev", script.HIT, 1.0), record("dev", script.NEAR_MISS, 0.0), record("h2", script.MISS, 0.0)]
    )
    by_set = {r["set"]: r for r in rows}
    assert by_set["dev"]["n"] == 2 and by_set["dev"]["hit@5"] == 0.5 and by_set["dev"]["misses"] == 1
    assert by_set["pooled"]["n"] == 3 and by_set["pooled"][script.MISS] == 1
