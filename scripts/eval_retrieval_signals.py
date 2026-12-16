"""Can a relevance signal computed with no model call tell that retrieval was weak?

    python scripts/eval_retrieval_signals.py --json eval/results/experiments/retrieval-signals.json

Nothing is built in the serving path and nothing here calls a model, an API or a server. The
embedder is forced to `hash` (local arithmetic) whatever the environment says, and every
question goes through retrieval **as the default path does it**: the server's own retrieval
settings and index options for the hash provider (stopwords dropped, 20 vector candidates,
BM25 fused in by reciprocal rank fusion, keyword-overlap rerank, structured records), through
`AnswerService.retrieve`. The effective settings are printed first.

For each question of the four sets - dev, held-out (the `test` split of the two original files),
holdout2 and holdout3 - the script records:

* the top 20 and top 5 candidates after the rerank, each with its vector rank, its BM25 rank and
  its fusion score (None where a list did not hold it);
* whether an expected file is in the top 5 (**hit**), only in the top 20 (**near miss**: the
  pool already held it, so only reordering can help) or in neither (**miss**: a wider pool or a
  second search is the only thing that could).

A *miss* in the sense of the signal analysis is "no expected file in the top 5", which is a
near miss or an absent one.

**The decision rule** (fixed here, before any fresh set is scored; constants `ADOPT_SET`,
`OTHER_SETS`, `MAX_TRIGGER_RATE`, `MOST`, functions `kill_verdict` and `decide`):

* *Kill.* A signal is one detector rule (a signal at one threshold). If, on the pooled
  exploration, no single detector rule that fires on at most 25% of questions catches **more than
  half** of the misses, the corrective retry is not built and the work stops. A union of two
  rules is reported but does not count: it is picked from hundreds of unions on 80 questions.
* *Adopt* a signal-triggered corrective retry only if **all** of these hold, scored with the
  retry on and off over the same questions: (1) on holdout4 (20 fresh questions) both hit@5 and
  MRR@10 are **strictly higher** with the retry; (2) on dev, held-out, holdout2 and holdout3 neither
  hit@5 nor MRR@10 is lower with the retry; (3) the trigger fires on **at most 25%** of the
  questions of every one of those five sets. Anything else is "do not adopt".

    python scripts/eval_retrieval_signals.py decide --baseline OFF.json --retry ON.json

Both files are `{"sets": {"dev": {"n": 20, "hit@5": 0.9, "mrr@10": 0.74, "triggered": 4}, ...}}`
(`triggered` is read from the retry file). Exit status 0 means adopt, 1 means do not.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

# The provider is part of what is being measured, so it is set here and not read from the
# environment: this must run before `codeatlas.app.di` caches a config.
os.environ["CODEATLAS_EMBEDDING_PROVIDER"] = "hash"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from codeatlas.app.di import get_config, get_embedder, get_retrieval_settings, index_options  # noqa: E402
from codeatlas.models.repository import Repository  # noqa: E402
from codeatlas.services.eval.basic_eval import hit_at_k, reciprocal_rank  # noqa: E402
from codeatlas.services.eval.retrieval_eval import (  # noqa: E402
    EvalSettings,
    IndexSettings,
    QuestionSet,
    checkout,
    load_question_set,
)
from codeatlas.services.parsing.tree_sitter_parser import TreeSitterAstParser  # noqa: E402
from codeatlas.services.qa.answer_service import (  # noqa: E402
    AnswerService,
    _is_test_path,
    _without_stopwords,
)
from codeatlas.services.retrieval.faiss_retriever import FaissCodeRetriever  # noqa: E402
from codeatlas.services.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion  # noqa: E402
from codeatlas.services.retrieval.hash_embedder import STOPWORDS, split_identifier  # noqa: E402
from codeatlas.services.retrieval.indexing import CodeIndexService  # noqa: E402

CACHE_DIR = ROOT / ".codeatlas" / "eval-repos"
QUESTIONS = ROOT / "eval" / "questions"

# (name of the set, split to select, question files). Names are the ones used in docs/RESULTS.md.
SETS: list[tuple[str, str, list[Path]]] = [
    ("dev", "dev", [QUESTIONS / "itsdangerous.json", QUESTIONS / "flask.json"]),
    ("heldout", "test", [QUESTIONS / "itsdangerous.json", QUESTIONS / "flask.json"]),
    ("holdout2", "holdout2", [QUESTIONS / "holdout2" / "itsdangerous.json", QUESTIONS / "holdout2" / "flask.json"]),
    ("holdout3", "holdout3", [QUESTIONS / "holdout3" / "itsdangerous.json", QUESTIONS / "holdout3" / "flask.json"]),
]

POOL = 20
TOP = 5
RANKED_DEPTH = 10

HIT, NEAR_MISS, MISS = "hit", "near_miss", "miss"


def classify(top5: list[str], pool: list[str], expected: set[str]) -> str:
    """hit: an expected file is in the top 5; near miss: only in the rest of the pool; else miss."""
    if hit_at_k(top5, expected, TOP):
        return HIT
    if hit_at_k(pool, expected, POOL):
        return NEAR_MISS
    return MISS


def fusion_scores(rankings: list[list[str]], k: int = DEFAULT_RRF_K) -> dict[str, float]:
    """Each record's reciprocal-rank-fusion score: the sum of 1 / (k + rank) over the lists holding it.

    The arithmetic of `reciprocal_rank_fusion`, which returns the order and not the scores. The
    collection checks that sorting by these scores gives the order that function gives.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, record_id in enumerate(ranking, start=1):
            scores[record_id] = scores.get(record_id, 0.0) + 1.0 / (k + rank)
    return scores


@dataclass
class Candidate:
    """One record in a question's pool, in the order the rerank put it (final_rank 1 is first)."""

    final_rank: int
    path: str
    record_id: str
    scope: str
    start_line: int | None
    end_line: int | None
    vector_rank: int | None
    bm25_rank: int | None
    fusion_rank: int | None
    fusion_score: float | None


@dataclass
class QuestionRecord:
    set: str
    id: str
    repo: str
    question: str
    expected: list[str]
    status: str
    hit_rank: int | None  # 1-based rank in the final order of the first expected file, within the pool
    rr: float  # reciprocal rank over the first 10, as MRR@10 reads it
    candidates: list[Candidate]  # the pool, final order; the first five are the top 5
    vector_pool: list[str]  # the vector search's own top 20, as record ids
    bm25_pool: list[str]  # BM25's own top 20, as record ids
    # The fusion score of each function (or whole-file record) in the fused pool, best window of
    # it, highest first. The signals read the top score and the gap from this, so a function's
    # second window never counts as a runner-up. Empty when BM25 is off.
    fused_unit_scores: list[float]
    # What the signals read. Kept out of the JSON: text is the repository's, not a result.
    texts: list[str] | None = None  # snippet text of each candidate, clipped as the model sees one
    top5_snippets: list[str] | None = None  # the top five through `snippets_for`, the budgeted set

    def top5_paths(self) -> list[str]:
        return [c.path for c in self.candidates[:TOP]]

    def pool_paths(self) -> list[str]:
        return [c.path for c in self.candidates]

    def as_dict(self) -> dict:
        data = asdict(self)
        data.pop("texts")
        data.pop("top5_snippets")
        return data


def effective_settings() -> tuple[EvalSettings, object]:
    """The server's retrieval settings and index options for the hash provider, and its embedder."""
    config = get_config()
    options = index_options(config)
    index = IndexSettings(
        max_chars=options["max_chars"],
        prefix_metadata=options["prefix_metadata"],
        batch_size=options.get("batch_size", 64),
        record_format=options["record_format"],
        window_chars=options["window_chars"],
        window_overlap=options["window_overlap"],
    )
    return EvalSettings(retrieval=get_retrieval_settings(), index=index), get_embedder()


def build_service(question_set: QuestionSet, root: Path, embedder, settings: EvalSettings):
    """Index the checkout in memory like /analyze-repo does; the service that searches it."""
    repo_id = f"signals-{question_set.name}"
    repository = Repository(
        repo_id=repo_id,
        name=question_set.name,
        url=question_set.repo_url,
        root_path=str(root.resolve()),
        ingested_at=datetime.now(UTC),
        commit=question_set.commit,
    )
    parsed = TreeSitterAstParser().parse_repository(repository)
    retriever = FaissCodeRetriever()
    CodeIndexService(
        embedder=embedder,
        retriever=retriever,
        max_chars=settings.index.max_chars,
        prefix_metadata=settings.index.prefix_metadata,
        batch_size=settings.index.batch_size,
        record_format=settings.index.record_format,
        window_chars=settings.index.window_chars,
        window_overlap=settings.index.window_overlap,
    ).index_repository(repository, parsed)
    service = AnswerService(retriever=retriever, embedder=embedder, llm=None, settings=settings.retrieval)
    return service, retriever, repo_id


def _relative(path: str, root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return Path(path).as_posix()


def collect_set(
    set_name: str, question_set: QuestionSet, split: str, root: Path, embedder, settings: EvalSettings
) -> list[QuestionRecord]:
    """Every question of one repository's file for one split, retrieved as the default path does."""
    service, retriever, repo_id = build_service(question_set, root, embedder, settings)
    retrieval = settings.retrieval
    records: list[QuestionRecord] = []
    for q in question_set.select(split):
        # The two lists, read the way `retrieve_with_note` reads them, so their ranks are the
        # ranks that were fused. The final order is then taken from `retrieve` itself and checked
        # against this replay: a signal computed on a pool the server would not have built is a
        # measurement of something else.
        search_text = _without_stopwords(q.question) if retrieval.drop_stopwords else q.question
        depth = max(POOL, retrieval.candidates)
        vector = retriever.search(repo_id, embedder.embed_query(search_text), depth)
        lexical: list = []
        if retrieval.bm25_enabled:
            index = service._bm25_index(retriever, repo_id, retrieval)
            if index is not None and len(index):
                lexical = index.search(search_text, depth if retrieval.bm25_depth == 0 else retrieval.bm25_depth)
        v_ids = [r.record_id for r in vector]
        b_ids = [r.record_id for r in lexical]
        if lexical:
            fused = reciprocal_rank_fusion([vector, lexical], k=retrieval.bm25_rrf_k)[:depth]
            scores = fusion_scores([v_ids, b_ids], k=retrieval.bm25_rrf_k)
        else:
            fused = list(vector)
            scores = {}
        fused_ids = [r.record_id for r in fused]
        if scores:
            # The same tie-break as the fusion: equal scores keep the order of first appearance.
            first_seen = {rid: i for i, rid in enumerate(dict.fromkeys(v_ids + b_ids))}
            replay = sorted(scores, key=lambda rid: (-scores[rid], first_seen[rid]))[:depth]
            if replay != fused_ids:
                raise RuntimeError(f"{q.id}: replayed fusion scores do not give the fused order")

        final = service.retrieve(repo_id, q.question, top_k=POOL)
        # Dedupe runs after the rerank and keeps a function's best-reranked window, which need not
        # be the window a dedupe in fused order would keep: compare the functions, not the windows.
        if {_unit(r) for r in final} != {_unit(r) for r in fused}:
            raise RuntimeError(f"{q.id}: the replayed pool is not the pool `retrieve` reranked")

        v_rank = {rid: i for i, rid in enumerate(v_ids, start=1)}
        b_rank = {rid: i for i, rid in enumerate(b_ids, start=1)}
        f_rank = {rid: i for i, rid in enumerate(fused_ids, start=1)}
        candidates = [
            Candidate(
                final_rank=i,
                path=_relative(r.metadata.get("path", ""), root),
                record_id=r.record_id,
                scope=r.scope,
                start_line=_int(r.metadata.get("start_line")),
                end_line=_int(r.metadata.get("end_line")),
                vector_rank=v_rank.get(r.record_id),
                bm25_rank=b_rank.get(r.record_id),
                fusion_rank=f_rank.get(r.record_id),
                fusion_score=round(scores[r.record_id], 6) if r.record_id in scores else None,
            )
            for i, r in enumerate(final, start=1)
        ]
        expected = set(q.expected_files)
        pool_paths = [c.path for c in candidates]
        top5_paths = pool_paths[:TOP]
        hit_rank = next((i for i, p in enumerate(pool_paths, start=1) if p in expected), None)
        record = QuestionRecord(
            set=set_name,
            id=q.id,
            repo=question_set.name,
            question=q.question,
            expected=sorted(expected),
            status=classify(top5_paths, pool_paths, expected),
            hit_rank=hit_rank,
            rr=round(reciprocal_rank(pool_paths[:RANKED_DEPTH], expected), 4),
            candidates=candidates,
            vector_pool=v_ids,
            bm25_pool=b_ids,
            fused_unit_scores=_unit_scores(fused, scores),
            texts=[service._snippet_for(r).text for r in final],
            top5_snippets=[s.text for s in service.snippets_for(final[:TOP])],
        )
        records.append(record)
    return records


def _unit_scores(fused: list, scores: dict[str, float]) -> list[float]:
    best: dict[str, float] = {}
    for record in fused:
        if record.record_id in scores:
            unit = _unit(record)
            best[unit] = max(best.get(unit, 0.0), scores[record.record_id])
    return sorted((round(v, 6) for v in best.values()), reverse=True)


def _unit(record) -> str:
    """What dedupe treats as one result: a function (all its windows), or the record itself."""
    return record.metadata.get("function_id") or record.record_id


def _int(value) -> int | None:
    try:
        return int(value) if value else None
    except (TypeError, ValueError):
        return None


def collect(cache_dir: Path = CACHE_DIR, sets=None) -> tuple[list[QuestionRecord], EvalSettings, object]:
    settings, embedder = effective_settings()
    records: list[QuestionRecord] = []
    for name, split, files in sets or SETS:
        for path in files:
            question_set = load_question_set(path)
            root = checkout(question_set, cache_dir)
            records.extend(collect_set(name, question_set, split, root, embedder, settings))
    return records, settings, embedder


def set_names(records: list[QuestionRecord]) -> list[str]:
    return list(dict.fromkeys(r.set for r in records))


def status_table(records: list[QuestionRecord]) -> list[dict]:
    """Per set and pooled: questions, hit@5, MRR@10, and the hit / near miss / miss counts."""
    rows = []
    for name in [*set_names(records), "pooled"]:
        rs = [r for r in records if name == "pooled" or r.set == name]
        n = len(rs)
        count = {s: sum(r.status == s for r in rs) for s in (HIT, NEAR_MISS, MISS)}
        rows.append(
            {
                "set": name,
                "n": n,
                "hit@5": round(count[HIT] / n, 4) if n else 0.0,
                "mrr@10": round(sum(r.rr for r in rs) / n, 4) if n else 0.0,
                **count,
                "misses": count[NEAR_MISS] + count[MISS],
            }
        )
    return rows


def print_status(rows: list[dict]) -> None:
    print(f"{'set':<10}{'n':>4}{'hit@5':>8}{'MRR@10':>8}{'hit':>5}{'near':>6}{'absent':>8}{'misses':>8}")
    for r in rows:
        print(
            f"{r['set']:<10}{r['n']:>4}{r['hit@5']:>8.3f}{r['mrr@10']:>8.3f}"
            f"{r[HIT]:>5}{r[NEAR_MISS]:>6}{r[MISS]:>8}{r['misses']:>8}"
        )


# ---------------------------------------------------------------------------------------------
# Signals. Each is computed from what retrieval returned and the question alone: no model call.
# ---------------------------------------------------------------------------------------------

_BACKTICKED = re.compile(r"`([^`\s]+)`")
_CALL = re.compile(r"\b([A-Za-z_][A-Za-z0-9_.]*)\(\)")
_SNAKE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+_?\b|\b[A-Z][A-Z0-9]*_(?![A-Za-z0-9])")
_CAMEL = re.compile(r"\b(?:[A-Z]{2,}[a-z][A-Za-z0-9]*|[A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]*)+|[a-z]+[A-Z][A-Za-z0-9]*)\b")
_DOTTED = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b")
_CAPITALISED = re.compile(r"\b[A-Z][a-z]{2,}\b")
_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def question_identifiers(question: str) -> list[str]:
    """Names a question uses that a snippet could contain verbatim, in order of first appearance.

    A name is: a backticked token, `name()`, a snake_case or SCREAMING_CASE word (a trailing
    underscore is kept, so `FLASK_` is one), a CamelCase word (`URLSafeTimedSerializer`,
    `OSError`), a dotted path, or a capitalised word that is **not the first word of the
    question** (`Signer`, `Flask`). A first word is skipped because every question starts with a
    capital. All-caps words without an underscore (`JSON`, `SHA`) are not names here.
    """
    found: list[str] = []

    def add(token: str) -> None:
        token = token.strip(".,;:?!'\"()")
        if len(token) >= 3 and token.lower() not in STOPWORDS and token not in found:
            found.append(token)

    for pattern in (_BACKTICKED, _CALL):
        for match in pattern.finditer(question):
            add(match.group(1))
    for pattern in (_SNAKE, _CAMEL, _DOTTED):
        for match in pattern.finditer(question):
            add(match.group(0))
    first = _WORD.search(question)
    for match in _CAPITALISED.finditer(question):
        if first is None or match.start() != first.start():
            add(match.group(0))
    return found


def identifier_match(identifiers: list[str], text: str) -> tuple[list[str], float | None]:
    """Which identifiers occur in the text (case-sensitive), and the share. None with no identifiers."""
    if not identifiers:
        return [], None
    present = [i for i in identifiers if i in text]
    return present, len(present) / len(identifiers)


def keyword_coverage(question: str, text: str) -> float | None:
    """Share of the question's content words found among the text's words and identifier parts.

    Not one of the four signals asked for: identifier match has nothing to read in a question that
    names no identifier, which is most of them, so this is the same idea over ordinary words.
    """
    words = {w.lower() for w in _WORD.findall(question) if len(w) >= 3 and w.lower() not in STOPWORDS}
    if not words:
        return None
    seen: set[str] = set()
    for token in _WORD.findall(text):
        seen.add(token.lower())
        seen.update(split_identifier(token))
    return len(words & seen) / len(words)


def list_overlap(first: list[str], second: list[str], k: int) -> float:
    """|first[:k] and second[:k]| / k: how much the two retrievers agree on their best k."""
    return len(set(first[:k]) & set(second[:k])) / k


@dataclass
class Signals:
    identifiers: list[str]
    identifiers_found: list[str]
    id_match: float | None  # None: the question names no identifier, the signal abstains
    kw_cover: float | None  # extra signal, see keyword_coverage
    overlap5: float  # vector and BM25 top 5, shared records / 5
    overlap20: float
    top_fusion: float | None  # None when BM25 was off, so nothing was fused
    fusion_gap: float | None
    top5_files: int  # distinct files in the top 5
    top5_test_files: int
    all_tests: bool  # every one of the top 5 is a test file
    one_file: bool  # all of the top 5 are the same file


def signals_for(record: QuestionRecord) -> Signals:
    top5 = record.candidates[:TOP]
    text = "\n".join(record.top5_snippets or [])
    identifiers = question_identifiers(record.question)
    present, share = identifier_match(identifiers, text)
    units = record.fused_unit_scores
    paths = [c.path for c in top5]
    tests = [_is_test_path(p) for p in paths]
    return Signals(
        identifiers=identifiers,
        identifiers_found=present,
        id_match=share,
        kw_cover=keyword_coverage(record.question, text),
        overlap5=list_overlap(record.vector_pool, record.bm25_pool, TOP),
        overlap20=list_overlap(record.vector_pool, record.bm25_pool, POOL),
        top_fusion=units[0] if units else None,
        fusion_gap=round(units[0] - units[1], 6) if len(units) > 1 else None,
        top5_files=len(set(paths)),
        top5_test_files=sum(tests),
        all_tests=bool(tests) and all(tests),
        one_file=bool(paths) and len(set(paths)) == 1,
    )


def signal_summary(records: list[QuestionRecord]) -> list[dict]:
    """Per set and pooled: how many questions each signal could read, and its mean over hits and misses."""
    rows = []
    for name in [*set_names(records), "pooled"]:
        rs = [r for r in records if name == "pooled" or r.set == name]
        sig = [(r, signals_for(r)) for r in rs]

        def mean(values):
            values = [v for v in values if v is not None]
            return round(sum(values) / len(values), 4) if values else None

        row = {"set": name, "n": len(rs), "with_identifiers": sum(bool(s.identifiers) for _, s in sig)}
        for label, pick in (
            ("id_match", lambda s: s.id_match),
            ("kw_cover", lambda s: s.kw_cover),
            ("overlap5", lambda s: s.overlap5),
            ("overlap20", lambda s: s.overlap20),
            ("top_fusion", lambda s: s.top_fusion),
            ("fusion_gap", lambda s: s.fusion_gap),
        ):
            row[f"{label}_hit"] = mean(pick(s) for r, s in sig if r.status == HIT)
            row[f"{label}_miss"] = mean(pick(s) for r, s in sig if r.status != HIT)
        row["one_file"] = sum(s.one_file for _, s in sig)
        row["all_tests"] = sum(s.all_tests for _, s in sig)
        rows.append(row)
    return rows


def print_signal_summary(rows: list[dict]) -> None:
    print("signal means, over hits / over misses (a near miss counts as a miss)")
    labels = ("id_match", "kw_cover", "overlap5", "overlap20", "top_fusion", "fusion_gap")
    print(
        f"{'set':<10}{'n':>4}{'w/ids':>6}  " + "".join(f"{label:>17}" for label in labels) + f"{'1file':>7}{'tests':>7}"
    )
    for r in rows:
        cells = "".join(f"{_pair(r[f'{label}_hit'], r[f'{label}_miss']):>17}" for label in labels)
        print(f"{r['set']:<10}{r['n']:>4}{r['with_identifiers']:>6}  {cells}{r['one_file']:>7}{r['all_tests']:>7}")


def _pair(hit, miss) -> str:
    f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    return f"{f(hit)} / {f(miss)}"


# ---------------------------------------------------------------------------------------------
# Exploration, on the four sets pooled. Everything below is read off the same 80 questions the
# thresholds are looked at on, so a threshold that does well here is in-sample by construction.
# ---------------------------------------------------------------------------------------------

TRIGGER_CAP = 0.25  # the most questions a detector may fire on, as a share, to be worth a retry


@dataclass
class Detector:
    signal: str
    rule: str
    fires: object  # Callable[[Signals], bool]; an abstaining signal does not fire


def _below(pick, limit):
    def fires(s: Signals) -> bool:
        value = pick(s)
        return value is not None and value < limit

    return fires


def _quantile(values: list[float], share: float) -> float:
    ordered = sorted(values)
    return ordered[min(int(share * len(ordered)), len(ordered) - 1)]


def build_detectors(sigs: list[Signals]) -> list[Detector]:
    """Every signal at a spread of thresholds. A fusion threshold is a pooled quantile, so it is
    named by the share of questions it would fire on and the value it comes to."""
    found = [
        Detector("id_match", "no identifier found (==0)", _below(lambda s: s.id_match, 1e-9)),
        Detector("id_match", "under half found (<0.5)", _below(lambda s: s.id_match, 0.5)),
        Detector("id_match", "any identifier missing (<1)", _below(lambda s: s.id_match, 1.0)),
    ]
    found += [Detector("kw_cover", f"<{t}", _below(lambda s: s.kw_cover, t)) for t in (0.4, 0.5, 0.6, 0.7, 0.8)]
    found += [Detector("overlap@5", f"<{t}", _below(lambda s: s.overlap5, t)) for t in (0.2, 0.4, 0.6)]
    found += [Detector("overlap@20", f"<{t}", _below(lambda s: s.overlap20, t)) for t in (0.1, 0.2, 0.3, 0.4)]
    for label, pick in (("top_fusion", lambda s: s.top_fusion), ("fusion_gap", lambda s: s.fusion_gap)):
        values = [pick(s) for s in sigs if pick(s) is not None]
        for share in (0.1, 0.2, 0.3, 0.4, 0.5):
            if values:
                limit = _quantile(values, share)
                found.append(Detector(label, f"<{limit:.4f} (lowest {int(share * 100)}%)", _below(pick, limit)))
    found += [
        Detector("composition", "all top 5 one file", lambda s: s.one_file),
        Detector("composition", "all top 5 test files", lambda s: s.all_tests),
        Detector("composition", "one file or all tests", lambda s: s.one_file or s.all_tests),
    ]
    return found


def score_detector(det: Detector, records: list[QuestionRecord], sigs: list[Signals]) -> dict:
    """Precision and recall for 'no expected file in the top 5', and the trigger rate per set."""
    fired = [det.fires(s) for s in sigs]
    miss = [r.status != HIT for r in records]
    tp = sum(f and m for f, m in zip(fired, miss, strict=True))
    n_fired, n_miss = sum(fired), sum(miss)
    per_set = {}
    for name in set_names(records):
        idx = [i for i, r in enumerate(records) if r.set == name]
        per_set[name] = round(sum(fired[i] for i in idx) / len(idx), 3)
    caught = [r.status for r, f in zip(records, fired, strict=True) if f and r.status != HIT]
    return {
        "signal": det.signal,
        "rule": det.rule,
        "fired": n_fired,
        "rate": round(n_fired / len(records), 3),
        "rate_by_set": per_set,
        "tp": tp,
        "precision": round(tp / n_fired, 3) if n_fired else None,
        "recall": round(tp / n_miss, 3) if n_miss else None,
        "caught_near": caught.count(NEAR_MISS),
        "caught_absent": caught.count(MISS),
        "under_cap": n_fired / len(records) <= TRIGGER_CAP,
    }


def best_pairs(dets: list[Detector], records: list[QuestionRecord], sigs: list[Signals], top: int = 5) -> list[dict]:
    """The unions of two detectors with the best recall inside the trigger cap (ties: precision).

    80 questions and 14 misses: choosing the best of a few hundred unions is as in-sample as a
    search gets. It is here to see whether anything at all gets past a single signal.
    """
    miss = [r.status != HIT for r in records]
    fired = [[d.fires(s) for s in sigs] for d in dets]
    results = []
    for i in range(len(dets)):
        for j in range(i + 1, len(dets)):
            if dets[i].signal == dets[j].signal:
                continue
            both = [a or b for a, b in zip(fired[i], fired[j], strict=True)]
            n = sum(both)
            if n == 0 or n / len(records) > TRIGGER_CAP:
                continue
            tp = sum(f and m for f, m in zip(both, miss, strict=True))
            results.append((tp / sum(miss), tp / n, i, j, n, tp))
    results.sort(reverse=True)
    return [
        {
            "rule": f"{dets[i].signal} {dets[i].rule}  OR  {dets[j].signal} {dets[j].rule}",
            "fired": n,
            "rate": round(n / len(records), 3),
            "tp": tp,
            "precision": round(prec, 3),
            "recall": round(rec, 3),
        }
        for rec, prec, i, j, n, tp in results[:top]
    ]


def promotion_experiment(records: list[QuestionRecord], sigs: list[Signals]) -> dict:
    """Would promoting lower-ranked candidates by identifier match have fixed the near misses?

    Offline, on the recorded pool: reorder a question's 20 candidates by how many of the
    question's identifiers their snippet holds (most first, the rerank's order breaking ties).
    `all` does it to every question that names an identifier; `fired` only where some identifier
    is absent from the top 5 (the detector's firing rule). A question that names none is left
    alone either way.
    """

    def after(r: QuestionRecord, s: Signals, only_when_fired: bool) -> list[str]:
        paths = r.pool_paths()
        if not s.identifiers or (only_when_fired and (s.id_match is None or s.id_match >= 1.0)):
            return paths
        counts = [sum(i in text for i in s.identifiers) for text in r.texts or []]
        order = sorted(range(len(paths)), key=lambda k: (-counts[k], k))
        return [paths[k] for k in order]

    out: dict = {}
    for variant, only_fired in (("all", False), ("fired", True)):
        near = [i for i, r in enumerate(records) if r.status == NEAR_MISS]
        fixed = broken = 0
        hits_after = rr_after = 0.0
        for r, s in zip(records, sigs, strict=True):
            paths = after(r, s, only_fired)
            expected = set(r.expected)
            now_hit = hit_at_k(paths[:TOP], expected, TOP)
            hits_after += now_hit
            rr_after += reciprocal_rank(paths[:RANKED_DEPTH], expected)
            if r.status == NEAR_MISS and now_hit:
                fixed += 1
            if r.status == HIT and not now_hit:
                broken += 1
        n = len(records)
        out[variant] = {
            "near_misses": len(near),
            "near_misses_naming_an_identifier": sum(bool(sigs[i].identifiers) for i in near),
            "near_misses_fixed": fixed,
            "hits_broken": broken,
            "hit@5_before": round(sum(r.status == HIT for r in records) / n, 4),
            "hit@5_after": round(hits_after / n, 4),
            "mrr@10_before": round(sum(r.rr for r in records) / n, 4),
            "mrr@10_after": round(rr_after / n, 4),
        }
    return out


# Recorded retrieval results for the cloudflare embedder (no API is called here): the counts the
# recorded hit@5 and recall@20 imply. `whole` is what the server runs for cloudflare today.
EXPERIMENTS = ROOT / "eval" / "results" / "experiments"
RECORDED_CLOUDFLARE = [
    # (set, record format, file, how to read it)
    ("dev", "whole", EXPERIMENTS / "arrangements-dev-cloudflare.json", "overall.current"),
    ("dev", "structured", EXPERIMENTS / "structured-dev-cloudflare.json", "overall.current"),
    ("heldout", "whole", ROOT / "eval" / "results" / "cloudflare" / "test.json", "results.keyword"),
    ("heldout", "structured", EXPERIMENTS / "chosen-heldout-cloudflare.json", "overall.current"),
    ("holdout2", "whole", EXPERIMENTS / "holdout2-default-cloudflare.json", "overall.current"),
    ("holdout2", "structured", EXPERIMENTS / "holdout2-chosen-cloudflare.json", "overall.current"),
    ("holdout3", "whole", EXPERIMENTS / "holdout3-default-cloudflare.json", "overall.current"),
    ("holdout3", "structured", EXPERIMENTS / "holdout3-chosen-cloudflare.json", "overall.current"),
]


def recorded_cloudflare(entries=None) -> list[dict]:
    """Per set and record format: questions, misses (no expected file in the top 5), how many of
    them were near misses (in the top 20) and how many absent, from the recorded hit@5 and recall@20."""
    rows = []
    for set_name, record_format, path, how in entries or RECORDED_CLOUDFLARE:
        data = json.loads(path.read_text(encoding="utf-8"))
        if how == "overall.current":
            n, hit5, recall20 = (data["overall"]["current"][k] for k in ("questions", "hit@5", "recall@20"))
        else:  # eval/results/cloudflare/*.json: per repository, so weight by questions
            repos = data["results"][0]["repos"]
            counts = [(m["questions"], m["orderings"]["keyword"]) for m in repos.values()]
            n = sum(q for q, _ in counts)
            hit5 = sum(q * o["hit@5"] for q, o in counts) / n
            recall20 = sum(q * o["recall@20"] for q, o in counts) / n
        rows.append(
            {
                "set": set_name,
                "record_format": record_format,
                "n": n,
                "hit@5": hit5,
                "misses": round(n * (1 - hit5)),
                "near_misses": round(n * (recall20 - hit5)),
                "absent": round(n * (1 - recall20)),
                "source": _relative(str(path), ROOT),
            }
        )
    return rows


def explore(records: list[QuestionRecord]) -> dict:
    sigs = [signals_for(r) for r in records]
    dets = build_detectors(sigs)
    table = [score_detector(d, records, sigs) for d in dets]
    misses = [r for r in records if r.status != HIT]
    return {
        "detectors": table,
        "best_pairs": best_pairs(dets, records, sigs),
        "promotion": promotion_experiment(records, sigs),
        "misses": [
            {
                "set": r.set,
                "id": r.id,
                "status": r.status,
                "hit_rank": r.hit_rank,
                "question": r.question,
                "expected": r.expected,
                **{k: v for k, v in asdict(signals_for(r)).items() if k != "identifiers_found"},
            }
            for r in misses
        ],  # fmt: skip
        "cloudflare_recorded": recorded_cloudflare(),
        "kill": kill_verdict(table),
    }


def print_exploration(ex: dict, status: list[dict]) -> None:
    pooled = next(r for r in status if r["set"] == "pooled")
    near, absent = pooled[NEAR_MISS], pooled[MISS]
    print(f"\nmisses (no expected file in the top 5), pooled: {pooled['misses']} of {pooled['n']}")
    print(f"  near misses (expected file in the top 20, only reordering can help): {near}")
    print(f"  absent (not in the top 20, only a wider or second search can help):  {absent}")
    if pooled["misses"]:
        print(f"  near-miss share of misses: {near / pooled['misses']:.1%}")
        print(
            f"  base miss rate (the precision of a detector that fires at random): {pooled['misses'] / pooled['n']:.3f}"
        )
    names = [k for k in ex["detectors"][0]["rate_by_set"]]
    print(f"\ndetectors, 'fires' = predicts a miss; * = under the {TRIGGER_CAP:.0%} trigger cap")
    print("kw_cover is an extra signal (identifier match over ordinary words), not one of the four asked for")
    head = f"{'signal':<12}{'rule':<34}{'fired':>6}{'rate':>6}  " + "".join(f"{n[:8]:>9}" for n in names)
    print(head + f"{'prec':>7}{'recall':>7}{'near':>6}{'absent':>7}")
    for d in ex["detectors"]:
        prec = "-" if d["precision"] is None else f"{d['precision']:.2f}"
        rec = "-" if d["recall"] is None else f"{d['recall']:.2f}"
        by_set = "".join(f"{d['rate_by_set'][n]:>9.2f}" for n in names)
        mark = "*" if d["under_cap"] else " "
        print(
            f"{d['signal']:<12}{d['rule']:<34}{d['fired']:>6}{d['rate']:>5.2f}{mark} {by_set}"
            f"{prec:>7}{rec:>7}{d['caught_near']:>6}{d['caught_absent']:>7}"
        )
    print("\nbest unions of two signals inside the cap (in-sample, 80 questions):")
    for p in ex["best_pairs"]:
        print(
            f"  recall {p['recall']:.2f} precision {p['precision']:.2f} fired {p['fired']} ({p['rate']:.2f}): {p['rule']}"
        )
    print("\nidentifier promotion, offline (reorder the 20 candidates by identifiers held):")
    for variant, p in ex["promotion"].items():
        print(
            f"  {variant:<6} near misses {p['near_misses']} (naming an identifier: {p['near_misses_naming_an_identifier']}), "
            f"fixed {p['near_misses_fixed']}, hits broken {p['hits_broken']}; "
            f"hit@5 {p['hit@5_before']:.3f} -> {p['hit@5_after']:.3f}, MRR@10 {p['mrr@10_before']:.3f} -> {p['mrr@10_after']:.3f}"
        )
    print("\nrecorded cloudflare results (counts implied by recorded hit@5 and recall@20)")
    print(f"{'set':<10}{'records':<12}{'n':>4}{'hit@5':>8}{'misses':>8}{'near':>6}{'absent':>8}")
    for c in ex["cloudflare_recorded"]:
        print(
            f"{c['set']:<10}{c['record_format']:<12}{c['n']:>4}{c['hit@5']:>8.3f}{c['misses']:>8}"
            f"{c['near_misses']:>6}{c['absent']:>8}"
        )
    k = ex["kill"]
    print(
        f"\nkill condition ({k['needed']}): best single rule is {k['best_rule']} with recall {k['best_recall']}, "
        f"precision {k['best_precision']}, rate {k['best_rate']} -> {'KILL' if k['kill'] else 'not killed'}"
    )
    print("\nthe misses, one per line: set id status | id_match kw_cover overlap5 overlap20 top_fusion files")
    for m in ex["misses"]:
        idm = "-" if m["id_match"] is None else f"{m['id_match']:.2f}"
        print(
            f"  {m['set']:<9}{m['id']:<14}{m['status']:<10}| {idm:>5} {m['kw_cover'] or 0:.2f} {m['overlap5']:.1f} "
            f"{m['overlap20']:.2f} {m['top_fusion'] or 0:.4f} {m['top5_files']}"
        )


# ---------------------------------------------------------------------------------------------
# The decision rule. Written and committed before holdout4 exists; see the module docstring.
# ---------------------------------------------------------------------------------------------

ADOPT_SET = "holdout4"
OTHER_SETS = ("dev", "heldout", "holdout2", "holdout3")
MAX_TRIGGER_RATE = TRIGGER_CAP  # at most 25% of a set's questions
MOST = 0.5  # "most misses": strictly more than this share of them
_EPS = 1e-9


def kill_verdict(detectors: list[dict]) -> dict:
    """Kill if no single detector rule inside the trigger cap catches most of the misses."""
    inside = [d for d in detectors if d["rate"] <= MAX_TRIGGER_RATE and d["recall"] is not None]
    best = max(inside, key=lambda d: (d["recall"], d["precision"] or 0.0), default=None)
    killed = best is None or best["recall"] <= MOST
    return {
        "kill": killed,
        "best_rule": None if best is None else f"{best['signal']} {best['rule']}",
        "best_recall": None if best is None else best["recall"],
        "best_precision": None if best is None else best["precision"],
        "best_rate": None if best is None else best["rate"],
        "needed": f"recall above {MOST} at a trigger rate of at most {MAX_TRIGGER_RATE}",
    }


def decide(baseline: dict, retry: dict) -> dict:
    """Adopt or not, from the retry-off and retry-on metrics of each set. Every failed condition is listed."""
    reasons: list[str] = []
    off, on = baseline["sets"], retry["sets"]
    for name in (ADOPT_SET, *OTHER_SETS):
        for source, label in ((off, "baseline"), (on, "retry")):
            if name not in source:
                raise ValueError(f"the {label} file has no set {name!r}")
    for metric in ("hit@5", "mrr@10"):
        if not on[ADOPT_SET][metric] > off[ADOPT_SET][metric] + _EPS:
            reasons.append(f"{ADOPT_SET} {metric} did not rise: {off[ADOPT_SET][metric]} -> {on[ADOPT_SET][metric]}")
    for name in OTHER_SETS:
        for metric in ("hit@5", "mrr@10"):
            if on[name][metric] < off[name][metric] - _EPS:
                reasons.append(f"{name} {metric} fell: {off[name][metric]} -> {on[name][metric]}")
    for name in (ADOPT_SET, *OTHER_SETS):
        rate = on[name]["triggered"] / on[name]["n"]
        if rate > MAX_TRIGGER_RATE + _EPS:
            reasons.append(f"{name} trigger rate {rate:.3f} is above {MAX_TRIGGER_RATE}")
    return {"adopt": not reasons, "reasons": reasons}


def run_decide(args) -> int:
    try:
        baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
        retry = json.loads(args.retry.read_text(encoding="utf-8"))
        verdict = decide(baseline, retry)
    except (OSError, ValueError, KeyError) as exc:
        print(f"cannot decide: {exc}")
        return 2
    print("ADOPT" if verdict["adopt"] else "DO NOT ADOPT")
    for reason in verdict["reasons"]:
        print(f"  - {reason}")
    return 0 if verdict["adopt"] else 1


def _commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True)
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True, text=True
        )
    except OSError:
        return "unknown"
    return sha.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "decide":
        parser = argparse.ArgumentParser(prog="eval_retrieval_signals.py decide")
        parser.add_argument("decide")
        parser.add_argument("--baseline", type=Path, required=True)
        parser.add_argument("--retry", type=Path, required=True)
        return run_decide(parser.parse_args())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--json", type=Path, help="write every question's record here")
    args = parser.parse_args()

    started = time.perf_counter()
    records, settings, embedder = collect(args.cache_dir)
    print(f"codementor commit: {_commit()}")
    print(f"embedder: {embedder.signature()}")
    print(f"settings: {json.dumps(settings.as_dict(), separators=(',', ':'))}")
    print_status(status_table(records))
    print()
    print_signal_summary(signal_summary(records))
    exploration = explore(records)
    print_exploration(exploration, status_table(records))
    print(f"seconds: {time.perf_counter() - started:.1f}")

    if args.json:
        payload = {
            "codementor_commit": _commit(),
            "embedder": embedder.signature(),
            "settings": settings.as_dict(),
            "status": status_table(records),
            "signal_summary": signal_summary(records),
            "exploration": exploration,
            "questions": [{**r.as_dict(), "signals": asdict(signals_for(r))} for r in records],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
