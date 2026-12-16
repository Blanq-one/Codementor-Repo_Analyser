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
    print(f"seconds: {time.perf_counter() - started:.1f}")

    if args.json:
        payload = {
            "codementor_commit": _commit(),
            "embedder": embedder.signature(),
            "settings": settings.as_dict(),
            "status": status_table(records),
            "signal_summary": signal_summary(records),
            "questions": [{**r.as_dict(), "signals": asdict(signals_for(r))} for r in records],
        }
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
