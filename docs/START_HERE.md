# Start here

One page for a reader who has not seen this repository. Everything below points at a file; nothing here is a new measurement.

## What to read first

1. [README.md](../README.md): what the system does and how to run it.
2. This page: where the evidence is.
3. [docs/RESULTS.md](RESULTS.md): the measurement log, one `###` entry per change or check, each with a command, a dataset, a date and a commit.
4. [scripts/README.md](../scripts/README.md): one line per script, saying whether it calls a model or an external API and whether it needs keys.
5. [docs/MONITORING.md](MONITORING.md): the Prometheus and Grafana stack.

## Where the evidence lives

| What | Where |
|---|---|
| The summary the website shows | `eval/benchmarks.json`, built by `scripts/build_benchmarks.py` (`--check` fails if it is stale) |
| Retrieval question sets | `eval/questions/` (`itsdangerous.json`, `flask.json`, `holdout2/`, `holdout3/`), overview sets in `eval/questions/overview/` |
| Answer-quality questions (not yet graded) | `eval/questions/answer_quality/questions.json`; the protocol is the entry "Protocol: answer quality, fixed before any model answered a question" |
| Structural (call graph) questions | `eval/structural_questions.json` |
| Recorded result files | `eval/results/` (`experiments/`, `cloudflare/`, `structural/`, and the original dev and test files) |
| The retrieval CI gate | `.github/workflows/retrieval-eval.yml`, thresholds per repository, copied from `docs/RESULTS.md` |
| Reproducing a number | the `Command:` line of the `docs/RESULTS.md` entry that records it |

## Headline results

Source: `eval/benchmarks.json`. These are recorded results on fixed question sets, not live accuracy. Both repositories are Python libraries by the same authors, pinned by commit: itsdangerous (`672971d66a2e`) and flask (`d73fa1cdcbd8`).

**Retrieval**, 20 questions per set, itsdangerous and flask together (holdout2 and holdout3 are the two sets scored after the configurations were chosen). One question is 0.05 of a hit rate, and the two sets disagree with one another, so do not read a trend from the gap between them.

| Set | Metric | `hash` (default; structured records, BM25 fusion on) | `cloudflare` (opt-in; whole records, no fusion) |
|---|---|---|---|
| holdout2 (20 questions) | MRR@10 | 0.5763 | 0.5867 |
| holdout2 (20 questions) | hit@5 | 0.75 | 0.8 |
| holdout3 (20 questions) | MRR@10 | 0.69 | 0.8042 |
| holdout3 (20 questions) | hit@5 | 0.8 | 0.95 |

The previous `hash` default (whole records, no BM25 fusion) scored MRR@10 0.3956 on holdout2 and 0.5517 on holdout3 (`eval/benchmarks.json`, `experiments.splits_compared`). The change that replaced it bundled two things, structured records and BM25 fusion, so the gain is not attributable to fusion alone.

**Structural analysis**: 49 questions (24 itsdangerous, 25 flask; 26 development, 23 held out) compared with Python's own `ast`: precision 1.0, recall 0.9673, 45 exact. All four disagreements are misses by the graph; none is a call the graph claimed and `ast` did not find. Python only.

**System facts**: 12 routers and 21 routes (12 open, 9 need a key, 5 rate-limited), counted from the app by `scripts/count_endpoints.py`.

**Answer quality**: graded run pending. The only answer checks recorded are string tests (`scripts/answer_smoke.py`: is the expected file cited, does one hand-written word appear), which do not measure whether an answer is correct.

## Contents of docs/RESULTS.md

`docs/RESULTS.md` has no batch headings: it is one chronological list of 149 `###` entries after the `# Results` title. The table groups them by line range; every entry title is searchable with `grep -n '^### ' docs/RESULTS.md`.

| Lines | Entries | What the entries cover |
|---|---|---|
| 5-177 | 18 | Hardening and the first product fixes: clone limits, URL allow-list, rate limits, admin keys, demo messages; per-stage timing, the index cache, chat memory |
| 178-269 | 6 | Retrieval baseline and tuning, chat latency, endpoint counts, Prometheus and Grafana, the first retrieval CI gate |
| 270-537 | 26 | Agent pipeline fixes, the Python call graph and its `ast` evaluation, deep mode, fast against deep, the first answer smoke checks, quota handling |
| 538-1210 | 25 | Embedding providers: fastembed, the Cloudflare Workers AI probe, provider, cost estimates, neuron budget and its dashboard checks, per-index fallback |
| 1211-1298 | 5 | The committed benchmarks summary, `GET /eval/benchmarks`, and the Benchmarks section of the evaluation page |
| 1299-1509 | 7 | holdout2, BM25, five retrieval arrangements, structured records, the configuration decision, the held-out checks |
| 1510-1634 | 4 | The grounded chat mode, its comparison with legacy, the Experiments table, the server-path retrieval check |
| 1635-1868 | 8 | holdout3, the rule it was read by, the proposal for the new defaults |
| 1869-2043 | 5 | Per-index-kind settings, the BM25 cache cap, the per-repository retrieval CI gate, the hash default change, documented settings |
| 2044-2294 | 8 | Reasoning effort, the early file list, dashboard fixes, what a chat session spends |
| 2295-2642 | 7 | The discarded default-path model call removed and re-measured, early status events, fixes, the 429 canary |
| 2643-2838 | 4 | The blind comparison harness, and the clock fixes in the pacers |
| 2839-3032 | 6 | Startup settings line, expired-session messages, liveness probe, repository-ID routes |
| 3033-3393 | 13 | Overview questions: rule, labels, the overview brief and detector, its cache, wiring, and evaluation |
| 3394-3487 | 7 | README fact-checks, the `agents` chat mode and citation verifier, the answer-quality protocol |
