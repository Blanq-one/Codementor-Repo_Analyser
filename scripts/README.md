# scripts/

One line per script, taken from each script's docstring and arguments. "Model" means a language-model call; "API" means any other external service. Run each with `.venv/bin/python scripts/<name>.py --help` for its arguments.

**Never call a model or an external API**

| Script | What it does | Keys |
|---|---|---|
| `build_benchmarks.py` | Builds `eval/benchmarks.json`, the one committed summary the website shows; `--check` fails if the committed file is stale. | none |
| `count_endpoints.py` | Counts the API's routers and distinct (method, path) routes from the app itself, marking what guards each. | none |
| `eval_retrieval.py` | Scores retrieval on the fixed question sets (hit rate@k, precision@k, MRR@10, recall@20) with optional `--min-*` gates; fetches the pinned repositories from git into `--cache-dir` on first use. | none |
| `experiment_retrieval.py` | Scores the five retrieval arrangements on one split for one embedder; the `cloudflare` embedder reads cached vectors and refuses to call the provider unless `--allow-spend` is given. | none by default |
| `adoption_check.py` | Runs the retrieval configuration chosen by the environment through the server's own path and compares it with the recorded numbers (hash embedder only). | none |
| `bm25_memory.py` | Measures what the in-process BM25 cache costs in memory, in the index itself and in the whole process (hash embedder only). | none |
| `structural_eval.py` | Measures the call graph against Python's own `ast` module on pinned repositories. | none |
| `eval_overview.py` | Scores the context an overview question would send to the model; retrieval only, and it refuses to fetch repositories. | none |
| `eval_overview_detector.py` | Measures the rule-based overview detector on every question set in the repository. | none |
| `verify_fake_answers.py` | Runs the citation verifier over answers the script writes itself, not a model. | none |
| `time_overview_brief.py` | Times `build_overview_brief` on a synthetic repository of about N files. | none |
| `time_overview_request.py` | Times the overview brief inside a chat request on a pinned checkout, with a recording fake model. | none |
| `blind_compare.py score` | Scores a filled-in blind sheet (its `run` subcommand calls a model; see below). | none |

**Use the built-in stand-in model unless a key is set**

| Script | What it does | Keys |
|---|---|---|
| `time_stages.py` | Times indexing and one chat question stage by stage in a fresh process; with no key the model is replaced by an instant stand-in, so the `llm` stage excludes the model. | optional `GROQ_API_KEY` or `OPENAI_API_KEY` (a real model is called only if one is set) |
| `benchmark.py` | Times chat requests against a running server (p50 and p95 of first byte, first token and total, cold and warm); with `--start-server` and no key the stand-in answers, against a keyed server it makes real model calls. | optional, as above |

**Call a model**

| Script | What it does | Keys |
|---|---|---|
| `answer_smoke.py` | Weak deterministic check that answers cite the right file and contain one hand-written word; not an answer-quality measure and not part of CI. | model key in `.env` |
| `mode_compare.py` | Compares fast and deep mode on the same questions (time to first event and token, final time, model calls, tokens). | model key in `.env` |
| `chat_mode_compare.py` | Compares legacy and grounded chat modes on the smoke-check questions with a real model, with a session token cap. | model key in `.env` |
| `reasoning_effort_compare.py` | Compares `CODEATLAS_REASONING_EFFORT` unset against low in legacy and grounded modes, arms interleaved by question. | model key in `.env` |
| `chat_latency_probe.py` | Asks one session several questions against a running server and prints per-question cost fields; guarded by a token cap and a pacer. | model key on the server |
| `blind_compare.py run` | Asks the same questions under several server settings and writes a shuffled blind sheet for a person to grade; output stays under `.codeatlas/`. | model key in `.env` |
| `token_budget.py` | Makes one single-output-token request to Groq and reads its rate-limit headers, with this machine's recorded spend. | `GROQ_API_KEY` |

**Call the Cloudflare Workers AI embeddings API**

| Script | What it does | Keys |
|---|---|---|
| `cloudflare_probe.py` | Probes the endpoint for limits Cloudflare's docs do not state (batch size, over-long text); `--dry-run` prints the plan and cost estimate without calling. | `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` |
| `eval_cloudflare.py` | Compares Cloudflare embedding configurations and orderings on a fixed neuron budget; `--plan-only` calls nothing. | same |
| `index_cost_check.py` | Checks that batching order does not change a vector and measures what a real index costs; bypasses the vector cache. | same |

`__init__.py` is empty; it makes the folder importable for tests.
