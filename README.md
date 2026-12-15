# CodeMentor AI

CodeMentor AI answers natural-language questions about a public Git repository. It indexes the code with Tree-sitter, retrieves the most relevant files and functions, and has a language model answer from them with citations back to the source files.

It is a small project with measured but narrow evaluation (see [Results](#results) and [Limitations](#limitations)). It is not presented as production ready.

*Formerly named CodeAtlas: the Python package and the environment variables still use that name (`codeatlas/`, `CODEATLAS_*`).*

## Live demo

https://codemento-ai.vercel.app/

The hosted demo runs with the `cloudflare` embedding provider, so retrieval there is semantic. This is the maintainer's deployment setting: it is not recorded in this repository, which only contains the provider and a proposal for its settings (`docs/RESULTS.md`, "Proposal: Render settings for the semantic provider"). When that provider's daily allowance is used up, or a repository is over its document cap, questions are answered from the keyword (hash) index and the visitor is shown a note.

The demo runs on a free tier, so the first request after an idle period can be slow, and a restart clears the stored indexes: if the session-expired message appears, index the repository again.

## How it works

```mermaid
flowchart LR
    U[Repository URL] --> L[Clone with limits]
    L --> P[Tree-sitter parse<br/>files, functions, imports]
    P --> R[Records]
    R --> H[Hash index<br/>+ BM25]
    R --> C[Cloudflare index<br/>optional]
    Q[Question] --> S[Search + keyword rerank]
    H --> S
    C --> S
    S --> M[Language model]
    M --> A[Answer with citations]
    P --> G[Python call graph<br/>structural analysis]
    G -.deep mode.-> M
```

- **Ingestion** clones from github.com, gitlab.com or bitbucket.org only, with time, size and file-count limits (defaults 60 s, 100 MB, 5,000 files).
- **Retrieval** embeds the question, takes candidates from a FAISS index, fuses in a BM25 index (on by default for the hash embedder), and reranks by keyword overlap.
- **Answering** has three paths, chosen by `CODEATLAS_CHAT_MODE` and the request's `mode` (a fourth, `agents`, is opt-in and described in `.env.example`):
  - `legacy` (the code default): the path that the recorded measurements describe. One keyword/vector search with no model call, then one model call; a follow-up that leans on earlier turns costs one extra call to rewrite the question first. The server sends a status event and the retrieved file list before the model is asked, and types the finished answer out in four-word chunks, so it is not token-streamed from the model.
  - `grounded` (opt-in): one search and one model call whose tokens are streamed to the browser.
  - `deep` (per request): a LangGraph pipeline in which a planner model call chooses up to six steps from retrieval, analyst, mentor and memory (falling back to retrieval then mentor), with each step sent as it finishes.
- **Structural analysis**: a deterministic call graph built from Tree-sitter, used by the analyst agent in deep mode.

## Features and their scope

| Feature | Scope |
|---|---|
| Ask about a repository, with citations that open the cited lines | Answers are only as good as the retrieved snippets; see Limitations |
| Retrieval over files and functions | Default embedder is `hash`, a hashed bag of words, **not semantic**. Semantic search needs an opt-in provider (`cloudflare`, `fastembed`, `sentence`) and is not available for every repository: `cloudflare` has a per-repository document cap (default 600) and a daily allowance |
| Call graph and "who calls / who imports / where is it defined" | **Python files only**; other languages in a repository are ignored by the call graph. Calls on values whose type is unknown are not resolved |
| Deep analysis (planner plus up to four agents) | Opt-in per request. The default mode does not use it |
| Chat memory for follow-ups | Kept in server memory, per browser chat and repository, for at most 4 turns, expiring after 30 minutes idle; lost on restart |
| Index cache | Reuses an index when the same URL is indexed again at the same commit |
| Admin endpoints (`/explain`, `/search`, `/generate-code`, `POST /dependencies`, `/metrics`, and the API docs routes `/docs`, `/redoc`, `/openapi.json`) | Need an `X-API-Key` header equal to `CODEATLAS_API_KEY`; the endpoints the website uses do not |
| Prometheus metrics and Grafana dashboards | Local stack in `docker-compose.monitoring.yml`; the retrieval gauges come from committed eval files, not live traffic ([docs/MONITORING.md](docs/MONITORING.md)) |
| Overview brief | **Off by default in code** (`CODEATLAS_OVERVIEW_BRIEF=off`). See below |

### Overview brief (off by default)

For questions about a repository as a whole ("what does this project do?"), the brief adds a short description built without a model call: a file tree, the most-imported files, dependency names and the README's opening. When on, such a question keeps only its top 2 code snippets. It is off unless `CODEATLAS_OVERVIEW_BRIEF=on`. It was scored only on which files reach the prompt; **whether answers are better, worse or the same with it has not been tested.** Details: `docs/RESULTS.md`, "Evaluation: the overview brief".

## Results

**These are small fixed question sets, not live accuracy.** Source: [eval/benchmarks.json](eval/benchmarks.json), generated by `scripts/build_benchmarks.py` from the files in `eval/results/`; the full history with commands and commits is [docs/RESULTS.md](docs/RESULTS.md).

### Retrieval

Questions: 20 per set, over two Python repositories, itsdangerous (`672971d66a2e`) and flask (`d73fa1cdcbd8`). A hit is a retrieved record from one of the question's expected files. Both sets were scored only after the configurations had been chosen from the development questions alone (`2256e9f`). holdout2 was written about 30 minutes before that choice but not scored until after it, and it was reused in later checks, so it is not a single-use set; holdout3 was written after the choice, and each candidate was scored on it once. They disagree with one another, so no trend should be read from the gap between them.

| Set | Metric | `hash` (default; structured records, BM25 on) | `cloudflare` (opt-in; whole records, no fusion) |
|---|---|---|---|
| holdout2 (20 questions) | MRR@10 | 0.5763 | 0.5867 |
| holdout2 (20 questions) | hit@5 | 0.75 | 0.80 |
| holdout3 (20 questions) | MRR@10 | 0.6900 | 0.8042 |
| holdout3 (20 questions) | hit@5 | 0.80 | 0.95 |

The embedder is `hash` (a hashed bag of words, 384 dimensions) in the left column and Cloudflare Workers AI `@cf/baai/bge-small-en-v1.5` in the right. The original held-out split is not shown because it was reused across many runs. The two columns are not an embedder-only comparison: they also differ in record format (structured against whole), BM25 fusion (on against off) and embed clipping (none against 2,000 characters). With 20 questions, one question is 0.05 of a hit rate.

### Structural analysis

The call graph's answers to 49 structural questions (24 itsdangerous, 25 flask) were compared with Python's own `ast` on the same pinned commits: precision 1.000, recall 0.967. Two Python libraries by the same authors, with questions chosen by hand, is a small, narrow sample. Reproduce with `python scripts/structural_eval.py`. See `eval/results/structural/README.md`.

### What is not measured

- **Answer quality is checked only by weak string tests**: `scripts/answer_smoke.py` asks 15 questions (`eval/answer_smoke_questions.json`) and checks whether the expected file is cited and whether a short phrase appears. No judge model, no check that an answer is correct or complete. It costs real tokens and is not part of CI.
- End-to-end latency is not benchmarked; it depends on the model provider.

## Run it locally

Requirements: Python 3.11 (what the Dockerfile and CI use), `git`, and for the frontend Node 20 (the version CI uses).

### Backend

```bash
git clone https://github.com/shruti25838/CodeMentor-AI.git
cd CodeMentor-AI
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# edit .env: the default LLM provider is groq, so set GROQ_API_KEY
# (or set CODEATLAS_LLM_PROVIDER=openai and OPENAI_API_KEY)
uvicorn codeatlas.app.main:app --reload --port 8000
```

The API is at `http://localhost:8000`. `.env.example` has `CODEATLAS_AUTH_ENABLED=true`, so the admin endpoints answer 503 until `CODEATLAS_API_KEY` is set; set `CODEATLAS_AUTH_ENABLED=false` for local development only.

### Frontend

```bash
cd codementor-ui
npm ci
npm run dev
```

Open `http://localhost:3000`. The frontend calls `NEXT_PUBLIC_API_URL`, which defaults to `http://localhost:8000`. `http://localhost:3000` and `:3001` are in the default `CODEATLAS_ALLOWED_ORIGINS`.

### Docker

```bash
docker compose up --build
```

This builds the image and serves the API on port 8000, with indexes and state kept in `./.codeatlas` on the host. **The compose file does not pass a model key into the container, so chat does not work out of the box.** It also sets `CODEATLAS_LLM_PROVIDER=openai`, overriding the code default of `groq`. To use Groq, add to the `environment:` section of `docker-compose.yml`:

```yaml
      CODEATLAS_LLM_PROVIDER: "groq"
      GROQ_API_KEY: ${GROQ_API_KEY}
```

(replacing the `openai` provider line, and exporting `GROQ_API_KEY` in your shell). To use OpenAI, pass `OPENAI_API_KEY` the same way, and set `CODEATLAS_LLM_MODEL`: the default model name, `openai/gpt-oss-20b`, is a Groq model id. Indexing works without a key. The compose file uses the `hash` embedder and turns admin authentication off.

Optional embedding providers are not in the default image: `fastembed` is built in with `docker build --build-arg INSTALL_FASTEMBED=1 .`, and `sentence` needs `sentence-transformers`, which is not in `requirements.txt`.

### Monitoring (Prometheus and Grafana)

```bash
export CODEATLAS_API_KEY=<a key you choose>
docker compose -f docker-compose.monitoring.yml up --build
```

**`CODEATLAS_API_KEY` is required**: Prometheus reads `/metrics` with it, and compose refuses to start without it. Prometheus is on `http://localhost:9090` and Grafana on `http://localhost:3000` (first login `admin` / `admin`; this port collides with the frontend dev server). This compose file also passes no model key; see [docs/MONITORING.md](docs/MONITORING.md).

Commands in this section were checked against the files they use (requirements, Dockerfile, compose files, `package.json`, workflows). The Docker and monitoring commands, `npm ci` and `npm run dev` have not been run as part of writing this README.

## Configuration

Copy [.env.example](.env.example); every setting is documented there and a malformed numeric, true/false or retrieval setting stops the app at startup (`CODEATLAS_AUTH_ENABLED` and `CODEATLAS_INDEX_CACHE` accept only `true` or `false`). An unrecognised `CODEATLAS_LLM_PROVIDER` does not stop the app. The ones that matter, with their code defaults (`codeatlas/utils/config.py`):

| Setting | Default | Purpose |
|---|---|---|
| `CODEATLAS_LLM_PROVIDER` | `groq` | `groq` or `openai` |
| `CODEATLAS_LLM_MODEL` | `openai/gpt-oss-20b` | Model name for that provider |
| `GROQ_API_KEY` / `OPENAI_API_KEY` | unset | Keys; put them in `.env`, never in the repository |
| `CODEATLAS_EMBEDDING_PROVIDER` | `hash` | `hash`, `sentence`, `fastembed` or `cloudflare` |
| `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` | unset | Only for the `cloudflare` provider |
| `CODEATLAS_CHAT_MODE` | `legacy` | `legacy`, `grounded` or `agents` |
| `CODEATLAS_OVERVIEW_BRIEF` | `off` | `on` or `off` |
| `CODEATLAS_AUTH_ENABLED` | `true` | Admin endpoints need `CODEATLAS_API_KEY` |
| `CODEATLAS_API_KEY` | unset | Value of the `X-API-Key` header for admin endpoints |
| `CODEATLAS_ALLOWED_ORIGINS` | in `.env.example`: `http://localhost:3000,http://localhost:3001` | CORS origins |
| `CODEATLAS_INDEX_DIR`, `CODEATLAS_STATE_DIR` | `.codeatlas/indexes`, `.codeatlas/state` | Where indexes and state are stored |
| `CODEATLAS_MAX_REPO_MB`, `CODEATLAS_MAX_REPO_FILES`, `CODEATLAS_CLONE_TIMEOUT_SECONDS` | `100`, `5000`, `60` | Clone limits |
| `CODEATLAS_LLM_PER_CLIENT_PER_MINUTE` | `60` | Per-client limit on model-calling endpoints (429 over it) |

The retrieval settings (record format, BM25, reranking) default to the configuration the Results section measures; changing them changes the answers.

## Testing and CI

```bash
pip install ruff pytest pytest-cov pytest-asyncio httpx
ruff check codeatlas/ tests/
ruff format codeatlas/ tests/ --check
TESTING=true pytest tests/
cd codementor-ui && npm run lint && npm run build
```

Workflows in `.github/workflows/`: backend, frontend and retrieval-eval run on pushes and pull requests to `main`, only when files they cover change; `mirror.yml` runs on every push to every branch, and on branch or tag creation and deletion:

- [backend-ci.yml](.github/workflows/backend-ci.yml): ruff lint and format check, pytest, a Docker build, and an informational structural eval that never blocks a merge.
- [frontend-ci.yml](.github/workflows/frontend-ci.yml): `npm ci`, lint and build. It does not run `npm test`.
- [retrieval-eval.yml](.github/workflows/retrieval-eval.yml): fails if MRR@10 or recall@20 on the two 20-question sets (`--split all`) drops below the values recorded in `docs/RESULTS.md`, per repository. It uses no model key and is a required check only if branch protection says so.
- [mirror.yml](.github/workflows/mirror.yml): mirrors every push, branch and tag to a second repository.

The unit tests use fake providers; a guard test fails if one reaches a real provider. Answer quality is not covered by them, only by the weak string tests described above.

## Repository layout

```
codeatlas/            Backend: app/, controllers/, services/ (agents, retrieval, qa, parsing, ...), observability/
codementor-ui/        Next.js frontend
eval/                 Question sets (questions/), recorded results (results/), benchmarks.json
scripts/              Eval, benchmark and probe scripts
tests/                Unit and route tests
ops/                  Prometheus config and Grafana dashboards
docs/                 RESULTS.md (measurement log), MONITORING.md
.github/workflows/    CI
Dockerfile            Image (copies README.md, so it must stay at the root)
docker-compose.yml, docker-compose.monitoring.yml
requirements.txt, requirements-fastembed.txt (optional)
```

## Limitations

- Answer quality is unmeasured beyond weak string tests; do not read the retrieval numbers as answer accuracy.
- The call graph covers Python only, resolves only what imports and scope make certain, and misses some calls (recall 0.967 on the sample above).
- The default `hash` embedder is not semantic. Semantic search is opt-in, not available for every repository, and bounded by a daily allowance.
- Evaluation covers two Python libraries and small question sets; results may not carry over to other languages or larger repositories.
- The default answering path is not token-streamed.
- Chat history lives in server memory and is lost on restart.
- The overview brief is off by default, and its effect on answers is untested.
- Deep mode's planner-driven pipeline has been smoke-tested only with string checks, and its results moved with the provider's remaining quota.

## License

There is no license yet. No `LICENSE` file is in this repository, so no permission to use, copy or distribute the code is granted beyond what GitHub's terms allow.
