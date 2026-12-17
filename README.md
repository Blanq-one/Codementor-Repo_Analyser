# CodeMentor AI

CodeMentor AI is a multi-agent assistant that answers natural-language questions about a public Git repository. It indexes the code with Tree-sitter into function-level records, retrieves the most relevant files and functions with hybrid search, and has a language model answer from them with citations back to the source lines. Four chat modes trade cost against structure, from one search and one model call to a planner-driven pipeline, and a live agent trace shows what each step did.

*Formerly named CodeAtlas: the Python package and the environment variables still use that name (`codeatlas/`, `CODEATLAS_*`).*

**Live demo: https://codemento-ai.vercel.app/**

The hosted demo runs the `cloudflare` embedding provider, which is a deployment setting not recorded in this repository.

- **Hybrid retrieval, with a measured gain.** MRR@10 0.3956 to 0.5763 on holdout2 and 0.5517 to 0.6900 on holdout3, from a change that also moved the record format; 20 questions per set, two Python libraries.
- **A call graph checked against Python's `ast`.** On 49 structural questions the graph scored precision 1.000 and recall 0.967 against Python's own parser. Python files only.
- **One model call per question in the default path.** A follow-up that leans on earlier turns adds one more call, to rewrite the question first.
- **CI with a per-repository retrieval gate.** The retrieval-eval workflow fails if MRR@10 or recall@20 drops below the recorded values on either repository's 20-question sets. It uses no model key.

New here? Start with [docs/START_HERE.md](docs/START_HERE.md): what to read first, where the evidence lives, and a table of contents of the measurement log.

## How it works

```mermaid
flowchart LR
    U[Repository URL] --> L[Clone with limits]
    L --> P[Tree-sitter parse<br/>files, functions, imports]
    P --> R[Records]
    R --> H[Hash index<br/>+ BM25]
    R --> C[Cloudflare index<br/>optional]
    Q[Question] --> S[Hybrid search + keyword rerank]
    H --> S
    C --> S
    S --> M[Language model]
    M --> A[Answer with citations]
    P --> G[Python call graph<br/>structural analysis]
    G -.agents and deep modes.-> N[Analyst agent<br/>no model call]
    N -.-> M
```

- **Ingestion** clones from github.com, gitlab.com or bitbucket.org only, with time, size and file-count limits (defaults 60 s, 100 MB, 5,000 files). Tree-sitter turns each file into records for the file and for each function in it.
- **Hybrid retrieval** embeds the question, takes candidates from a FAISS index, fuses in a BM25 index (on by default for the hash embedder), and reranks by keyword overlap.
- **Semantic index (opt-in)**: with `CODEATLAS_EMBEDDING_PROVIDER=cloudflare`, repositories also get a Cloudflare Workers AI embedding index. Every such repository also gets a hash index, and when the semantic one is unavailable (the daily allowance is used up, or the repository is over its document cap, default 600) the question is answered from the keyword (hash) index and the visitor is shown a note.
- **Structural analysis**: a deterministic call graph built from Tree-sitter, used by the analyst agent in the agents and deep modes.
- **A corrective-retrieval retry was tested offline and dropped**: no relevance signal separated the questions where retrieval missed from the ones where it hit (the exploration and the decision rule are recorded in `docs/RESULTS.md`).

### Chat modes

`CODEATLAS_CHAT_MODE` sets the server's mode; a request can ask for `deep` on any server.

| Mode | Select with | Model calls per question | Use when |
|---|---|---|---|
| `legacy` (default) | `CODEATLAS_CHAT_MODE=legacy`, or leave it unset | 1; a follow-up that leans on earlier turns adds 1 (the rewrite) | You want the path the recorded measurements describe. The status event and the retrieved file list are sent before the model is asked, and the finished answer is typed out in four-word chunks |
| `grounded` | `CODEATLAS_CHAT_MODE=grounded` | 1, plus the rewrite on a follow-up | You want the model's own tokens streamed to the browser |
| `agents` | `CODEATLAS_CHAT_MODE=agents` | 1, plus the rewrite on a follow-up | You want the live agent trace and call-graph facts for structural questions. A deterministic router, below |
| `deep` | per request (`mode: deep`) | A planner call plus the steps it plans (several) | A question that needs a planned multi-step answer, at the highest cost of the four |

```mermaid
flowchart LR
    Q[Question] --> R[Deterministic router<br/>same steps every time]
    R --> ME[Memory<br/>earlier turns only]
    ME --> RE[Retrieval<br/>search, no model call]
    RE --> AN[Analyst<br/>call graph, no model call]
    AN --> MN[Mentor<br/>the one model call]
    MN --> V[Verifier<br/>optional, no model call]
    V --> A[Answer with citations]
    MN -.verifier off.-> A
```

- **Agents mode** is a deterministic router, not a model: the route is the same list for every question, memory, retrieval, analyst, mentor. Each step decides for itself whether it has anything to add. Memory contributes only when the conversation has earlier turns, retrieval is a search with no summary call, the analyst contributes only when the call graph found something (no model call), and the mentor is the one model call, over exactly the snippets whose citations are returned. A step with nothing to add is reported as skipped.
- **Citation verifier (optional)**: `CODEATLAS_CITATION_VERIFIER=on` adds a step to agents mode that makes no model call. For each citation in the answer it checks that the file exists under the repository root, that the line range lies inside the file, and that the names in the citation's own sentence appear in those lines. It flags and never rewrites. Off by default. Its flags are a hint, not proof: in the graded run (see Answer quality) all 12 of its hard flags were `file_missing`, and 11 of them named a real file under another path form (a missing `src/` prefix, an absolute server path or a package-relative path), so it over-flags path forms.
- **Agents mode stays opt-in and is not claimed to be better**: `legacy` remains the default (see Answer quality).
- **Deep mode** is planner-driven: a planner model call chooses up to six steps from retrieval, analyst, mentor and memory (falling back to retrieval then mentor), with each step sent as it finishes.
- **Live agent trace**: in agents and deep modes the chat shows each step as it runs, with its name, status and a short detail made of counts and file locations, never the question or the code.

### Caching

| What | Where it lives | Behaviour |
|---|---|---|
| Index cache | on disk, in the index folders (`CODEATLAS_INDEX_DIR`; the semantic index has its own) | Reuses an index when the same URL is indexed again at the same commit |
| BM25 cache | in process | One lexical index per repository index, capped with least-recently-used eviction (`CODEATLAS_BM25_MAX_INDEXES`) |
| Overview-brief cache | in process | Up to 16 briefs per process, least recently used dropped first, each valid only while the repository's files are unchanged |
| Repository state store | on disk, under `CODEATLAS_STATE_DIR` | The parsed repository and import graph for each indexed repository |
| Chat memory | in server memory | Per browser chat and repository, at most 4 turns, expiring after 30 minutes idle |

There is **no answer cache**: every question calls the model.

## Features

| Feature | Notes |
|---|---|
| Ask about a repository, with citations that open the cited lines | Cited files are the retrieved snippets the model was shown |
| Retrieval over files and functions | Default embedder is `hash`, a hashed bag of words; semantic search needs an opt-in provider (`cloudflare`, `fastembed`, `sentence`) |
| Admin endpoints (`/explain`, `/search`, `/generate-code`, `POST /dependencies`, `/metrics`, and the API docs routes `/docs`, `/redoc`, `/openapi.json`) | Need an `X-API-Key` header equal to `CODEATLAS_API_KEY`; the endpoints the website uses do not |
| Prometheus metrics and Grafana dashboards | Local stack in `docker-compose.monitoring.yml`; the retrieval gauges come from committed eval files, not live traffic ([docs/MONITORING.md](docs/MONITORING.md)) |
| Overview brief | Off by default in code (`CODEATLAS_OVERVIEW_BRIEF=off`). See below |

### Overview brief (off by default)

For questions about a repository as a whole ("what does this project do?"), the brief adds a short description built without a model call: a file tree, the most-imported files, dependency names and the README's opening. When on, such a question keeps only its top 2 code snippets. It is off unless `CODEATLAS_OVERVIEW_BRIEF=on`. It was scored only on which files reach the prompt; its effect on answers remains untested. The graded run included two overview questions (aq-09 and aq-10) but did not compare the brief on against off. Details: `docs/RESULTS.md`, "Evaluation: the overview brief".

## Results

Recorded results on fixed question sets, not live accuracy. Source: [eval/benchmarks.json](eval/benchmarks.json), generated by `scripts/build_benchmarks.py` from the files in `eval/results/`; the full history with commands and commits is [docs/RESULTS.md](docs/RESULTS.md).

### Retrieval

Questions: 20 per set, over two Python repositories, itsdangerous (`672971d66a2e`) and flask (`d73fa1cdcbd8`). A hit is a retrieved record from one of the question's expected files. Both sets were scored only after the configurations had been chosen from the development questions alone (`2256e9f`). holdout2 was written about 30 minutes before that choice but not scored until after it, and it was reused in later checks, so it is not a single-use set; holdout3 was written after the choice, and each candidate was scored on it once. They disagree with one another, so no trend should be read from the gap between them.

| Set | Metric | `hash` (default; structured records, BM25 on) | `cloudflare` (opt-in; whole records, no fusion) |
|---|---|---|---|
| holdout2 (20 questions) | MRR@10 | 0.5763 | 0.5867 |
| holdout2 (20 questions) | hit@5 | 0.75 | 0.80 |
| holdout3 (20 questions) | MRR@10 | 0.6900 | 0.8042 |
| holdout3 (20 questions) | hit@5 | 0.80 | 0.95 |

The embedder is `hash` (a hashed bag of words, 384 dimensions) in the left column and Cloudflare Workers AI `@cf/baai/bge-small-en-v1.5` in the right. The original held-out split is not shown because it was reused across many runs. The two columns are not an embedder-only comparison: they also differ in record format (structured against whole), BM25 fusion (on against off) and embed clipping (none against 2,000 characters). With 20 questions, one question is 0.05 of a hit rate.

The gain from the previous `hash` default (whole records, no BM25 fusion) to the current one is MRR@10 0.3956 to 0.5763 on holdout2 and 0.5517 to 0.6900 on holdout3 (`eval/benchmarks.json`, `experiments.splits_compared`). The change bundled structured records with BM25 fusion, so it does not isolate fusion.

### Structural analysis

The call graph's answers to 49 structural questions (24 itsdangerous, 25 flask) were compared with Python's own `ast` on the same pinned commits: precision 1.000, recall 0.967. Two Python libraries by the same authors, with questions chosen by hand, is a narrow sample. Reproduce with `python scripts/structural_eval.py`. See `eval/results/structural/README.md`.

### Answer quality

Ten questions at the pinned commits above (itsdangerous and flask) were answered under four configurations: `default` (`legacy`), `agents`, `agents-verifier` (agents with the citation verifier on) and `agents-edges` (agents, verifier on, feedback edges on). The 40 answers were graded blind by two graders, using the rubric correctness 0 to 2, citation support 0 to 2, and an invented flag. Mean correctness per grader, in the order `default`, `agents`, `agents-verifier`, `agents-edges`:

| Grader | `default` | `agents` | `agents-verifier` | `agents-edges` |
|---|---|---|---|---|
| Grader 1 | 1.0 | 1.0 | 0.9 | 0.9 |
| Grader 2 | 1.3 | 1.3 | 1.2 | 1.2 |

The invented flag was raised on one answer, under `agents`, and both graders flagged that same answer; no answer under the other three configurations was flagged.

**No configuration differed detectably from `default`.** The differences were 0.0 to 0.1 against a 0.25 threshold set in advance, and the graders agreed in direction. The graders agreed exactly on 28 of 40 correctness scores and within one point on all 40. Ten questions cannot separate small differences, both graders know the project and the questions were written by the project's author, and the blinding was partial (the labels A to D were in the same order for every question, and one grader's sheet showed which arm a cited file came from). Details, commands and conditions: [docs/RESULTS.md](docs/RESULTS.md).

The earlier string checks are still the only automatic answer checks: `scripts/answer_smoke.py` asks 15 questions (`eval/answer_smoke_questions.json`) and checks whether the expected file is cited and whether a short phrase appears. It has no judge model and does not check that an answer is correct or complete. It costs real tokens and is not part of CI. End-to-end latency is not benchmarked; it depends on the model provider.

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

The Docker, monitoring, `npm ci` and `npm run dev` commands were checked against the files they use and have not been run as part of writing this README.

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
| `CODEATLAS_CITATION_VERIFIER` | `off` | `on` or `off`; only the `agents` mode reads it |
| `CODEATLAS_FEEDBACK_EDGES` | `off` | `on` or `off`; only the `agents` mode reads it |
| `CODEATLAS_OVERVIEW_BRIEF` | `off` | `on` or `off` |
| `CODEATLAS_AUTH_ENABLED` | `true` | Admin endpoints need `CODEATLAS_API_KEY` |
| `CODEATLAS_API_KEY` | unset | Value of the `X-API-Key` header for admin endpoints |
| `CODEATLAS_ALLOWED_ORIGINS` | in `.env.example`: `http://localhost:3000,http://localhost:3001` | CORS origins |
| `CODEATLAS_INDEX_DIR`, `CODEATLAS_STATE_DIR` | `.codeatlas/indexes`, `.codeatlas/state` | Where indexes and state are stored |
| `CODEATLAS_MAX_REPO_MB`, `CODEATLAS_MAX_REPO_FILES`, `CODEATLAS_CLONE_TIMEOUT_SECONDS` | `100`, `5000`, `60` | Clone limits |
| `CODEATLAS_LLM_PER_CLIENT_PER_MINUTE` | `60` | Per-client limit on model-calling endpoints (429 over it) |

`CODEATLAS_FEEDBACK_EDGES` adds a bounded verifier-to-mentor retry in agents mode. It stayed off because the adoption gate was not met and the graded run showed no effect; the retry fired mostly on false path flags, so that run does not test whether a retry repairs a real invented citation.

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

The unit tests use fake providers; a guard test fails if one reaches a real provider.

## Repository layout

```
codeatlas/            Backend: app/, controllers/, services/ (agents, retrieval, qa, parsing, ...), observability/
codementor-ui/        Next.js frontend
eval/                 Question sets (questions/), recorded results (results/), benchmarks.json
scripts/              Eval, benchmark and probe scripts (see scripts/README.md)
tests/                Unit and route tests
ops/                  Prometheus config and Grafana dashboards
docs/                 START_HERE.md, RESULTS.md (measurement log), MONITORING.md
.github/workflows/    CI
Dockerfile            Image (copies README.md, so it must stay at the root)
docker-compose.yml, docker-compose.monitoring.yml
requirements.txt, requirements-fastembed.txt (optional)
```

## Limitations

- **Answer quality** was graded on ten questions by two graders who know the project and wrote the questions, with partial blinding, and no configuration differed detectably from `default`. Ten questions cannot separate small differences. Do not read the retrieval numbers as answer accuracy.
- **Retrieval figures** cover two Python libraries and 20-question sets whose subjects were chosen by hand. One question is 0.05 of a hit rate, holdout2 and holdout3 disagree with one another, the original held-out split is omitted because it was reused, and the `hash` and `cloudflare` columns differ in more than the embedder. Results may not carry over to other languages or larger repositories.
- **The hybrid-retrieval gain** is measured for a change that bundled structured records with BM25 fusion, so it is not attributable to fusion alone.
- **The call graph** covers Python only, resolves only what imports and scope make certain (calls on values whose type is unknown are not resolved), and misses some calls (recall 0.967 on the 49-question sample above); other languages in a repository are ignored by it.
- **The default `hash` embedder is not semantic.** Semantic search is opt-in, not available for every repository (the `cloudflare` provider has a per-repository document cap, default 600, and a daily allowance), and the hosted demo's embedding provider is the maintainer's deployment setting, not recorded in this repository.
- **The hosted demo** runs on a free tier: the first request after an idle period can be slow, and a restart clears the stored indexes. If the session-expired message appears, index the repository again.
- **Streaming:** the default (`legacy`) and `agents` answers are not token-streamed; the finished answer is typed out in four-word chunks.
- **State is per process.** Chat history and the overview-brief cache live in server memory and are lost on restart or not shared between workers.
- **Agents mode and the citation verifier** are opt-in and off by default. The verifier checks that a citation matches the repository, not that the answer is true, and its flags are a hint, not proof: in the graded run all 12 of its hard flags were `file_missing` and 11 of them named a real file under another path form, so it over-flags path forms.
- **Deep mode** costs the most model calls of the four modes; its planner-driven pipeline has been smoke-tested only with string checks, and its results moved with the provider's remaining quota.
- **The overview brief** is off by default and was scored only on which files reach the prompt.
- **The corrective-retrieval result** above is recorded in `docs/RESULTS.md`.
- **Commands in "Run it locally"** were checked against the files they use (requirements, Dockerfile, compose files, `package.json`, workflows). The Docker and monitoring commands, `npm ci` and `npm run dev` have not been run as part of writing this README.
