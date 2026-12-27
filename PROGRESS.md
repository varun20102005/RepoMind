# RepoMind development log

[README and setup](README.md) · [Benchmarks](#benchmarks) · [Tests](#tests) · [Next milestones](#next-milestones)

**27 December 2026 | Step 37 local release checks**

The FastAPI and React workspace supports multiple repositories. See the Step 24 record below for the Windows measurements and remaining browser checks. The earlier CLI and experiment notes are retained.

## Milestone history

| Changes | Work completed | Evidence or decision |
|---|---|---|
| 001–005 | Set up Python 3.11 on Windows, a virtual environment, Git, dependency tracking, and ignore rules. | Initial commit `d2e5c20`. The project uses the installed Python 3.11 interpreter. |
| 006–010 | Added GitHub cloning, local checkout reuse, recursive file filtering, and source metadata. | Ingestion commit `164de96`. The Click run loaded 126 files. |
| 011–013 | Added WordPiece tokenization, token IDs, and repository token counts. | Tokenization commit `70cf30a`. Most files exceeded the embedding model's content budget. |
| 014–017 | Split files into overlapping windows and retained character offsets, file paths, and line ranges. | Eight chunking tests passed. Pytest discovery now stays inside the project's tests directory. |
| 018–020 | Generated normalized MiniLM embeddings in CPU batches. Saved NumPy vectors and JSON metadata in matching order. | All 2,539 vectors were finite and normalized. Every extracted chunk passed the model input-length check. |
| 021–024 | Built exact cosine search in NumPy, ranked the top five chunks, and added a fallback for weak evidence. | A four-question check retained two relevant queries and rejected two unrelated ones. |
| 025–027 | Added local Qdrant storage, batch upserts, retrieval, and a NumPy comparison benchmark. | Reopening the collection returned 2,539 points. Benchmark execution was confirmed, but aggregate timings and agreement were not recorded. |
| 028–035 | Added evidence prompts, Gemini streaming, numbered citations, token usage, cancellation, and fallback to local passages. | The first successful answer cited four retrieved passages. Two HTTP 503 responses exposed a long wait before output. |
| 036–040 | Changed from repeated primary attempts to one attempt per configured model. Added HTTP timeouts, failure simulations, and a live latency check. | The primary model completed the comparison run. The second model returned HTTP 504 after streaming began. |
| 041–044 | Implemented BM25, Reciprocal Rank Fusion (RRF), and Python definition lookup using the abstract syntax tree (AST). | A query for `parse_args` showed that ranking mentions alone cannot establish where a method is defined. |
| 045–048 | Integrated definition routing, exact identifier matching, hybrid ranking, Maximal Marginal Relevance (MMR), and streaming generation. | The hybrid CLI is implemented. A comparison against labeled Click questions remains open. |

## Benchmarks

### Indexing the Click snapshot

| Measurement | Observed value |
|---|---:|
| Input files | 86 Python and 40 Markdown |
| Source lines | 39,830 |
| Characters | 1,339,819 |
| Tokens before chunking | 400,496 |
| Files above 254 content tokens | 101 of 126 (80.16%) |
| Largest file by token count | `tests/test_options.py` (46,920) |
| Window / overlap / stride | 200 / 40 / 160 tokens |
| Chunks | 2,539 |
| Tokens per window, minimum / mean / maximum | 17 / 195.75 / 200 |
| Token positions including overlap | 497,016 |
| Repeated token positions | 96,520 (+24.10%) |
| Embedding matrix | 2,539 × 384, float32 |
| Raw matrix size | 3.72 MiB |
| CPU embedding run | About 50 seconds across 80 batches |
| Persistent Qdrant collection | `pallets_click`, cosine distance, 2,539 points |
| BM25 vocabulary | 8,158 terms |

The embedding model was `sentence-transformers/all-MiniLM-L6-v2`. Its 256-token input budget includes special tokens. The 200-token windows leave room for those tokens. Overlap reduces boundary loss but can still split a function across chunks.

### Dense retrieval and abstention

The first NumPy implementation always returned five results. These six queries established a baseline before filtering.

| Query topic | Top cosine score | Search time |
|---|---:|---:|
| Command-line arguments | 0.7764 | 83.97 ms |
| Greeting | 0.1600 | 12.63 ms |
| Exceptions | 0.5363 | 9.88 ms |
| Hidden password input | 0.4160 | 9.57 ms |
| Progress bars | 0.6008 | 8.94 ms |
| Backpropagation | 0.3209 | 8.63 ms |

The password result contained `hide_input=True` despite scoring only 0.4160. A cutoff of 0.50 would have discarded that evidence. The next run used **0.35** as an experimental cutoff.

| Threshold check | Top score | Returned | Elapsed |
|---|---:|---:|---:|
| Backpropagation | 0.3209 | 0 | 62.32 ms |
| Hidden password input | 0.4160 | 5 | 12.28 ms |
| Progress bars | 0.6008 | 5 | 12.11 ms |
| Capital of France | 0.1983 | 0 | 9.83 ms |

This small check establishes example behavior only. The hybrid route also admits exact code identifiers below the cosine cutoff, so it needs a separate false-positive evaluation.

### Streaming and model availability

The first end-to-end progress-bar query retrieved five chunks in 90.20 ms. Gemini 3.8 Flash succeeded on the third attempt after two 503 responses. First text arrived 141.245 seconds after generation began. Total elapsed time was 143.54 seconds. The final request reported 1,433 input tokens, 406 output tokens, and 2,289 total tokens. Four citation IDs mapped to retrieved passages.

A later comparison reused the same evidence for both models. Query embedding took 60.618 ms and Qdrant retrieval took 8.571 ms. The times below exclude that shared retrieval step.

| Model | First text | Elapsed | Outcome |
|---|---:|---:|---|
| Gemini 2.5 Flash | 1.51 s | 2.26 s | Completed |
| Gemini 3.5 Flash | 10.73 s | 12.10 s | HTTP 504 after the stream began |

The assistant now allows one attempt per configured model with a default 12,000 ms HTTP timeout. It switches models only before output appears and marks interrupted text incomplete. These individual runs have different retry conditions. They do not establish a general speedup or prove that live failover succeeds.

### Why definition lookup became a separate route

For **“Where is the parse_args function defined?”**, BM25 took 0.845 ms. The three rankings disagreed about which passage deserved first place.

| Method | First result | Rank of `src/click/core.py:79` |
|---|---|---:|
| BM25 | `src/click/core.py:79` | 1 |
| Qdrant | `docs/upgrade-guides.md:5` | Outside the top five |
| Hybrid RRF | `docs/upgrade-guides.md:5` | 2 |

The suffix after the colon is a chunk index. The first BM25 excerpt alone did not confirm a declaration. The AST route checks actual Python definitions and returns their enclosing names and source lines. Use `/def Command.parse_args` to disambiguate a method.

For explanatory queries, the hybrid assistant combines up to 20 candidates per retriever using RRF with a rank constant of 60. It applies the evidence filter and selects up to five passages with an MMR relevance weight of 0.8. Cosine, BM25, and fusion scores use different scales.

## Tests

| Check | Recorded result |
|---|---|
| Chunking and retrieval on Windows | 18 passed in 12.38 s |
| Windows suite after streaming tests were added | 28 passed in 12.65 s |
| Isolated streaming, BM25, AST, and hybrid tests | 39 passed, including 11 hybrid tests |
| Combined suite after the hybrid integration | 57 tests expected across six modules. Full Windows result pending documentation. |

The runs overlap. The isolated run includes the same ten streaming tests as the 28-test Windows run.

Run from the project root with the virtual environment active. Close interactive sessions with `exit` before opening the same local Qdrant folder from another process.

```powershell
python -m pytest -q
python -m backend.definitions --compare
python -m backend.bm25 --compare
python -m backend.hybrid --local
```

## Issue history

| ID | Issue | Latest evidence |
|---|---|---|
| BUG-001 | Missing test fixture helper | Restored `create_document`. The chunking suite passed. |
| BUG-002 | Pytest collected Click's own tests | Scoped discovery to `tests/` in `pytest.ini`. |
| BUG-003 | Deprecated embedding dimension accessor | Updated guidance to use `get_embedding_dimension()`. The warning was absent in later runs. |
| BUG-004 / 005 / 007 | PyTorch DLL initialization, OpenBLAS allocation failure, and Windows error 1455 | Subsequent runs loaded MiniLM. Monitor Windows committed memory if the problem returns. |
| BUG-006 | Gemini 503 and 504 responses | Simulated fallback and partial-stream handling passed. Live provider availability remains variable. |
| BUG-008 | Concurrent local Qdrant access | A subsequent session opened successfully. Use one local client process at a time. |
## Step 20 — Hybrid assistant

Copy backend/hybrid.py and tests/test_hybrid.py into the matching folders in RepoMind. Requires the earlier BM25, definitions, latency update, Click checkout, chunks, vectors and Qdrant collection. No new dependencies.

Run from the RepoMind root. Exit any other local Qdrant session first.

    python -m pytest -q
    python -m backend.hybrid --local

Try these in the same terminal.

    Where is the parse_args function defined?
    /def Command.parse_args
    How does Click hide password input?
    How does hide_input work?
    What is the capital of France?
    exit

Run python -m backend.hybrid to enable streaming with your existing .env. This sends the question and selected snippets to Gemini when evidence qualifies. Each request can consume API quota. Local mode uses no Gemini API. Loading MiniLM can still check the Hugging Face cache online.

### Reading the results

The AST path checks current Python source for declarations, returns qualified names and lines and needs no model. It is limited to Python functions and methods in indexed files. Use /def for ambiguous wording. Conceptual questions use up to 20 results from each retriever. RRF combines ranks. Keep hits above the cosine cutoff or containing explicit code identifiers. MMR chooses up to five chunks, rewarding rank and penalizing overlap. The 0.8 relevance weight and 0.35 cosine cutoff are experimental. An exact identifier can still match an irrelevant chunk. Citation IDs are checked, but factual support needs review.

### Progress log for PROGRESS.md

- 041–044. BM25, RRF and definition lookup confirmed by developer. Example run indexed 2,539 chunks and 8,158 terms.
- 045. Added local definition routing and hybrid retrieval with identifier matching.
- 046. Added MMR diversity selection and separate cosine and RRF scores.
- 047. Connected selected evidence to existing streaming generator and citation display.
- 048. Eleven new tests passed in isolation. Live Click ranking, latency and Gemini outputs pending local verification.

Keep the previous python -m backend.generator command as the dense-only baseline. Compare both commands on the same questions. Record the first useful source rank, repeated passages, irrelevant answers and elapsed time. Only commit the new module, test and progress notes.
# Step 23 — RepoMind React workspace

Merge these files into your Step 22 project. Keep the Python backend and data/multi folder. If you already have work in frontend, compare files before merging. The new entry point backend.studio imports the existing API and adds routes for indexed files and the favicon. The old terminal and console remain available.

## Windows startup

Close the previous Uvicorn session on port 8001 with Ctrl+C. Use one backend worker and keep both servers on loopback. This local tool has no login. Run the following in the project root with your Python environment active.

```powershell
python -m pytest -q
python -m uvicorn backend.studio:app --host 127.0.0.1 --port 8001 --workers 1
```

In a second PowerShell terminal at the project root, use Node 22.12+ (22.18 and 22.21 are suitable).

```powershell
cd frontend
npm ci
npm test
npm run dev
```

Open http://127.0.0.1:5174/ for React. The older console is at http://127.0.0.1:8001/ and API documentation is at http://127.0.0.1:8001/docs. Vite forwards /api to port 8001. If you change that port, update frontend/vite.config.js and restart Vite. No CORS changes are needed. npm run build creates a production bundle. The included local preview command uses the same API proxy.

## Check the integration

1. Choose pallets/click. If the list is empty, use Index or refresh with a small public repository. Watch job stages. Existing Step 21 data is reused.
2. Ask /def Command.parse_args and check the revision-specific GitHub link. In Source explorer filter by core.py and open the file. The preview shows up to 40,000 characters. Filter if more than 300 paths match.
3. Ask about password input in Local search mode. Open History, reload and confirm the entry remains. Switch repositories to check isolation.
4. Optional: click Local search to enable Gemini. Only use public content you can share. Gemini receives your question and snippets and may charge for requests. Keep API keys in the root .env only. Never expose them through VITE_ variables. Stopping a stream closes the browser request but may not cancel work already started by the provider.
5. First text and total times are measured by the browser. A completed HTTP request alone does not prove the answer is valid. Inspect the final status, retrieved passages and citation IDs.

History shows the last 20 independent turns per repository. It does not add prior turns to prompts. Answers are rendered as Markdown. Local excerpts remain plain text. Indexing checks job status about once a second and stops on success or failure. The app does not periodically reload the page.

## PROGRESS.md update

- 054–058. Windows baseline passed 82 tests in 15.73 seconds. API served on 8001 after port 8000 was occupied.
- 059–062. Added React/Vite workspace, responsive navigation, themes, repository management, stream reader, status and timings, file previews, copy controls, source links and history.
- Validation: five new backend tests and two browser-stream parser tests. Local integration with real Click data and Gemini still needs confirmation.

## Step 24 | 26 December 2026

- 063. Inspected base e259ebe with uncommitted API, multi-repository and frontend files. Preserved that working tree. Baseline 87 tests passed in 11.37 s. SQLite confirmed no_results on varun20102005/portfolio.html at the architecture prompt. Earlier browser total 78.39 s, first text 77.75 s. No original stage timings exist. Empty retrieval skips Gemini.
- 064. Reimplemented the documented Step 24 behavior because the original Speed archive could not be transferred. Added backend/fast_retrieval.py and integrated it with backend/api.py. AST retains priority. Local overview reads indexed files, reports references and bypasses embedding and generation. It makes no runtime claims.
- 065. Added exact search through 512 chunks and retained Qdrant above that limit. Cached 32 retrieval results by repo, snapshot path and question. Added server stage timings and retrieval_ms on the sources event. React displays retrieval time and suggests /overview. Vite now defaults to 5174.
- 066. Added 12 tests in tests/test_fast_retrieval.py. Windows Python 3.11.9, cached MiniLM with HF_HUB_OFFLINE=1. All 99 backend tests passed in 14.80 s. Two frontend tests passed and Vite built successfully.
- 067. Replayed real snapshots through FastAPI TestClient using a temporary registry and SQLite history, local mode, without changing user history or rebuilding indexes. Timings include full response processing in the test client, excluding server startup, network and browser rendering.

| Query | Evidence | First total | Repeated total |
|---|---|---:|---:|
| Explain the complete architecture of this repository. | Portfolio 5fdd77e659, overview, 8 files | 38.71 ms | 15.11 ms median of 10 |
| movie ranking birthday invitation | Portfolio, NumPy, 4 passages | 7984.84 ms | 13.46 ms |
| How can I hide a password while a user types it? | Click fb0a8e1a62, Qdrant, 5 passages, model already loaded | 1167.24 ms | 7.73 ms |
| /def Command.parse_args | Click, AST, one definition | 252.33 ms | Not repeated |

First overview retrieval took 6.48 ms and did not import backend.embeddings. The second portfolio wording also routed locally. The portfolio references public/ paths absent from the index. An unrelated movie query against itsdangerous returned no hits. These observations do not establish a browser speedup. The cloud-enabled overview was covered with a mock. No live Gemini calls were made.

**Remaining check.** Both ports rejected new listeners during verification. Restart the existing services using README.md. In the browser select the portfolio, run the exact prompt twice and record route, sources, first text and total. Then repeat a focused query and check the cache log. Next, build a labeled evaluation set before tuning thresholds.

## Step 24.1 | 26 December 2026

- 068. The suggested question “What does this project do?” missed the overview intent and the running server also treated /overview as hybrid. Extended intent recognition with negative tests for specific feature questions. Kept the semantic threshold unchanged.
- 069. Added README introductions or cautious HTML file summaries, cited file references and a collapsible map. Added an overview capability flag to health. Existing servers support a revision-pinned preview via /api/files without saving a turn.
- 070. React now remembers a valid selection, adapts quick actions to repository contents, shows timing and file counts, and offers recovery actions for empty results. Fixed stale file errors after a switch. Local shortcuts avoid paid generation.
- 071. Windows validation passed 108 Python tests, 5 frontend tests and a production build. Used temporary SQLite history with all three real snapshots to verify the updated API returns local overviews and isolated history. Browser checks on 5174 verified persistent selection and switching Click to portfolio to ItsDangerous and back. Portfolio preview showed seven HTML pages and eight file links in 0.07 s. Two failed local reproductions on the old API may remain in portfolio history. Restart the old FastAPI process to enable saved overviews. No live Gemini request or reindex was required.

## Step 24.2 | Direct file lookup

- 072. The portfolio query “what are the contents in solution.html” retrieved README.md. Added exact snapshot lookup before hybrid search, explicit /file paths and missing or ambiguous file responses. No Gemini call for file reads.
- 073. Added source display, copy control, path selection and revision-pinned local preview for earlier API processes. Existing failed queries can be retried from history.
- 074. Verified all 22 lines of solution.html in the browser using local preview (0.04 s). The updated FastAPI TestClient returned the complete indexed source and saved it unchanged in temporary SQLite history. Click correctly reported the file missing. Windows verification passed 114 backend tests, 6 frontend tests and the Vite production build. Restart the running API for saved file reads.

## Step 24.3 | 27 December 2026

- 075. Added the local stack route for language, framework, database, dependency, named technology and full-stack questions. Cached evidence by immutable snapshot. Kept AST and direct file routing ahead of stack analysis. Recognized technology questions skip embeddings and Gemini.
- 076. Added Python AST import checks, JS/TS import patterns, frontend markup checks and supported manifest parsers. Expanded ingestion to requirements.txt, pyproject.toml, Vue and Svelte files. A simulated incremental refresh with one new manifest and a normalized test vector reused 2,556 Click, 113 ItsDangerous and 16 portfolio chunks. No live indexes were rewritten.
- 077. Added the Technology stack button, structured answers, evidence links and an older-server preview. Browser replay of “what is the language used in building the frontend” returned HTML (7 files) with index.html in 0.03 seconds using the file-type preview. Restart the running API for import analysis and saved stack history.
- 078. All 134 backend and seven frontend tests passed. Vite built successfully. Fifteen requests through the updated FastAPI TestClient with three real snapshots and temporary SQLite history returned repository-specific citations. Portfolio frontend retrieval took 2.65 ms. Click and ItsDangerous showed Python. No Gemini requests or live GitHub refreshes were made. Stack detection is heuristic and cannot prove runtime behavior.

## Local release · 27 December 2026

- 079. Removed duplicate client answers. The backend routes stack questions by the requested category. The portfolio database question reports insufficient database evidence without attaching a language count as proof.
- 080. Added focused file retrieval, HTML structure and image extraction, and single-file follow-ups scoped to the repository, commit and previous history ID. A new question clears this context. Local commands remain available when Gemini is enabled.
- 081. Added an 18-question retrieval evaluation across three snapshots and a revision-aware dashboard. Correcting filename selection improved file recall@5 from 85.90% to 93.59%. Multi-query retrieval reached 96.15%. The optional cross-encoder returned 93.59%, so it stays off by default. These numbers describe file retrieval on development cases only.
- 082. Added Python declaration boundaries with overlapping fallback chunks. Existing snapshots are preserved until refresh. Compare chunk profiles on a fresh index before attributing any quality gain to chunking.
- 083. Added bounded local dependency and impact traversal, export for Neo4j and read-only guide and review workflows. Optional Neo4j writes were mocked. The local workflow ran without the optional LangGraph package.
- 084. Added optional account isolation, public branch selection, a PowerShell launcher, a combined UI and API, Docker Compose and a GitHub Actions workflow. Live branch indexing and external deployment remain unverified.
- 085. The running API reported routing version 2 without the evaluation endpoint. Added explicit feature flags, a restart warning and a regression test for that mixed-version state. Stop the previous API, run the launcher and reload the page.
- 086. Verification included 150 backend tests, six frontend tests, a production Vite build and 15 local HTTP chat requests against three real snapshots with temporary history. Six portfolio technology questions produced distinct answers. A follow-up on solution.html found movie-ranking.png and birthday-invite.png. Compose configuration validated. Docker Desktop denied engine access.

## Step 35 · AI guardrails

- 087. Added local checks for credential patterns, instruction overrides and hidden prompt requests before retrieval and history insertion. The web client labels rejected turns. The health endpoint advertises guardrails.
- 088. Added instruction checks before Gemini generation, redaction of copied passages and local chat responses, and line buffering for generated text in the API and CLI. The original files remain accessible in Source explorer. Rules can produce false positives and miss unrecognized or fragmented values. Visible text may arrive later.
- 089. Added 19 offline tests using synthetic data. Corrected a CLI test fixture that supplied an invalid usage counter. All 169 backend and six frontend tests passed. Vite built successfully. An isolated HTTP server rejected three unsafe requests and served 15 normal requests against three snapshots. No live Gemini call was made.

## Step 36 · Claim-level evidence checks

- 090. Added bounded lexical checks for generated answers in the API and CLI. Each statement is compared with its cited evidence. Missing and invalid citations, weak wording, different numbers, term order and possible negation conflicts prompt review. A match cannot guarantee factual correctness.
- 091. Added a collapsible React report and saved the report in a nullable SQLite column. Startup upgrades existing history in place. Older conversations remain readable without an assessment. The final stream event keeps generation status separate from grounding.
- 092. All 188 backend and seven frontend tests passed and Vite built. An isolated HTTP test used real portfolio evidence with simulated Gemini output. Portfolio matched and PostgreSQL was flagged against the same citation. The report persisted in temporary history. Fifteen local requests and three guardrail checks also passed. No live Gemini call was made.

## Step 37 · Semantic review, retrieval and release checks

- 093. Added offline NLI with explicit label validation, bounded inference, conservative conflict handling and fallback. All 24 initial grounding and NLI checks passed after correcting the tokenizer fixture. A tiny random-weight transformer tested the loader and CPU execution. No trained NLI weights were available for accuracy testing.
- 094. Integrated semantic verdicts into the CLI, React and saved reports. Eight frontend tests and the production build passed. Added ten evaluation cases. Fixed missed Python classes and missing class source in hybrid results. All 23 targeted retrieval tests passed.
- 095. Reran the ten cases on the original snapshots. File Recall@5 increased from 78.57% to 100% after the fixes. First architecture retrieval took 3.874 ms for the portfolio, 15.238 ms for Click and 1.950 ms for ItsDangerous. Median repeat times were 1.125, 11.585 and 1.203 ms respectively. Generation was excluded.
- 096. Enabled long Git paths. A local Git bundle test with MiniLM and Qdrant passed after shortening the Windows fixture path. It covered initial indexing, a branch switch, one reused and one newly embedded chunk, unchanged refresh and preservation after a missing branch.
- 097. Added optional account-level rate limits, revision-scoped review totals, architecture timings, Docker health checks and CI container smoke commands. All 38 focused backend checks passed. The final suite passed 197 backend and eight frontend tests. Vite and Compose configuration passed. The isolated HTTP server exercised three guardrail cases, one simulated Gemini answer with saved review, dashboard revision checks and 15 local chat requests.
- 098. Added the HTTPX SOCKS extra after a synthetic Gemini probe failed at proxy setup. This package environment could not supply socksio, LangGraph or Neo4j. Docker Desktop engine access was denied. No external deployment or push was performed.

## Release 38 - live dependency retrieval

- Added revision-scoped Neo4j reads, fallback indicators, a session password prompt and a disposable Bolt integration test for CI.
- The operator confirmed 166 Click files and 213 relationships in Desktop. Local verification passed 203 backend and eight frontend tests. The separate Bolt test requires a service. The production UI built and TestClient served Click dependency, impact, documentation and review requests.
- A trained local NLI model recognized one matching and one contradictory pair. LangGraph ran the documentation workflow. Live Gemini failed to connect. Local Docker engine access was denied.
- Added hosted authentication and a Render demo configuration. Deployment requires separate verification.

## Next milestones

- [ ] Evaluate trained NLI weights on unseen labeled claims, including paraphrases and conflicting sources.
- [ ] Verify live Gemini streaming, public GitHub branch fetch, optional LangGraph and Neo4j, Docker execution and hosted CI in a connected environment.
- [ ] Review identity, TLS, tenant secrets, retention and alerting before public hosting.

## Hosted verification

GitHub Actions executed 204 backend tests including the Bolt round trip. The initial Docker image built, but the first HTTP probe encountered a startup connection reset. The revised check polls readiness before validating the API and compiled UI. Render reported a live deployment for commit 4137b7f. Authenticated hosted indexing and live Gemini generation remain unverified.
