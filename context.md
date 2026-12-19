# AutoML AI — Project Context

> Living document: the single place to understand what is built, why, and what's next.
> Update it whenever a step or decision is finalized.
> Status tags: ✅ Finalized / built · 📝 Draft · ❓ Open question

---

## 1. Product overview ✅

An AI data-scientist app (UI reference: "Megagon" prototype at
`C:\Users\rishabh\Downloads\megagon-frontend-v9\megagon-frontend` — static, all ML simulated).

The user uploads a CSV → an AI agent profiles it, proposes cleaning, and answers chat requests.
Every step is **streamed live to the UI as "thinking / execution steps"** (like AI chat apps
showing their reasoning and tool calls in real time). Changes to the data always wait for the
user's approval.

## 2. Architecture & tech stack ✅

```
React UI  ⇄  Node.js gateway (users, auth, projects)  ⇄  Python AI backend (all AI work)
              REST + SSE proxy                            FastAPI, REST + SSE
```

| Service | Responsibility |
|---|---|
| **React frontend** | Megagon-style UI: renders the live step stream, chat, cards, tables, charts, approval panels |
| **Node.js gateway** | User-level concerns: auth, users, projects ↔ session ids, forwarding uploads/requests and proxying the SSE stream. The browser never calls the AI backend directly |
| **Python AI backend** (this repo) | Everything AI: LangGraph workflow, cleaning, NL→SQL, sandbox code, profiling, (later) training |

| Item | Choice |
|---|---|
| AI orchestration | LangChain + LangGraph (Python) ✅ |
| HTTP API | FastAPI ✅ (`app/api/`) |
| Node ⇄ Python | REST + SSE ✅; gateway authenticates itself with the `X-Internal-Token` header ✅ |
| Streaming to UI | SSE ✅ (FastAPI `format_sse_event`; the gateway proxies the stream) |
| LLM | OpenAI ✅ via LangChain `init_chat_model` (model from `AI_LLM_MODEL`, currently `gpt-4.1-mini`); switchable by config |
| Persistent DB | PostgreSQL ✅ on AWS RDS — LangGraph checkpointer (chat history, graph state, pending approvals) |
| Temp DB for SQL tier | DuckDB ✅ in memory, per request |
| Dataset versions | Parquet files ✅ `data/sessions/<session_id>/vN.parquet` (S3 later via `DatasetStore`) |
| Sandbox | InstaBox ✅ (instabox.sh cloud VM, free tier) behind the `SandboxBackend` adapter; local Docker possible later |
| Charts | Sandbox charts = PNG images (base64 in `chart` events); SQL answers = `table` events. Chart JSON for React (e.g. Recharts) not built yet |

## 3. How a request flows ✅

```
Upload:  POST /upload → ingest (save v1) → profile (profile card) → plan_cleaning
            → review ⏸ interrupt (cleaning plan: approve / reject / edit) → apply (save v2)
Chat:    POST /chat → respond: ExecutorChain (LLM router picks tier → tools → sql → sandbox)
            ├─ read-only answer / chart → reply at once
            └─ data change → review ⏸ (approve / reject / edit) → apply (new version)
Resume:  POST /approve {"action": ...} → the paused run continues from `review`
```

### 3-tier execution (Chain of Responsibility) ✅
1. **Tools** — deterministic registered tools (`drop_duplicates`, `fill_missing`). LLM picks tools + args (`bind_tools`).
2. **SQL** — LLM writes one DuckDB `SELECT` (validated by `SqlGuard`); `answer` → table, `transform` → new dataset.
3. **Sandbox** — LLM writes a Python script, run on InstaBox; `answer` (stdout), `chart` (PNG), `transform` (`result.csv`).

Routing (option C, 2026-12-18): an LLM `TierRouter` picks the STARTING tier (`RouteDecision{tier, reason}`);
if a tier raises `CannotHandleError` the chain falls **forward only** (tools → sql → sandbox).
SQL and sandbox each get **1 repair attempt** with the previous error fed back.

### Human-in-the-loop approval policy ✅ (2026-12-18)
| Request type | Approval? |
|---|---|
| Question / answer, plot / analysis (read-only) | No |
| Data change via tools or SQL | Yes — computed on a copy, saved as a *proposed* version, preview shown, approve to make it current |
| Data change via sandbox | Yes — the **code** is approved (or edited) BEFORE it runs |
| Initial cleaning plan after upload | Yes — steps can be unticked / their args edited |

Executors never mutate data; only the graph's `apply` node changes the current version.

## 4. Code structure (as built) ✅

Principles: OOP, SOLID, clean + commented code, easy to add/remove features; LangChain/LangGraph
wherever possible, outside SDKs only where they lack support (DuckDB, InstaBox, psycopg).

```
automl_ai/                      repo root = Python AI backend
├── app/
│   ├── core/                   config (Settings, AI_ env prefix), logger, exceptions (AppError tree)
│   ├── events/                 StepEvent model, sinks (List/Print), EventEmitter (step() context manager)
│   ├── tools/                  BaseDataTool, ToolResult, registry (@register_tool + discover()), is_date_like
│   │   └── cleaning/           drop_duplicates, fill_missing        (1 file = 1 tool)
│   ├── executors/              models (ExecutionRequest/Result), chain, tier_router, tool_planner,
│   │                           tool_executor, sql_guard/generator/executor, code_generator, sandbox_executor
│   ├── llm/                    factory (LLMFactory), prompts/ (routing, tool_planning, sql, sandbox)
│   ├── services/               profiling_service (DatasetProfile), cleaning_planner (RuleCleaningPlanner)
│   ├── infrastructure/         swappable adapters
│   │   ├── database/           duckdb_session, postgres (create_pool)
│   │   ├── checkpoint/         create_checkpointer (PostgresSaver / InMemorySaver)
│   │   ├── storage/            DatasetStore, LocalDatasetStore (Parquet versions)
│   │   └── sandbox/            SandboxBackend, InstaBoxBackend, factory
│   ├── graph/                  LangGraph: state, nodes, builder, deps (GraphDeps), streaming
│   │                           (StreamWriterSink), runner (SessionRunner: graph → event stream, no HTTP)
│   └── api/                    FastAPI: main (create_app, lifespan, error→HTTP), routes/ (health, sessions),
│                               sse, uploads, security (X-Internal-Token), schemas
├── streamlit_app.py            TEMPORARY test UI (gitignored, not part of the product)
├── context.md, README.md, pyproject.toml, requirements.txt (-e .), .env.example
└── data/                       runtime files (gitignored): sessions/, uploads/, demo outputs
```

| Need | Pattern |
|---|---|
| Add / remove tools | Registry + auto-discovery (`@register_tool`) — drop a file in `tools/<category>/` |
| Tools → SQL → Sandbox fallback | Chain of Responsibility (`ExecutorChain`) |
| Router / planner / SQL / code generation | Strategy (LLM version in production, keyword/fake versions for offline tests) |
| LLM, checkpointer, sandbox creation | Factory |
| Storage / DB / sandbox swap | Adapter + abstract base (Dependency Inversion) |
| Graph dependencies | `GraphDeps` dataclass injected into `SessionNodes` (tests swap fakes) |
| UI step stream | Event Emitter → sink; one schema `{type, step_id, parent_id, title, status, payload, timestamp}` |

## 5. API contract (for the Node gateway / React) ✅

All session routes need header `X-Internal-Token: <AI_API_TOKEN>` (check is off while `AI_API_TOKEN` is empty — dev only).
`session_id` is chosen by the gateway: `^[A-Za-z0-9_-]{1,64}$`.

| Method | Path | Body | Response |
|---|---|---|---|
| GET | `/health` | — | `{"status": "ok"}` (no token) |
| POST | `/sessions/{id}/upload` | multipart `file` (.csv, ≤ `AI_MAX_UPLOAD_MB`) | SSE |
| POST | `/sessions/{id}/chat` | `{"message": "..."}` | SSE |
| POST | `/sessions/{id}/approve` | `{"action": "approve"\|"reject"\|"edit", "steps"?, "code"?, "feedback"?}` | SSE |
| GET | `/sessions/{id}` | — | `{status, dataset_name, dataset, history, profile, pending, messages[]}` |
| GET | `/sessions/{id}/dataset?limit=50` | — | `{version, row_count, columns, rows}` |
| DELETE | `/sessions/{id}` | — | 204 |

**SSE stream:** each message is `event: <type>` + `data: <StepEvent JSON>`. Types:
`step_started`, `step_progress`, `step_completed` (payload has `duration_ms`), `step_failed`, `routing`,
`fallback`, `tool_call`, `sql_query`, `code_run`, `card` (kinds `profile`, `cleaning_plan`, `dataset_version`),
`table`, `chart`, `approval_required`, `error`. Every stream ends with
`event: done` → `{result: completed|failed, status: idle|waiting_approval, pending, dataset, message}`.

**Errors before streaming** (JSON `{code, message, details}`): 400 bad file, 401 bad token, 404 unknown session,
409 `approval_pending` / `no_dataset` / `nothing_to_approve`, 422 invalid body.

**Edit payloads:** cleaning plan → `"steps": [{"name": "drop_duplicates", "args": {}}, ...]`;
sandbox code → `"code": "<edited script>"`. Data changes from tools/SQL can only be approved or rejected.

**Pending `data_change` payload:** `{kind, query, summary, tier, version, before, after, preview, tool_details}`;
`tool_details` lists each tool's `{tool, summary, ...details}` (e.g. `fix_category_typos` → `columns.<col>.mapping`
`{variant: winner}`) so the UI can show every change before approval. Empty for SQL changes.

## 6. Key implementation rules ✅

- **Graph:** DataFrames never go into state (only `DatasetVersion` refs). `review` has no side effects before
  `interrupt()` (a paused node re-runs from its top on resume). Only approved versions enter `history`;
  approved data changes are labelled with their summary.
- **Storage split:** chat history + graph state + pending approvals → PostgreSQL; dataset versions → Parquet;
  per-request SQL → DuckDB in memory; uploaded CSVs → `data/uploads/<session_id>/`.
- **Tools:** the LLM only picks tool name + args (validated by the tool's Pydantic `args_schema`); tools run on
  a copy and return `ToolResult(summary, df | None, details)`. Tool limits must be written in the tool's
  `description` (the LLM reads it), e.g. fill_missing is whole-column, skips date columns unless named.
- **Cleaning plan:** `RuleCleaningPlanner` — drop duplicates; fill missing in normal columns; never auto-fills
  identifier / possible-leakage / high-missing / date columns (listed as notes instead).
- **SQL safety:** DuckDB with external access off + config locked; `SqlGuard` allows exactly one `SELECT`.
- **Sandbox data:** the dataset is always `$DATA_FILE` (= `$INPUT_DIR/data.csv`); code must not build the path
  from the dataset name. Outputs go to `$OUTPUT_DIR` (PNG charts, `result.csv` for transforms).
- **Sandbox packages:** base venv on the VM has pandas, numpy, matplotlib. Code may list extra `packages`, only
  from `AI_SANDBOX_ALLOWED_PACKAGES` (default seaborn, scipy, scikit-learn, statsmodels, wordcloud); others are
  rejected and the repair attempt is told why. Allowed ones are installed per run into `runs/<id>/libs`
  (pip dry-run → only missing pinned versions, `--no-deps`, `PYTHONPATH`), so the base venv never changes and
  the libs are deleted with the run folder (pip's download cache stays on the VM).
- **InstaBox:** free plan = 1 machine → `AI_SANDBOX_MACHINE_NAME` = the existing machine's name. `exec` accepts a
  name but the files API needs the machine ID, resolved once in `_ensure_ready()`.
- **Naming:** never name a module after a stdlib module or a package (`logging.py`, `types.py`, `instabox.py`,
  `streamlit.py`) — it shadows the real one.

## 7. Configuration (`.env`, never committed) ✅

| Variable | Purpose |
|---|---|
| `AI_APP_NAME`, `AI_ENVIRONMENT`, `AI_LOG_LEVEL`, `AI_DATA_DIR` | App basics; data folder (default `./data`) |
| `AI_LLM_PROVIDER`, `AI_LLM_MODEL`, `AI_LLM_TEMPERATURE`, `OPENAI_API_KEY` | LLM |
| `AI_CHECKPOINTER` (`postgres`\|`memory`), `DATABASE_URL` / `AI_DATABASE_URL` | Chat history / graph state |
| `AI_SANDBOX_BACKEND`, `AI_SANDBOX_MACHINE_NAME`, `AI_SANDBOX_TIMEOUT_SECONDS`, `AI_SANDBOX_ALLOWED_PACKAGES`, `INSTABOX_API_KEY` | Sandbox |
| `AI_API_HOST`, `AI_API_PORT`, `AI_API_TOKEN`, `AI_MAX_UPLOAD_MB` | HTTP API |

A blank value (`KEY=`) means "not set" (falls back to the default).

## 8. Working conventions ✅

- Repo: https://github.com/de5hpande/automl — `main` (stable), `dev` (active work).
- Build step by step; each module has a simple `if __name__ == "__main__":` check (no CLI args).
- Run from the repo root with the venv active: `python app/.../file.py`. Project is installed editable
  (`uv pip install -r requirements.txt` → `-e .`); dependencies live in `pyproject.toml`.
- Run the API: `python app/api/main.py` → http://127.0.0.1:8000/docs.
  Test UI: `python streamlit_app.py` (second terminal) → http://localhost:8501.

## 9. Build progress

| Step | What | Status |
|---|---|---|
| 1 | Skeleton + `core/` (config, logging, exceptions) | ✅ |
| 2 | `events/` (StepEvent types, sinks, EventEmitter with `step()` context manager) | ✅ |
| 3 | `tools/`: BaseDataTool, ToolResult, ToolRegistry (`@register_tool` + `discover()`), `drop_duplicates`, `fill_missing` | ✅ |
| 4 | `executors/`: BaseExecutor, ExecutorChain, TierRouter (Sequential / Keyword), KeywordToolPlanner, ToolExecutor; `routing` event | ✅ |
| 5a | `llm/`: LLMFactory (`init_chat_model`, OpenAI default); LLM settings | ✅ |
| 5b | SQL tier: DuckDBSession, SqlGuard, LLMSqlGenerator (`SqlDraft{can_answer, kind, sql, explanation}`), SqlExecutor (1 repair retry) | ✅ |
| 6 | LLMTierRouter + LLMToolPlanner (`bind_tools`); `data_summary()` (names/types/missing only, no values); DuckDB hints in SQL prompt | ✅ |
| 7 | Sandbox tier: `SandboxBackend`, `InstaBoxBackend` (one reused VM, per-run folders), `LLMCodeGenerator` (`CodeDraft`), `SandboxExecutor` (repair retry, PNG chart events, transforms wait for approval → `run_draft()`) | ✅ |
| 8a | PostgreSQL pool + `create_checkpointer()` (PostgresSaver), `DatasetStore`/`LocalDatasetStore` (Parquet versions), `ProfilingService` | ✅ |
| 8b | LangGraph session graph `app/graph/` (state, nodes, `review` interrupt, apply), `RuleCleaningPlanner`, `StaticToolPlanner`, `StreamWriterSink`, `GraphDeps` | ✅ |
| 8b+ | Fixes: `fill_missing` skips date columns unless named (refuses `auto` on a named date column); shared `is_date_like()`; approved versions labelled with their summary | ✅ |
| 8c | FastAPI SSE API (`app/api/`) + `SessionRunner` (state checks → 409/404/400 before streaming), `X-Internal-Token` | ✅ |
| 8d | Sandbox: `$DATA_FILE` (fixes LLM guessing the file name), per-run temporary packages from an allow-list | ✅ |
| — | `streamlit_app.py`: temporary test UI over HTTP + SSE (gitignored) | ✅ local only |
| 9a | Cleaning tools Batch 1: `standardize_missing`, `normalize_text`, `convert_types`, `drop_columns`, `rename_columns`; `text_mask()` helper (text tools touch only real strings); `convert_types` parses only well-formed numbers (bad grouping like `10,5` is reported, never guessed), `decimal_separator` `.`/`,`, optional k/m/b `scale_suffixes` | ✅ |
| 9b | Cleaning tools Batch 2: `fix_category_typos` (rapidfuzz OSA edit distance, edits allowed by word length, numbers must match, most frequent spelling wins, `keep_separate`), `map_values` (bool/number type tidy), `group_rare_categories`; helpers `text_key()`, `category_columns()`; data-change proposals carry `tool_details` | ✅ |
| 9c | Cleaning tools Batch 3: `parse_dates` (day/month order decided once per column; mixed orders refused), `to_boolean`, `drop_missing` (columns >50% / rows with any missing by default; warns above 30% rows lost), `filter_rows` (structured conditions only, never code; missing values never match a comparison), `add_missing_indicator`; shared `OnError`, `cell_key()`, `raise_conversion_error()` | ✅ |
| 9d | Batch 4: `ColumnHintDetector` (`app/services/column_hints.py`) dry-runs the real cleaning tools per column → `ColumnHints` (placeholders + examples, whitespace, typos, rare categories, conversion hint, problem); new profile flags + target balance / `imbalanced_target`; target guess prefers label/outcome/churn over price; `RuleCleaningPlanner` builds the full ordered plan (section 13) | ✅ |
| 9d+ | Fixes found by running plans end to end: `fill_missing` keeps whole-number columns valid (auto rounds a fractional median; explicit mean/median → decimals); upload reads only empty cells as missing (`keep_default_na=False`) so real values like ticker `NA` survive; rare placeholders in ID-like/free-text columns (e.g. ticker `NAN`) are kept and noted; free-text/ID-like columns are never filled | ✅ |
| next | Phase 2 start: preprocessing recipe (section 13, Layer 2) | ⏳ |

## 10. Known follow-ups / next ideas

- `DELETE /sessions/{id}` leaves the original upload in `data/uploads/<id>/` (one-line fix).
- Read-only answers reply with a short summary ("Query returned 3 row(s)"); add an LLM-written reply streamed
  with `message_delta`.
- Rejected tool/SQL proposals leave their Parquet file on disk (version numbers can skip); add cleanup.
- Sandbox prompt: the LLM sometimes copies the indented `DATA_FILE` line → `IndentationError` (fixed by the repair
  attempt); reformat that prompt line.
- More tools and the Phase 2 preprocessing recipe: planned in section 13. Standard plots still to plan.
- Editable data-change proposals (e.g. untick a typo merge in the approval panel → re-run the tool with edited args).
- LLM synonym pass for categories (`NYC` ↔ `New York`): needs sending distinct category values to the LLM — decide on
  privacy / an opt-in setting first.
- Chart JSON for React instead of / besides PNG images.
- Security before deploying: rotate the RDS password, restrict the RDS security group, set `AI_API_TOKEN`,
  keep port 8000 on a private network.
- Node gateway contract doc (auth, session ids, SSE proxying).
- Phase 2: target selection, model training & comparison. Phase 3: evaluation, predictions, explanations.

## 11. Open questions ❓

1. Where uploaded CSVs live long-term — shared storage (local disk / S3 / MinIO) for gateway + AI backend?
2. Long jobs (training in Phase 2) — keep SSE requests open, or add a job queue (e.g. Redis) + status polling?
3. Chart format for React — keep PNG images, or add chart JSON (e.g. Recharts / Vega-Lite specs)?

## 12. Decision log

| Date | Decision |
|---|---|
| 2026-12-18 | Phase 1 = three-tier execution (tools → NL→SQL → sandbox) with live step streaming |
| 2026-12-18 | AI backend is a separate Python service (LangChain/LangGraph); Node.js is the gateway |
| 2026-12-18 | LLM provider: OpenAI by default via `init_chat_model` |
| 2026-12-18 | PostgreSQL for persistence; DuckDB in memory for the SQL tier |
| 2026-12-18 | Tier routing option C: LLM picks the starting tier, fall forward only |
| 2026-12-18 | Approval policy (section 3) using LangGraph `interrupt()` + `Command(resume)` + checkpointer |
| 2026-12-18 | Sandbox: InstaBox behind the `SandboxBackend` adapter (Docker not installed locally) |
| 2026-12-18 | PostgreSQL hosted on AWS RDS; LangGraph `PostgresSaver` stores chat history + graph state |
| 2026-12-18 | Dataset versions as Parquet files; only version refs in graph state |
| 2026-12-18 | HTTP API = FastAPI + SSE; gateway authenticates with `X-Internal-Token` |
| 2026-12-19 | Sandbox loads data only via `$DATA_FILE`; extra libraries allowed only from an allow-list, installed per run and removed after |
| 2026-12-19 | Temporary Streamlit test UI, kept out of git |
| 2026-12-19 | Two-layer data preparation: cleaning tools change the dataset (Phase 1); encoding/scaling/outlier caps/resampling are a preprocessing recipe fitted on the training split only (Phase 2) |
| 2026-12-19 | Category typos: normalize → `rapidfuzz` grouping → optional LLM for synonyms → user approves the mapping |

## 13. Data preparation plan (decided 2026-12-19)

Two layers, so no information from the test data leaks into training:

| | Layer 1: cleaning tools (Phase 1) | Layer 2: preprocessing recipe (Phase 2) |
|---|---|---|
| Purpose | Fix errors in the data | Prepare data for a specific model |
| Applied to | Whole dataset → new Parquet version | Fitted on the **training split only**, reused on test + predictions |
| Lives in | `app/tools/` (registry, approval as today) | `app/preprocessing/` (one class per step, registry) |
| Saved as | Dataset version | Part of the model file (sklearn / imblearn `Pipeline`) |

### Layer 1 — cleaning tools (build order)

| Batch | Tools |
|---|---|
| ✅ done | `drop_duplicates`, `fill_missing` (Step 3) |
| 1 ✅ | `standardize_missing` (`" "`, `N/A`, `null`, `-`, `?` → missing), `normalize_text` (trim, collapse spaces, case), `convert_types` (`"1,234"`, `"$50"`, `"45%"` → numbers; report failures), `drop_columns`, `rename_columns` (snake_case) |
| 2 ✅ | `fix_category_typos` (normalize → `rapidfuzz` grouping, most frequent value wins → optional LLM for synonyms like `NYC`/`New York` → editable mapping approved by the user), `map_values`, `group_rare_categories` |
| 3 ✅ | `parse_dates`, `to_boolean`, `drop_missing` (threshold), `filter_rows` (impossible values), `add_missing_indicator` |
| 4 ✅ | Profiling flags: `missing_tokens`, `whitespace_issues`, `category_variants`, `numeric_as_text`, `date_as_text`, `rare_categories`, `skewed`, `imbalanced_target`; `RuleCleaningPlanner` builds the plan from them (standardize missing → normalize text → fix typos → convert types → fill missing → drop duplicates) |

### Cleaning plan rules (as built, `RuleCleaningPlanner`)

- Order: standardize_missing → normalize_text → fix_category_typos → to_boolean / convert_types / parse_dates →
  drop_columns (≥90% missing) → add_missing_indicator (20–50% missing) → fill_missing (auto; `mode` for true/false) →
  drop_duplicates (last).
- Never changed automatically (notes instead): IDs, possible leakage, the target (never filled), constant columns,
  50%+ missing, missing dates, free-text / ID-like columns, rare categories, skew, imbalanced target.
- Conversions run with `on_error="set_missing"`; the reason shows the expected loss and examples.
- Placeholders count as missing only where they will really be replaced; in ID-like / free-text columns a placeholder
  under 1% of rows is treated as a real value (ticker `NAN`).
- Upload: only empty cells are missing at load time; all placeholder text goes through `standardize_missing` with approval.

### Layer 2 — preprocessing recipe steps (Phase 2)

- **Encoding:** `one_hot` (low cardinality, `handle_unknown="ignore"`), `ordinal` (user confirms order),
  `target_encode` (sklearn `TargetEncoder`, cross-fitted), `frequency_encode`, `rare_grouping`.
- **Scaling:** `standard_scaler`, `minmax_scaler`, `robust_scaler`; skipped automatically for tree models.
- **Distribution:** `power_transform` (Yeo-Johnson) / `log_transform`, `log_target` (regression, inverted on
  predict), `binning`.
- **Outliers:** impossible values → Layer 1 `filter_rows`; extreme but real → `cap_outliers` (IQR/percentile bounds
  from train); optional `outlier_flag` (IsolationForest).
- **Imbalance:** detect class ratio (flag worse than 80/20); stratified split; `class_weight="balanced"` by default;
  SMOTE / random over / under-sampling (`imbalanced-learn`) on training folds only; threshold tuning; metrics F1,
  PR-AUC, balanced accuracy.
- **Feature engineering:** `date_parts`, `text_features` (length, word count, TF-IDF), LLM-suggested ratio /
  interaction features (user approves).
- **Feature selection & leakage:** `drop_high_correlation` (>0.95), `variance_threshold`, `mutual_info_select`,
  single-feature leakage check (builds on `possible_leakage`).
- **Splitting:** stratified random, time-based (dates), group split (same customer/ID on one side).
- **Imputation at train time:** `simple_imputer`, `knn_imputer`.

Components: `RecipePlanner` (rules first, LLM later; reads profile + model type) proposes a recipe → user approves
or edits (same `review` interrupt) → `RecipeBuilder` turns it into a `ColumnTransformer` + `Pipeline`.
New libraries: `scikit-learn`, `imbalanced-learn`, `rapidfuzz` (no `category_encoders`).
In Phase 1, asking for e.g. "one-hot of city" only shows a sandbox preview, never a saved version.
