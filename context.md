# AutoML AI — Project Context

> Living document. Each step/decision is added here once finalized.
> Status tags: ✅ Finalized · 📝 Draft (understood, awaiting confirmation) · ❓ Open question

---

## 1. Product overview 📝

An AI data-scientist app (UI reference: "Megagon" prototype at
`C:\Users\rishabh\Downloads\megagon-frontend-v9\megagon-frontend` — static, all ML simulated).

User uploads a CSV → an AI agent processes it step by step → each step's progress is
**streamed live to the UI as "thinking/execution steps"** (like modern AI chat UIs showing
reasoning and tool calls in real time).

## 2. Tech stack 📝

### Architecture — 3 separate services ✅

```
React UI  ⇄  Node.js backend (gateway / user-level)  ⇄  Python AI backend (all AI work)
```

| Service | Responsibility |
|---|---|
| **React frontend** | UI modeled on the Megagon prototype; renders live step stream, chat, plots |
| **Node.js backend** | User-level concerns + gateway: auth, users, projects/sessions, file upload handling, forwarding requests and streams to/from the AI backend. (Exact scope to be discussed later.) |
| **Python AI backend** | Everything AI: LangChain + LangGraph agent, data cleaning, feature engineering, NL→SQL, sandbox execution, plots, (later) training/evaluation |

| Item | Choice |
|---|---|
| AI orchestration | LangChain + LangGraph (**Python**) ✅ |
| Node ⇄ Python communication | ❓ REST + SSE proxy / gRPC / message queue |
| Streaming to UI | ❓ SSE vs WebSocket |
| Database (persistent) | **PostgreSQL** ✅ (sessions, metadata, history — later) |
| Temp DB for SQL tier | **DuckDB** ✅ in-memory, per request (NL→SQL on the current DataFrame) |
| Sandbox | **InstaBox** ✅ (instabox.sh cloud VM, free tier) behind `SandboxBackend` adapter; local Docker (`llm-sandbox`) possible later |
| LLM provider | **OpenAI** ✅ default, via LangChain `init_chat_model` (switchable by config) |

## 3. Phase 1 — Data cleaning, feature engineering & analysis 📝

Triggered when a CSV is uploaded. The user can also chat freely in this phase:
ask questions about the data, request plots/diagrams for analysis, request cleaning or
feature-engineering changes.

### 3-tier execution with fallback

Every request (automatic or user-asked) is routed through these tiers in order:

1. **Tool execution (first choice)**
   Predefined deterministic tools: e.g. drop duplicates, fill missing values, fix dtypes,
   encode categoricals, create derived features, standard plots.
   Fast, safe, predictable.
2. **Database via NL → SQL (fallback 1)**
   If no tool can handle it: the CSV is loaded into a DB table, the LLM converts the
   natural-language request into SQL and executes it.
3. **Sandbox (fallback 2 — open-ended)**
   If neither tools nor SQL can do it: the LLM writes code and executes it in an isolated
   sandbox (custom transforms, complex analysis/plots).

### Live step streaming
Every node/tool/tier transition emits an event to the UI
(e.g. "Reading file → Profiling columns → Running tool: fill_missing → Falling back to SQL → Done").

## 3a. Python AI backend — structure & patterns 📝

Principles: OOP, SOLID, clean + commented + readable code, easy to add/remove features.
Use LangChain/LangGraph wherever possible; outside SDKs only where they lack support.

```
automl_ai/            (repo root = Python AI backend root)
app/
  main.py            FastAPI app factory
  core/              config, DI container, logging, exceptions
  api/               routes (datasets, chat, approvals, health), schemas, SSE
  events/            UI step-event types + EventEmitter (single event contract)
  llm/               LLMFactory (init_chat_model), prompts
  graphs/            BaseGraph, GraphRegistry, data_prep/ (state, graph, routing, nodes/)
  executors/         BaseExecutor, ExecutorChain, tool / sql / sandbox executors
  tools/             BaseDataTool (LangChain BaseTool), @register_tool registry,
                     cleaning/, features/, analysis/  (1 file = 1 tool)
  services/          dataset, profiling, chart services (no LangGraph inside)
  infrastructure/    storage/, database/, sandbox/, checkpoint/  (swappable adapters)
tests/               mirrors app/
```

| Need | Pattern |
|---|---|
| Add/remove tools | Registry + auto-discovery (`@register_tool`) |
| Tools → SQL → Sandbox fallback | Chain of Responsibility (`ExecutorChain`) |
| LLM provider swap | Factory |
| Storage / DB / sandbox swap | Adapter + abstract base (DIP) |
| New phases | Template Method (`BaseGraph`) + GraphRegistry |
| UI step stream | Event Emitter, single schema `{type, step_id, title, status, payload, timestamp}` |
| Wiring | DI container |

LangGraph features: StateGraph, `interrupt()` + `Command(resume)` for approval gates,
checkpointer for session persistence, `get_stream_writer()` + stream modes
`custom/messages/updates` for live steps.

Phase 1 graph:
- Upload path: ingest → profile → plan_cleaning → await_approval (interrupt) → apply_plan → respond
- Chat path: classify_intent → execute_request (ExecutorChain) → respond

Event types (draft): step_started, step_completed, tool_call, fallback, sql_query,
code_run, card (profile / cleaning_plan), approval_required, chart, table,
message_delta, error, done.

Proposed defaults (pending confirmation): FastAPI, REST + SSE (Node proxies stream),
DuckDB for NL→SQL, chart JSON rendered in React, Pydantic models everywhere.

## 3b. Build progress (step by step)

Repo: https://github.com/de5hpande/automl — `main` (stable), `dev` (active work; commit here).

Conventions: each module has a simple `if __name__ == "__main__":` check (no CLI args);
activate the venv and run from repo root `automl_ai/` with `python app/.../file.py`.
Project is installed in editable mode (`uv pip install -r requirements.txt` → `-e .`), deps live in `pyproject.toml`.
Never name a module after a stdlib module (e.g. logging.py, types.py) — it breaks direct runs.

| Step | What | Status |
|---|---|---|
| 1 | Skeleton + `core/` (config, logging, exceptions) | ✅ Done |
| 2 | `events/` (StepEvent types, sinks, EventEmitter with `step()` context manager) | ✅ Done |
| 3 | `tools/`: BaseDataTool, ToolResult, ToolRegistry (`@register_tool` + `discover()`), cleaning tools `drop_duplicates`, `fill_missing` | ✅ Done |
| 4 | `executors/`: BaseExecutor, ExecutorChain, TierRouter (Sequential / Keyword), ToolPlanner (Keyword), ToolExecutor; `routing` event | ✅ Done |
| 5a | `llm/`: LLMFactory (LangChain `init_chat_model`, OpenAI default); LLM settings in config (`AI_LLM_MODEL`, `OPENAI_API_KEY`) | ✅ Done |
| 5b | SQL tier: DuckDBSession (in-memory, external access off + config locked), SqlGuard (single SELECT via DuckDB parser), LLMSqlGenerator (prompt + structured output `SqlDraft{can_answer, kind, sql, explanation}`), SqlExecutor (1 repair retry; `answer` → table preview, `transform` → new dataset version) | ✅ Done |

Human-in-the-loop approval policy (✅ finalized 2026-12-18) — implemented in the LangGraph layer
with `interrupt()` + `Command(resume=...)` + checkpointer:

| Request type | Approval? |
|---|---|
| Question / answer (read-only) | No |
| Plot / analysis (read-only) | No |
| Data change via tools or SQL | Yes — compute on a copy, show before/after preview, approve before saving |
| Data change via sandbox (LLM-written code) | Yes — approve plan + code BEFORE running |
| Initial cleaning plan after upload | Yes |

Users can approve, reject, or EDIT (e.g. change tool args) — the graph resumes with the edits.
Executors never mutate data: they return a proposed new version in `ExecutionResult.df`;
only the graph saves it after approval.

| 6 | LLMTierRouter (structured output) + LLMToolPlanner (`bind_tools`, fills args); `ExecutionRequest.data_summary()` (column names/types/missing only, no values) passed to router/planner; DuckDB hints in SQL prompt; "Fixing SQL" step shows previous error | ✅ Done |

| 7 | Sandbox tier: `SandboxBackend` + `InstaBoxBackend` (reuses ONE VM, venv with pandas/numpy/matplotlib under /data/home/automl, per-run folder input/ → output/), `create_sandbox_backend()` factory, `LLMCodeGenerator` (`CodeDraft{can_answer, kind: answer/chart/transform, code}`), `SandboxExecutor` (1 repair retry; charts → PNG chart events; transform → `needs_approval=True`, run later via `run_draft()`) | ✅ Done |
| 8a | Persistence + profiling: PostgreSQL pool (`create_pool`), `create_checkpointer()` (LangGraph `PostgresSaver` = chat history + graph state per `thread_id`; `memory` for tests), `DatasetStore` + `LocalDatasetStore` (versioned Parquet `data/sessions/<id>/vN.parquet`, only the `DatasetVersion` ref goes in graph state), `ProfilingService` (`DatasetProfile` card: kinds, missing, stats, flags identifier/possible_leakage/constant/high_missing, target guess) | ✅ Done |
| 8b | Phase 1 LangGraph graph `app/graph/`: `SessionState` (messages + dataset ref + history + profile + pending), nodes ingest → profile → plan_cleaning / respond → `review` (`interrupt()`; resume with `{"action": approve/reject/edit}`) → apply; `RuleCleaningPlanner` (profile → tool steps + notes), `StaticToolPlanner` (runs approved steps exactly), `StreamWriterSink` (events → `stream_mode="custom"`), `GraphDeps` + `create_default_deps()` | ✅ Done |
| 8c | FastAPI SSE API `app/api/`: `POST /sessions/{id}/upload` (multipart CSV), `/chat`, `/approve` (ReviewDecision) stream SSE (`event: <StepEvent type>` + final `event: done {result, status, pending, dataset, message}`); `GET /sessions/{id}`, `GET /sessions/{id}/dataset`, `DELETE /sessions/{id}`, `GET /health`. `SessionRunner` (`app/graph/runner.py`, no HTTP) runs the graph and checks state before streaming (409 approval_pending / no_dataset / nothing_to_approve, 404 not found, 400 bad file). Gateway auth: `X-Internal-Token` = `AI_API_TOKEN` (empty = off, dev only) | ✅ Done |

Run the API: `python app/api/main.py` → http://127.0.0.1:8000/docs. The browser never calls it directly; the Node gateway does.

Graph rules: DataFrames never go into state (only `DatasetVersion` refs); `review` has no side effects
before `interrupt()` (a paused node re-runs from its top on resume); tools/SQL data changes are saved
as a *proposed* version before review and promoted on approve; sandbox transforms run only after approval.

Storage split: chat history + graph state + pending approvals → **PostgreSQL** (AWS RDS, `DATABASE_URL`);
dataset versions → Parquet files (S3 later via `DatasetStore`); per-request SQL → DuckDB in memory.

InstaBox notes: free plan = 1 machine total → set `AI_SANDBOX_MACHINE_NAME` to the existing
machine's name. `machines.exec` accepts a name, but the files API needs the machine ID, so the
backend resolves name → ID once in `_ensure_ready()`.

Keyword router/planner remain as offline/testing stand-ins. Tool descriptions are what the
LLM reads to pick tools, so tool limits (e.g. fill_missing is whole-column, not per-group)
must be stated in the tool's `description`.

Tier routing (✅ finalized 2026-12-18 — option C): a TierRouter (LLM in production,
structured output `RouteDecision{tier, reason}`) picks the STARTING tier; if that tier raises
CannotHandleError the chain falls FORWARD only (tools → sql → sandbox), never back.
Keyword-based router/planner are temporary stand-ins until the LLM step.

Tool design notes: the LLM only picks tool name + args (validated by the tool's Pydantic
`args_schema`, exposed via `to_llm_schema()` for `bind_tools`); the executor passes the
DataFrame in. Tools run on a copy and return `ToolResult(summary, df | None, details)`.

## 4. Later phases (to be defined)
- Phase 2: Goal/target selection, model training & comparison
- Phase 3: Evaluation, predictions, explanations

## 5. Open questions ❓
1. Sandbox — E2B (hosted) or self-hosted Docker? (Python is now natural since the AI backend is Python.)
7. Node ⇄ Python communication — REST + SSE proxy, gRPC, or a queue (e.g. Redis) for long jobs?
8. Where uploaded CSVs live — shared storage (local disk / S3 / MinIO) both services can read?
2. Database — PostgreSQL or DuckDB?
3. LLM provider?
4. Streaming — SSE or WebSocket?
5. Human approval gates before applying cleaning changes (like the prototype)?
6. Plots — chart JSON rendered in React (e.g. Recharts) or images from the sandbox?

## 6. Decision log
| Date | Decision | Status |
|---|---|---|
| 2026-12-18 | Overall architecture + Phase 1 three-tier fallback (tools → NL2SQL → sandbox) captured | 📝 Draft |
| 2026-12-18 | AI backend is a separate **Python** service (LangChain/LangGraph Python); Node.js is a separate gateway/user-level backend | ✅ Finalized |
