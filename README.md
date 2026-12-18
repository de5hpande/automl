# AutoML AI Backend

Python AI service for the AutoML app. Upload a CSV, and an AI agent (LangChain + LangGraph)
cleans it, engineers features and answers analysis questions. Every step streams live to the UI.

```
React UI  ⇄  Node.js gateway (users, projects, uploads)  ⇄  Python AI backend (this repo)
```

See [`context.md`](context.md) for architecture, decisions and build progress.

## Setup

```powershell
uv venv --python 3.12 .venv
uv pip install -r requirements.txt   # installs the project in editable mode
copy .env.example .env
```

## Run a module check

Each module has a small `if __name__ == "__main__":` check. Activate the venv, then from the repo root:

```powershell
.\.venv\Scripts\activate

python app/core/config.py
python app/core/logger.py
python app/core/exceptions.py

python app/events/models.py
python app/events/sinks.py
python app/events/emitter.py

python app/tools/base.py
python app/tools/cleaning/drop_duplicates.py
python app/tools/cleaning/fill_missing.py
python app/tools/registry.py

python app/executors/models.py
python app/executors/tier_router.py
python app/executors/chain.py
python app/executors/tool_planner.py
python app/executors/tool_executor.py

python app/llm/factory.py

python app/infrastructure/database/duckdb_session.py
python app/executors/sql_guard.py
python app/executors/sql_generator.py     # real LLM call
python app/executors/sql_executor.py      # part 2 = real LLM call

python app/infrastructure/sandbox/instabox_backend.py   # needs INSTABOX_API_KEY
python app/executors/code_generator.py                  # real LLM call
python app/executors/sandbox_executor.py                # part 2 = LLM + InstaBox

python app/infrastructure/database/postgres.py          # needs DATABASE_URL
python app/infrastructure/checkpoint/factory.py         # run twice: history grows
python app/infrastructure/storage/local_store.py
python app/services/profiling_service.py

python app/services/cleaning_planner.py
python app/graph/builder.py                             # part 2 = LLM + PostgreSQL

python app/api/routes/sessions.py                       # offline API check (test client)
python app/api/main.py                                  # real server -> http://127.0.0.1:8000/docs
```

Try the running server (second terminal):
```cmd
curl -N -X POST http://127.0.0.1:8000/sessions/s1/upload -F "file=@data/demo_customers.csv"
curl -N -X POST http://127.0.0.1:8000/sessions/s1/approve -H "Content-Type: application/json" -d "{\"action\": \"approve\"}"
curl -N -X POST http://127.0.0.1:8000/sessions/s1/chat -H "Content-Type: application/json" -d "{\"message\": \"average months per plan\"}"
```
