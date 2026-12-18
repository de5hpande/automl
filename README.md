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
uv pip install -r requirements.txt
copy .env.example .env
```

## Run a module check

Each module has a small `if __name__ == "__main__":` check. Run from the repo root:

```powershell
.\.venv\Scripts\python -m app.core.config
.\.venv\Scripts\python -m app.core.logging
.\.venv\Scripts\python -m app.core.exceptions

.\.venv\Scripts\python -m app.events.types
.\.venv\Scripts\python -m app.events.sinks
.\.venv\Scripts\python -m app.events.emitter
```
