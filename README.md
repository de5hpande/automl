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
```
