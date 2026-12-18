"""Executors: the 3-tier system that answers a data request.

    Tier 1  ToolExecutor     - registered deterministic tools (fast, safe)
    Tier 2  SqlExecutor      - natural language -> SQL         (later step)
    Tier 3  SandboxExecutor  - LLM-written code in a sandbox   (later step)

Flow (ExecutorChain):
    1. A TierRouter picks the STARTING tier (LLM in production).
    2. That tier runs. If it raises CannotHandleError, the chain moves
       FORWARD to the next tier (never back to a cheaper one).
"""
