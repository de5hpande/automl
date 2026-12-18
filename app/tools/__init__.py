"""Tier-1 tools: fast, deterministic data operations.

Add a tool:    create a file in a category folder, subclass BaseDataTool,
               decorate it with @register_tool. Nothing else changes.
Remove a tool: delete its file.

Folders:
    cleaning/  - duplicates, missing values, types ...
    features/  - derived columns, encodings ... (later)
    analysis/  - stats, plots ... (later)
"""
