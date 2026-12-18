"""LLM access: one factory that builds LangChain chat models from settings.

No other module creates an LLM client directly, so switching provider or
model is a config change only.
"""
