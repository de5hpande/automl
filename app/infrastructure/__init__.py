"""Infrastructure: adapters to outside systems (databases, storage, sandbox).

Business code depends on these small classes, never on the raw SDKs,
so a backend can be swapped by changing one adapter.
"""
