"""Events package: the live "thinking steps" contract with the UI.

Every visible step (reading a file, running a tool, falling back to SQL,
drawing a chart...) is sent to the UI as one `StepEvent`.

Modules:
    types.py   - EventType, StepStatus, StepEvent (the event shape)
    sinks.py   - where events go (ListSink, PrintSink, ...)
    emitter.py - EventEmitter, the one place that creates events

Import from the modules directly, e.g.:
    from app.events.emitter import EventEmitter
"""
