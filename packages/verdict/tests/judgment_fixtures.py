"""Synthetic current-result fixtures with explicit evidence provenance."""

from verdict.trace_facts import trace_evaluation_fingerprint


def insert_current_judgment(storage, judgment):
    """Assign a synthetic result to the explicitly selected stored evidence."""
    trace = storage.get_trace(judgment.trace_id)
    assert trace is not None, "a current-result fixture requires its source trace"
    judgment.evaluated_trace_fingerprint = trace_evaluation_fingerprint(trace)
    storage.insert_judgment(judgment)
