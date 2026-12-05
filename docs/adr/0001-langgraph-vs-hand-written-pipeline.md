# ADR 0001: LangGraph for the agent, not a hand-written pipeline

Status: accepted (first written December 2026, about a choice I made in the spring build)

## Context

The analysis has eight stages and two real decisions: stop early if nothing passes screening, and skip the explainer if the LLM or vector store isn't available. Before the agent existed, `scripts/run_full_pipeline.py` ran the same stages as a fixed list of function calls.

## Decision

I kept the stages as LangGraph nodes over one typed state (`agents/state.py`), with two conditional edges. The December upgrade added `agents/runtime.py`, which wraps every node with a trace entry, a time limit and one retry for transient errors. That only took a `wrap` hook in `build_pipeline_graph`, because every stage is already a separate node with a known name.

## What I didn't choose

A hand-written pipeline is shorter and has one dependency fewer. For a straight line of calls I'd pick it. Here the branches and the per-node instrumentation are the point, and in a hand-written version I'd be rebuilding a small graph runner myself. I also didn't use LangGraph's own checkpointer for the human approval step (see below).

## Consequences

- Each node shows up in the trace with its inputs, outputs, latency and LLM calls, and in tests as a named unit.
- Branching is in two small routing functions that are tested as plain functions.
- The approval gate lives in the API and the run repository, not in a LangGraph interrupt. An interrupt needs a durable checkpointer to survive a restart, and the free Space wipes local storage when it sleeps. Approval is a separate HTTP call that flips a stored draft to "recommended". It is simpler and survives restarts as long as the database does.
- A node that hits its time limit stops the run. Python can't kill the worker thread, so carrying on beside it could mean two threads writing to the same session.
