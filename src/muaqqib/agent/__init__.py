"""The agent: a LangGraph state machine over explicit decision rules (README section 3).

Entry points live in :mod:`muaqqib.agent.graph` (``run_agent``, ``process_file``,
``process_text``, ``make_deps``). This package imports nothing eagerly, because the
extraction layer loads its prompts from :mod:`muaqqib.agent.prompts`.
"""
