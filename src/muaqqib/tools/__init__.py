"""The five tools of the act step (README section 3).

Each tool is a plain, typed function from a Pydantic arguments model to a Pydantic
result model. None of them calls a model, touches the network or keeps state; the
registry in :mod:`muaqqib.tools.registry` validates arguments, runs them, and hands
results to storage. All of them read or draft: nothing is sent or submitted.
"""


class ToolError(RuntimeError):
    """A tool could not produce a result from the arguments it was given."""
