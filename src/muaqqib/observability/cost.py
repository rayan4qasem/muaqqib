"""Token accounting in US dollars (README sections 7.2 and 13).

Prices are Anthropic first-party list prices per million tokens, as published on
2026-11-03. Update :data:`PRICES` when they change; eval runs record the cost they
computed, so old results keep the prices they were measured at.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from muaqqib.llm import Usage

PRICES_AS_OF: Final = "2026-11-03"
CACHE_READ_FACTOR: Final = 0.1
CACHE_WRITE_FACTOR: Final = 1.25


@dataclass(frozen=True, slots=True)
class Price:
    """US dollars per million input and output tokens."""

    input_per_mtok: float
    output_per_mtok: float


PRICES: Final[dict[str, Price]] = {
    "claude-fable-5-2": Price(8.00, 40.00),
    "claude-opus-5-5": Price(4.00, 20.00),
    "claude-opus-5": Price(5.00, 25.00),
    "claude-sonnet-5-5": Price(2.00, 10.00),
    "claude-sonnet-5": Price(2.00, 10.00),
    "claude-haiku-5-5": Price(0.10, 0.50),
}


def cost_usd(model: str | None, usage: Usage) -> float | None:
    """Return the cost of ``usage`` on ``model``, or None for an unknown model.

    Example:
        >>> cost_usd("claude-sonnet-5-5", Usage(input_tokens=2_000, output_tokens=500))
        0.009
        >>> cost_usd("unknown-model", Usage(input_tokens=1)) is None
        True
    """
    if model is None:
        return 0.0 if usage.total_tokens == 0 else None
    price = PRICES.get(model)
    if price is None:
        return None
    per_token_in = price.input_per_mtok / 1_000_000
    per_token_out = price.output_per_mtok / 1_000_000
    total = (
        usage.input_tokens * per_token_in
        + usage.cache_read_input_tokens * per_token_in * CACHE_READ_FACTOR
        + usage.cache_creation_input_tokens * per_token_in * CACHE_WRITE_FACTOR
        + usage.output_tokens * per_token_out
    )
    return round(total, 6)
