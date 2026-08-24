"""Per-model token pricing. Values are USD per 1M tokens and are DATA, not logic —
update them without touching the accounting code.
"""
from __future__ import annotations

import dataclasses


@dataclasses.dataclass(frozen=True, slots=True)
class Price:
    input_per_mtok: float
    output_per_mtok: float

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens / 1_000_000 * self.input_per_mtok
                + output_tokens / 1_000_000 * self.output_per_mtok)


# Illustrative rates; a deployment supplies its own table.
PRICES: dict[str, Price] = {
    "small": Price(0.25, 1.25),
    "medium": Price(3.00, 15.00),
    "large": Price(15.00, 75.00),
}

DEFAULT = Price(0.0, 0.0)


def price_for(model: str) -> Price:
    return PRICES.get(model, DEFAULT)


def cost_of(model: str, input_tokens: int, output_tokens: int) -> float:
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("token counts must be non-negative")
    return round(price_for(model).cost(input_tokens, output_tokens), 6)
