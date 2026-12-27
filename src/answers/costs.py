"""Work out what a request cost, from the usage figures that the API returns."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import structlog

log = structlog.get_logger()

PRICES_CHECKED_ON = "2026-12-23"
MILLION = 1_000_000


@dataclass(frozen=True)
class Price:
    """US dollars for a million tokens."""

    input: float
    output: float
    cache_read: float

    @property
    def cache_write_5m(self) -> float:
        return self.input * 1.25

    @property
    def cache_write_1h(self) -> float:
        return self.input * 2


# https://platform.claude.com/docs/en/about-claude/pricing. The list includes models that a fallback can choose.
CLAUDE: Mapping[str, Price] = MappingProxyType(
    {
        "claude-opus-5-6": Price(4, 20, 0.20),
        "claude-opus-5-5": Price(4, 20, 0.20),
        "claude-opus-5": Price(5, 25, 0.50),
        "claude-opus-4-8": Price(5, 25, 0.50),
        "claude-opus-4-7": Price(5, 25, 0.50),
        "claude-opus-4-6": Price(5, 25, 0.50),
        "claude-sonnet-5-6": Price(2, 10, 0.10),
        "claude-sonnet-5-5": Price(2, 10, 0.10),
        "claude-sonnet-5": Price(2, 10, 0.20),
        "claude-haiku-5-5": Price(0.10, 0.50, 0.01),
    }
)
# https://docs.voyageai.com/docs/pricing. The free allowance is not subtracted.
VOYAGE: Mapping[str, float] = MappingProxyType({"voyage-4-lite": 0.02, "rerank-3-lite": 0.02})


def claude_price(model: str) -> Price:
    price = CLAUDE.get(model)
    if price is None:
        # Count an unknown model at the highest price in the list: the spending limit must never be too generous.
        price = max(CLAUDE.values(), key=lambda item: item.output)
        log.warning("unknown_model_price", model=model)
    return price


def _attempt_cost(model: str, usage: dict[str, Any]) -> float:
    price = claude_price(model)
    writes = usage.get("cache_creation") or {}
    long_writes = writes.get("ephemeral_1h_input_tokens") or 0
    short_writes = max(0, (usage.get("cache_creation_input_tokens") or 0) - long_writes)
    return (
        (usage.get("input_tokens") or 0) * price.input
        + (usage.get("output_tokens") or 0) * price.output
        + (usage.get("cache_read_input_tokens") or 0) * price.cache_read
        + short_writes * price.cache_write_5m
        + long_writes * price.cache_write_1h
    ) / MILLION


def claude_cost(model: str, usage: dict[str, Any]) -> float:
    """After a fallback, `iterations` lists every attempt; the totals describe only the last one."""
    attempts = usage.get("iterations") or []
    if attempts:
        return sum(_attempt_cost(attempt.get("model") or model, attempt) for attempt in attempts)
    return _attempt_cost(model, usage)


def voyage_price(model: str) -> float:
    price = VOYAGE.get(model)
    if price is None:
        price = max(VOYAGE.values())
        log.warning("unknown_model_price", model=model)
    return price


def voyage_cost(model: str, tokens: int) -> float:
    return max(0, tokens) * voyage_price(model) / MILLION


def largest_voyage_cost(model: str, tokens: int) -> float:
    """An upper estimate before a Voyage call, using the highest known price for unknown models."""
    return max(0, tokens) * voyage_price(model) / MILLION


def largest_cost(model: str, input_chars: int, max_output_tokens: int) -> float:
    """An upper estimate before a call: one token per character covers dense non-ASCII scripts,
    priced at the highest fallback-eligible Claude rate (and never below the requested model).
    """
    requested = claude_price(model)
    max_input = max(requested.input, *(item.input for item in CLAUDE.values()))
    max_output = max(requested.output, *(item.output for item in CLAUDE.values()))
    return (max(0, input_chars) * max_input + max(0, max_output_tokens) * max_output) / MILLION
