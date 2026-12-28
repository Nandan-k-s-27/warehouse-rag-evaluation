"""Shared settings for calls to the Claude API."""

from typing import Any

import anthropic
from anthropic.types.beta import BetaMessage

FALLBACK_BETA = "server-side-fallback-2026-07-01"


class ClaudeError(Exception):
    """The API could not serve the request after its own retries. This is never a wrong answer."""


def build_client() -> anthropic.Anthropic:
    """Reads ANTHROPIC_API_KEY, or the profile that `ant auth login` saved."""
    advice = "run `ant auth login`, or set ANTHROPIC_API_KEY"
    # The web page and nginx give up after 90 seconds: one call with its retry must end before that.
    try:
        client = anthropic.Anthropic(timeout=40, max_retries=1)
    except anthropic.AnthropicError as error:  # a saved profile that is missing or damaged
        raise ClaudeError(f"the sign-in for Claude cannot be used: {advice}") from error
    if not (client.api_key or client.auth_token or client.credentials):
        raise ClaudeError(f"no credentials for Claude: {advice}")
    return client


def describe(error: anthropic.APIError) -> str:
    """A reason that is safe to log: no headers, no request body."""
    if isinstance(error, anthropic.APIStatusError):
        return f"HTTP {error.status_code} ({type(error).__name__}), request {error.request_id}"
    return type(error).__name__


def used_fallback(message: BetaMessage) -> bool:
    iterations: list[Any] = list(message.usage.iterations or [])
    return any(item.type == "fallback_message" for item in iterations)
