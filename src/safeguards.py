"""Limits that protect a public endpoint from running up the Anthropic bill."""

import os
import time
from collections import defaultdict, deque

from graphql import GraphQLError

MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "500"))
RATE_LIMIT_PER_MINUTE = int(os.getenv("RATE_LIMIT_PER_MINUTE", "6"))
RATE_LIMIT_PER_DAY = int(os.getenv("RATE_LIMIT_PER_DAY", "60"))
GLOBAL_LIMIT_PER_DAY = int(os.getenv("GLOBAL_LIMIT_PER_DAY", "500"))
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS", "https://rubenluna.com,https://www.rubenluna.com"
    ).split(",")
    if o.strip()
]


class RateLimiter:
    """Sliding-window limits per client plus a global daily budget.

    State is in memory (per process), so it is a best-effort brake. The hard
    caps are the spend limit on the Anthropic workspace and the task count.
    """

    def __init__(self, per_minute: int, per_day: int, global_per_day: int):
        self.per_minute = per_minute
        self.per_day = per_day
        self.global_per_day = global_per_day
        self.hits: dict[str, deque[float]] = defaultdict(deque)
        self.all_hits: deque[float] = deque()

    def allow(self, client: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        day_ago, minute_ago = now - 86400, now - 60
        while self.all_hits and self.all_hits[0] < day_ago:
            self.all_hits.popleft()
        hits = self.hits[client]
        while hits and hits[0] < day_ago:
            hits.popleft()
        if len(self.all_hits) >= self.global_per_day or len(hits) >= self.per_day:
            return False
        if sum(1 for h in hits if h > minute_ago) >= self.per_minute:
            return False
        hits.append(now)
        self.all_hits.append(now)
        return True


limiter = RateLimiter(RATE_LIMIT_PER_MINUTE, RATE_LIMIT_PER_DAY, GLOBAL_LIMIT_PER_DAY)


def client_id(request) -> str:
    """Best-effort client address for a Request or WebSocket."""
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[-1].strip()  # last hop is the proxy's view
    return request.client.host if request.client else "unknown"


def check_request(request, question: str) -> str:
    """Validate a question and charge it to the caller. Returns the cleaned text.

    Raises GraphQLError (shown to the client) when the request is refused.
    """
    origin = request.headers.get("origin")
    if origin and origin not in ALLOWED_ORIGINS:
        raise GraphQLError("Origin not allowed.")
    question = question.strip()
    if not question:
        raise GraphQLError("Please ask a question.")
    if len(question) > MAX_QUESTION_CHARS:
        raise GraphQLError(f"Questions are limited to {MAX_QUESTION_CHARS} characters.")
    if not limiter.allow(client_id(request)):
        raise GraphQLError("Too many questions right now. Please try again later.")
    return question
