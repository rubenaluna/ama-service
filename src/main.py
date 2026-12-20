"""HTTP API: POST /ask streams an answer as server-sent events."""

import json
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route

load_dotenv()

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s:%(name)s:%(levelname)s: %(message)s"
)
logger = logging.getLogger(__name__)

from src.inference import inference  # noqa: E402  (after load_dotenv: reads env)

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

    State lives in memory, so it is per container: a best-effort brake, not a
    hard cap. The hard caps are Lambda reserved concurrency and the spend limit
    on the Anthropic workspace.
    """

    def __init__(self, per_minute: int, per_day: int, global_per_day: int):
        self.per_minute, self.per_day, self.global_per_day = (
            per_minute,
            per_day,
            global_per_day,
        )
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


def client_id(request: Request) -> str:
    # Behind a Lambda Function URL / proxy the last hop is the one we can trust.
    forwarded = request.headers.get("x-forwarded-for", "")
    if forwarded:
        return forwarded.split(",")[-1].strip()
    return request.client.host if request.client else "unknown"


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


async def ask(request: Request):
    try:
        body = await request.json()
    except ValueError:
        return JSONResponse({"error": "Body must be JSON."}, status_code=400)
    question = body.get("question") if isinstance(body, dict) else None
    if not isinstance(question, str) or not question.strip():
        return JSONResponse({"error": "`question` is required."}, status_code=400)
    question = question.strip()
    if len(question) > MAX_QUESTION_CHARS:
        return JSONResponse(
            {"error": f"Questions are limited to {MAX_QUESTION_CHARS} characters."},
            status_code=413,
        )
    if not limiter.allow(client_id(request)):
        return JSONResponse(
            {"error": "Too many questions right now. Please try again later."},
            status_code=429,
            headers={"Retry-After": "60"},
        )

    async def events():
        try:
            async for text in inference.infer(question):
                yield sse("token", {"text": text})
            yield sse("done", {})
        except Exception:
            logger.exception("Inference failed")
            yield sse("error", {"error": "Something went wrong. Please try again."})

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def health(request: Request):
    return JSONResponse({"status": "ok"})


@asynccontextmanager
async def lifespan(app: Starlette):
    inference.init_index()
    yield


app = Starlette(
    routes=[Route("/ask", ask, methods=["POST"]), Route("/health", health)],
    middleware=[
        Middleware(
            CORSMiddleware,
            allow_origins=ALLOWED_ORIGINS,
            allow_methods=["POST", "OPTIONS"],
            allow_headers=["Content-Type"],
        )
    ],
    lifespan=lifespan,
)
