import json

import pytest
from starlette.testclient import TestClient

from src import main
from src.inference import inference

BIO = """# Bio
## Experience
### Pienso - Senior Full-Stack Engineer
Built LLM agent features with LangChain and LanceDB.
### Worlds - UI Team Lead
Led a two person team building annotation tools in React.
## Hobbies
I write and record music and lift weights.
"""


class FakeStream:
    def __init__(self, parts, stop_reason="end_turn"):
        self.parts, self.stop_reason = parts, stop_reason

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    @property
    def text_stream(self):
        async def gen():
            for p in self.parts:
                yield p

        return gen()

    async def get_final_message(self):
        return type("M", (), {"stop_reason": self.stop_reason})()


class FakeClient:
    def __init__(self, parts=("Hello", " there"), stop_reason="end_turn", boom=False):
        self.calls, self.parts, self.stop_reason, self.boom = [], parts, stop_reason, boom
        self.messages = self

    def stream(self, **kwargs):
        self.calls.append(kwargs)
        if self.boom:
            raise RuntimeError("api down")
        return FakeStream(self.parts, self.stop_reason)


@pytest.fixture
def app_client(monkeypatch, chroma, embedder):
    inference.init_index(chroma, BIO, embedder)
    fake = FakeClient()
    monkeypatch.setattr(inference, "_client", fake)
    monkeypatch.setattr(main, "limiter", main.RateLimiter(100, 100, 100))
    # no lifespan: the index is already built above
    return TestClient(main.app), fake


def parse_sse(text):
    events = []
    for block in text.strip().split("\n\n"):
        lines = dict(ln.split(": ", 1) for ln in block.split("\n"))
        events.append((lines["event"], json.loads(lines["data"])))
    return events


def test_retrieval_returns_the_relevant_section(app_client):
    docs = inference.retrieve("what music do you write?", k=1)
    assert "music" in docs[0].lower() and docs[0].startswith("Hobbies")


def test_ask_streams_tokens_then_done(app_client):
    client, fake = app_client
    r = client.post("/ask", json={"question": "Tell me about Pienso LangChain work"})
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(r.text)
    assert events == [("token", {"text": "Hello"}), ("token", {"text": " there"}), ("done", {})]
    call = fake.calls[0]
    assert call["model"] == inference.MODEL
    assert "Pienso" in call["messages"][0]["content"]  # retrieved context reached the model
    assert "<context>" in call["messages"][0]["content"]


def test_ask_validates_input(app_client):
    client, _ = app_client
    assert client.post("/ask", content="not json").status_code == 400
    assert client.post("/ask", json={}).status_code == 400
    assert client.post("/ask", json={"question": "   "}).status_code == 400
    too_long = "x" * (main.MAX_QUESTION_CHARS + 1)
    assert client.post("/ask", json={"question": too_long}).status_code == 413


def test_ask_rate_limits(app_client, monkeypatch):
    client, _ = app_client
    monkeypatch.setattr(main, "limiter", main.RateLimiter(2, 100, 100))
    codes = [client.post("/ask", json={"question": "hi"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_model_errors_become_an_error_event_without_leaking_details(app_client, monkeypatch):
    client, _ = app_client
    monkeypatch.setattr(inference, "_client", FakeClient(boom=True))
    events = parse_sse(client.post("/ask", json={"question": "hi"}).text)
    assert events[-1][0] == "error"
    assert "api down" not in json.dumps(events)


def test_refusal_stop_reason_yields_polite_text(app_client, monkeypatch):
    client, _ = app_client
    monkeypatch.setattr(inference, "_client", FakeClient(parts=(), stop_reason="refusal"))
    events = parse_sse(client.post("/ask", json={"question": "hi"}).text)
    assert events[0] == ("token", {"text": inference.REFUSAL_TEXT})


def test_cors_only_allows_configured_origins(app_client):
    client, _ = app_client
    ok = client.options(
        "/ask",
        headers={
            "Origin": "https://rubenluna.com",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert ok.headers.get("access-control-allow-origin") == "https://rubenluna.com"
    bad = client.options(
        "/ask",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in bad.headers


def test_rate_limiter_windows_and_global_budget():
    rl = main.RateLimiter(per_minute=2, per_day=3, global_per_day=4)
    assert rl.allow("a", 0) and rl.allow("a", 1)
    assert not rl.allow("a", 2)  # per-minute
    assert rl.allow("a", 100)  # window moved on
    assert not rl.allow("a", 200)  # per-day (3 used)
    assert rl.allow("b", 201)
    assert not rl.allow("c", 202)  # global budget (4 used)
    assert rl.allow("c", 86400 * 2)  # a day later everything resets


def test_health(app_client):
    client, _ = app_client
    assert client.get("/health").json() == {"status": "ok"}
