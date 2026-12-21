import json

import pytest
from starlette.testclient import TestClient

from src import main, safeguards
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
    monkeypatch.setattr(safeguards, "limiter", safeguards.RateLimiter(100, 100, 100))
    # no lifespan (no `with`): the index is already built above
    return TestClient(main.app), fake


def gql(client, question, headers=None):
    return client.post(
        "/graphql",
        json={"query": "query($q: String!){ ask(question: $q) }", "variables": {"q": question}},
        headers=headers or {},
    ).json()


def subscribe(client, question, headers=None):
    """Run the subscription over graphql-transport-ws; return (tokens, errors)."""
    tokens, errors = [], []
    with client.websocket_connect(
        "/graphql", subprotocols=["graphql-transport-ws"], headers=headers or {}
    ) as ws:
        ws.send_json({"type": "connection_init"})
        assert ws.receive_json()["type"] == "connection_ack"
        ws.send_json(
            {
                "id": "1",
                "type": "subscribe",
                "payload": {
                    "query": "subscription($q: String!){ ask(question: $q) }",
                    "variables": {"q": question},
                },
            }
        )
        while True:
            msg = ws.receive_json()
            if msg["type"] == "next":
                if msg["payload"].get("errors"):
                    errors += [e["message"] for e in msg["payload"]["errors"]]
                else:
                    tokens.append(msg["payload"]["data"]["ask"])
            elif msg["type"] == "error":
                errors += [e["message"] for e in msg["payload"]]
                break
            elif msg["type"] == "complete":
                break
    return tokens, errors


def test_retrieval_returns_the_relevant_section(app_client):
    docs = inference.retrieve("what music do you write?", k=1)
    assert "music" in docs[0].lower() and docs[0].startswith("Hobbies")


def test_query_returns_the_whole_answer(app_client):
    client, fake = app_client
    assert gql(client, "Tell me about Pienso LangChain work") == {"data": {"ask": "Hello there"}}
    content = fake.calls[0]["messages"][0]["content"]
    assert fake.calls[0]["model"] == inference.MODEL
    assert "Pienso" in content and "<context>" in content  # retrieved context reached the model


def test_subscription_streams_tokens(app_client):
    client, _ = app_client
    tokens, errors = subscribe(client, "Tell me about Pienso")
    assert tokens == ["Hello", " there"] and errors == []


def test_input_is_validated(app_client):
    client, _ = app_client
    assert "Please ask a question" in gql(client, "   ")["errors"][0]["message"]
    too_long = "x" * (safeguards.MAX_QUESTION_CHARS + 1)
    assert "limited to" in gql(client, too_long)["errors"][0]["message"]
    _, errors = subscribe(client, too_long)
    assert "limited to" in errors[0]


def test_rate_limits_apply_to_queries_and_subscriptions(app_client, monkeypatch):
    client, _ = app_client
    monkeypatch.setattr(safeguards, "limiter", safeguards.RateLimiter(2, 100, 100))
    assert "data" in gql(client, "hi")
    assert subscribe(client, "hi")[1] == []
    assert "Too many" in gql(client, "hi")["errors"][0]["message"]


def test_disallowed_origin_is_refused_over_http_and_websocket(app_client):
    client, _ = app_client
    bad = {"Origin": "https://evil.example"}
    assert "Origin not allowed" in gql(client, "hi", bad)["errors"][0]["message"]
    assert "Origin not allowed" in subscribe(client, "hi", bad)[1][0]
    ok = {"Origin": "https://rubenluna.com"}
    assert gql(client, "hi", ok) == {"data": {"ask": "Hello there"}}


def test_model_errors_are_generic_and_do_not_leak(app_client, monkeypatch):
    client, _ = app_client
    monkeypatch.setattr(inference, "_client", FakeClient(boom=True))
    assert gql(client, "hi")["errors"][0]["message"] == "Something went wrong. Please try again."
    _, errors = subscribe(client, "hi")
    assert errors == ["Something went wrong. Please try again."]


def test_refusal_stop_reason_yields_polite_text(app_client, monkeypatch):
    client, _ = app_client
    monkeypatch.setattr(inference, "_client", FakeClient(parts=(), stop_reason="refusal"))
    assert gql(client, "hi") == {"data": {"ask": inference.REFUSAL_TEXT}}


def test_cors_preflight_only_for_configured_origins(app_client):
    client, _ = app_client
    ok = client.options(
        "/graphql",
        headers={"Origin": "https://rubenluna.com", "Access-Control-Request-Method": "POST",
                 "Access-Control-Request-Headers": "content-type"},
    )
    assert ok.headers.get("access-control-allow-origin") == "https://rubenluna.com"
    bad = client.options(
        "/graphql",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST"},
    )
    assert "access-control-allow-origin" not in bad.headers


def test_rate_limiter_windows_and_global_budget():
    rl = safeguards.RateLimiter(per_minute=2, per_day=3, global_per_day=4)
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
