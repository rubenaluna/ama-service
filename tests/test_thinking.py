import asyncio

from src import safeguards
from src.thinking import thinking
from tests.test_app import FakeClient

HISTORY = [
    {"role": "user", "text": "Where have you worked with LangChain?"},
    {"role": "assistant", "text": "At Pienso."},
]


def run(coro):
    return asyncio.run(coro)


def test_no_history_returns_the_question_without_a_call():
    client = FakeClient()
    assert run(thinking.standalone_query("What is your stack?", [], client)) == "What is your stack?"
    assert client.rewrites == []


def test_rewrite_is_used_and_tidied():
    client = FakeClient(rewrite='  "Query: What did you build at Pienso with LangChain?"\nextra chatter')
    out = run(thinking.standalone_query("what about there?", HISTORY, client))
    assert out == "What did you build at Pienso with LangChain?"
    call = client.rewrites[0]
    assert call["model"] == thinking.MODEL and call["timeout"] == thinking.TIMEOUT_SECONDS
    assert "Visitor: Where have you worked" in call["messages"][0]["content"]


def test_empty_or_failed_rewrite_falls_back_to_previous_question_plus_new_one():
    expected = "Where have you worked with LangChain? tell me more"
    assert run(thinking.standalone_query("tell me more", HISTORY, FakeClient(rewrite="  \n "))) == expected
    assert run(thinking.standalone_query("tell me more", HISTORY, FakeClient(rewrite_boom=True))) == expected


def test_rewrite_is_capped():
    out = run(thinking.standalone_query("more", HISTORY, FakeClient(rewrite="q" * 5000)))
    assert len(out) == thinking.MAX_QUERY_CHARS


def test_clean_history_bounds_and_shape():
    turns = [{"role": "ASSISTANT", "text": "orphan reply"}] + [
        {"role": "USER", "text": "u" * 1000},
        {"role": "assistant", "text": "a" * 1000},
        {"role": "SYSTEM", "text": "dropped: not a chat role"},
        {"role": "USER", "text": "   "},
        {"role": "USER", "text": "latest"},
    ]
    out = safeguards.clean_history(turns)
    assert all(t["role"] in ("user", "assistant") for t in out)
    assert out[0]["role"] == "user"  # never starts with an assistant turn
    assert all(len(t["text"]) <= safeguards.MAX_HISTORY_MESSAGE_CHARS for t in out)
    assert sum(len(t["text"]) for t in out) <= safeguards.MAX_HISTORY_TOTAL_CHARS
    assert out[-1]["text"] == "latest"  # newest turns win
    assert safeguards.clean_history(None) == [] and safeguards.clean_history([]) == []
