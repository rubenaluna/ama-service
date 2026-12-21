import asyncio

from src import safeguards
from src.thinking import thinking
from tests.fakes import FakeChat

HISTORY = [
    {"role": "user", "text": "Where have you worked with LangChain?"},
    {"role": "assistant", "text": "At Pienso."},
]


def run(coro):
    return asyncio.run(coro)


def test_no_history_returns_the_question_without_a_call():
    model = FakeChat()
    assert run(thinking.standalone_query("What is your stack?", [], model)) == "What is your stack?"
    assert model.calls == []


def test_rewrite_is_used_and_tidied():
    model = FakeChat(parts=['  "Query: What did you build at Pienso ', 'with LangChain?"\nextra chatter'])
    out = run(thinking.standalone_query("what about there?", HISTORY, model))
    assert out == "What did you build at Pienso with LangChain?"
    assert model.system() == thinking.SYSTEM_PROMPT
    assert "Visitor: Where have you worked" in model.human()
    assert model.human().endswith("Latest message: what about there?")


def test_empty_or_failed_rewrite_falls_back_to_previous_question_plus_new_one():
    expected = "Where have you worked with LangChain? tell me more"
    assert run(thinking.standalone_query("tell me more", HISTORY, FakeChat(parts=["  \n "]))) == expected
    assert run(thinking.standalone_query("tell me more", HISTORY, FakeChat(boom=True))) == expected


def test_rewrite_is_capped():
    out = run(thinking.standalone_query("more", HISTORY, FakeChat(parts=["q" * 5000])))
    assert len(out) == thinking.MAX_QUERY_CHARS


def test_braces_in_the_conversation_are_data_not_template_syntax():
    history = [{"role": "user", "text": "What is {question} in {{curly}} braces?"}]
    model = FakeChat(parts=["ok"])
    assert run(thinking.standalone_query("and {this}?", history, model)) == "ok"
    assert "{question}" in model.human() and "{this}" in model.human()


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
