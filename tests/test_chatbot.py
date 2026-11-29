import json
from types import SimpleNamespace as NS

import ollama
import pytest

from src import chatbot, tools


def reply(content="", calls=None):
    tool_calls = [NS(function=NS(name=name, arguments=args)) for name, args in (calls or [])] or None
    return NS(message=NS(content=content, tool_calls=tool_calls))


class StubClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, model, messages, tools):
        self.requests.append({"model": model, "messages": list(messages), "tools": tools})
        return self.replies.pop(0)


@pytest.fixture
def configured(hr_clean, tmp_path):
    tools.configure(hr_clean, tmp_path / "models", tmp_path / "figures")
    return hr_clean


def test_plain_reply_updates_history(configured):
    bot = chatbot.ChatBot(client=StubClient([reply("Hello, manager!")]))
    assert bot.ask("Hi") == "Hello, manager!"
    assert [m["role"] for m in bot.history] == ["system", "user", "assistant"]
    assert bot.history[0]["content"] == chatbot.SYSTEM_PROMPT


def test_tool_call_is_executed_and_result_sent_back(configured):
    client = StubClient([reply(calls=[("get_dataset_summary", {})]), reply("There are 400 employees.")])
    bot = chatbot.ChatBot(client=client)
    assert bot.ask("Overview?") == "There are 400 employees."

    roles = [m["role"] for m in bot.history]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    tool_message = bot.history[3]
    assert tool_message["tool_name"] == "get_dataset_summary"
    assert json.loads(tool_message["content"])["rows"] == len(configured)
    assert bot.history[2]["tool_calls"][0]["function"]["name"] == "get_dataset_summary"
    assert bot.tool_log[0]["tool"] == "get_dataset_summary"
    assert bot.tool_log[0]["result"]["rows"] == len(configured)
    assert client.requests[1]["messages"][-1]["role"] == "tool"
    assert client.requests[0]["tools"] == tools.TOOLS


def test_unknown_tool_becomes_an_error_message(configured):
    bot = chatbot.ChatBot(client=StubClient([reply(calls=[("nope", {})]), reply("Sorry.")]))
    assert bot.ask("Do something") == "Sorry."
    assert "Unknown tool" in json.loads(bot.history[3]["content"])["error"]


def test_tool_exception_becomes_an_error_message(configured):
    bad_args = {"wrong_argument": 1}
    bot = chatbot.ChatBot(client=StubClient([reply(calls=[("attrition_by", bad_args)]), reply("Oops.")]))
    assert bot.ask("Group by?") == "Oops."
    assert "failed" in json.loads(bot.history[3]["content"])["error"]


def test_tool_round_cap(configured):
    replies = [reply(calls=[("get_dataset_summary", {})]) for _ in range(chatbot.MAX_TOOL_ROUNDS)]
    bot = chatbot.ChatBot(client=StubClient(replies))
    answer = bot.ask("Loop forever")
    assert "limit" in answer
    assert bot.history[-1] == {"role": "assistant", "content": answer}


def test_use_tools_false_sends_no_tools(configured):
    client = StubClient([reply("Hi!")])
    chatbot.ChatBot(client=client, use_tools=False).ask("Hello")
    assert client.requests[0]["tools"] is None


def test_connection_error_is_reported_clearly():
    class Down:
        def chat(self, **kwargs):
            raise ConnectionError("Failed to connect to Ollama")

    with pytest.raises(chatbot.ChatbotError, match="Cannot reach Ollama"):
        chatbot.ChatBot(client=Down()).ask("Hi")


def test_missing_model_is_reported_with_pull_command():
    class NoModel:
        def chat(self, **kwargs):
            raise ollama.ResponseError("model not found", 404)

    with pytest.raises(chatbot.ChatbotError, match="ollama pull qwen2.5:7b"):
        chatbot.ChatBot(client=NoModel()).ask("Hi")


class StreamStub:
    """Each reply is a list of chunks; chat(stream=True) yields them one by one."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []

    def chat(self, model, messages, tools, stream=False):
        self.requests.append({"stream": stream, "messages": list(messages)})
        return iter(self.replies.pop(0))


def test_ask_stream_yields_tokens_and_updates_history(configured):
    bot = chatbot.ChatBot(client=StreamStub([[reply("Hel"), reply("lo"), reply("!")]]))
    events = list(bot.ask_stream("Hi"))
    assert events == [("token", "Hel"), ("token", "lo"), ("token", "!"), ("done", "Hello!")]
    assert [m["role"] for m in bot.history] == ["system", "user", "assistant"]
    assert bot.history[-1]["content"] == "Hello!"


def test_ask_stream_runs_tool_then_streams_answer(configured):
    client = StreamStub(
        [
            [reply(calls=[("get_dataset_summary", {})])],
            [reply("There are "), reply("400.")],
        ]
    )
    bot = chatbot.ChatBot(client=client)
    events = list(bot.ask_stream("Overview?"))
    kinds = [kind for kind, _ in events]
    assert kinds == ["tool", "token", "token", "done"]
    assert events[0][1]["tool"] == "get_dataset_summary"
    assert events[0][1]["result"]["rows"] == len(configured)
    assert events[-1] == ("done", "There are 400.")
    assert all(request["stream"] for request in client.requests)
    assert [m["role"] for m in bot.history] == ["system", "user", "assistant", "tool", "assistant"]


def test_ask_stream_round_cap(configured):
    replies = [[reply(calls=[("get_dataset_summary", {})])] for _ in range(chatbot.MAX_TOOL_ROUNDS)]
    events = list(chatbot.ChatBot(client=StreamStub(replies)).ask_stream("Loop"))
    assert events[-1][0] == "done" and "limit" in events[-1][1]


def test_ask_stream_connection_error_is_reported_clearly():
    class Down:
        def chat(self, **kwargs):
            def broken():
                raise ConnectionError("down")
                yield

            return broken()

    with pytest.raises(chatbot.ChatbotError, match="Cannot reach Ollama"):
        list(chatbot.ChatBot(client=Down()).ask_stream("Hi"))
