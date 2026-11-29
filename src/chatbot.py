"""Chat loop with a local Ollama model and tool (function) calling."""
from __future__ import annotations

import contextlib
import json

import ollama

from src import tools

DEFAULT_MODEL = "qwen2.5:7b"
MAX_TOOL_ROUNDS = 5
SYSTEM_PROMPT = (
    "You are an HR analytics assistant for a manager. Reply in clear, concise English. "
    "For any question about the employee dataset (counts, totals, averages, rates, "
    "comparisons, rankings, relationships) or any prediction, call the provided tools and "
    "report only numbers returned by the tools; never invent figures. Use the aggregate tool "
    "for general statistics (including how many employees left: filter Attrition == Yes). Put "
    "EVERY condition mentioned in the question into filters (one object per condition), and use "
    "group_by to compare groups instead of filtering on the groups being compared. Charts are "
    "shown to the manager automatically: never mention file paths or embed images, and never "
    "write tool calls or JSON in your answer. To compare attrition between groups, use "
    "attrition_by (rates per group). When a prediction tool lists defaulted_fields, only say "
    "that those fields were assumed; never invent their values. If you "
    "are unsure which columns or values exist, call describe_columns first. If a tool returns "
    "an error, explain it briefly and ask the manager for the missing or corrected "
    "information. For casual conversation or general questions, answer directly without tools."
)
LIMIT_REPLY = (
    "Sorry, I could not finish that request (tool-call limit reached). "
    "Please rephrase or simplify it."
)


class ChatbotError(RuntimeError):
    """Raised when the Ollama server or the model is unavailable."""


class ChatBot:
    def __init__(self, model: str = DEFAULT_MODEL, client=None, use_tools: bool = True):
        self.model = model
        self.client = client if client is not None else ollama.Client()
        self.use_tools = use_tools
        self.history = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.tool_log = []

    def ask(self, text: str) -> str:
        """Send one user message, run any requested tools, and return the final answer."""
        self.history.append({"role": "user", "content": text})
        for _ in range(MAX_TOOL_ROUNDS):
            message = self._chat().message
            calls = message.tool_calls or []
            entry = {"role": "assistant", "content": message.content or ""}
            if calls:
                entry["tool_calls"] = [
                    {"function": {"name": c.function.name, "arguments": dict(c.function.arguments)}}
                    for c in calls
                ]
            self.history.append(entry)
            if not calls:
                return entry["content"]
            for call in calls:
                result = self._run_tool(call.function.name, dict(call.function.arguments))
                self.history.append(
                    {
                        "role": "tool",
                        "tool_name": call.function.name,
                        "content": json.dumps(result, default=str),
                    }
                )
        self.history.append({"role": "assistant", "content": LIMIT_REPLY})
        return LIMIT_REPLY

    def ask_stream(self, text: str):
        """Like ask(), but yield events as they happen.

        ("token", str) for each piece of answer text, ("tool", log_entry) after each tool
        runs, and finally ("done", answer). The history is updated exactly as in ask().
        """
        self.history.append({"role": "user", "content": text})
        for _ in range(MAX_TOOL_ROUNDS):
            content, calls = "", []
            with self._translate_errors():
                for chunk in self.client.chat(**self._request(stream=True)):
                    piece = chunk.message.content or ""
                    if piece:
                        content += piece
                        yield ("token", piece)
                    calls.extend(chunk.message.tool_calls or [])
            entry = {"role": "assistant", "content": content}
            if calls:
                entry["tool_calls"] = [
                    {"function": {"name": c.function.name, "arguments": dict(c.function.arguments)}}
                    for c in calls
                ]
            self.history.append(entry)
            if not calls:
                yield ("done", content)
                return
            for call in calls:
                result = self._run_tool(call.function.name, dict(call.function.arguments))
                self.history.append(
                    {
                        "role": "tool",
                        "tool_name": call.function.name,
                        "content": json.dumps(result, default=str),
                    }
                )
                yield ("tool", self.tool_log[-1])
        self.history.append({"role": "assistant", "content": LIMIT_REPLY})
        yield ("token", LIMIT_REPLY)
        yield ("done", LIMIT_REPLY)

    def _request(self, **extra) -> dict:
        return {
            "model": self.model,
            "messages": self.history,
            "tools": tools.TOOLS if self.use_tools else None,
            **extra,
        }

    def _chat(self):
        with self._translate_errors():
            return self.client.chat(**self._request())

    @contextlib.contextmanager
    def _translate_errors(self):
        try:
            yield
        except ConnectionError as exc:
            raise ChatbotError(
                "Cannot reach Ollama. Start the Ollama app or service and try again."
            ) from exc
        except ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise ChatbotError(
                    f"Model '{self.model}' is not installed. Run: ollama pull {self.model}"
                ) from exc
            raise

    def _run_tool(self, name: str, arguments: dict):
        function = tools.TOOL_FUNCTIONS.get(name)
        if function is None:
            result = {"error": f"Unknown tool {name!r}. Available tools: {sorted(tools.TOOL_FUNCTIONS)}"}
        else:
            try:
                result = function(**arguments)
            except Exception as exc:  # any tool failure goes back to the model as text
                result = {"error": f"Tool {name} failed: {exc}"}
        self.tool_log.append({"tool": name, "arguments": arguments, "result": result})
        return result
