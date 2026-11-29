"""Live smoke test against a real Ollama server. Run with: $env:RUN_OLLAMA = "1"."""
import os
import pathlib

import pytest

from src import chatbot, models, pipeline, tools

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
pytestmark = pytest.mark.skipif(os.environ.get("RUN_OLLAMA") != "1", reason="set RUN_OLLAMA=1 to run")


def test_live_chat_and_function_calling(tmp_path):
    df = pipeline.clean_data(pipeline.load_data(DATA))
    models.train_all(df, tmp_path / "models")
    tools.configure(df, tmp_path / "models", tmp_path / "figures")

    bot = chatbot.ChatBot()
    assert bot.ask("Hello! Who are you?").strip()
    answer = bot.ask("What is the overall attrition rate in our dataset?")
    assert answer.strip()
    assert any(entry["tool"] == "get_dataset_summary" for entry in bot.tool_log)
