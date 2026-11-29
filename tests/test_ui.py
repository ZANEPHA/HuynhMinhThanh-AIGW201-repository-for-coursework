import os
import time

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PyQt6")

from PyQt6.QtGui import QImage  # noqa: E402
from PyQt6.QtWidgets import QApplication, QLabel  # noqa: E402

from ui import app as ui_app  # noqa: E402
from ui.widgets import AssistantMessage, ToolCard  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    return QApplication.instance() or QApplication([])


class FakeBot:
    def __init__(self, events=(), error=None):
        self.events, self.error, self.asked = list(events), error, []

    def ask_stream(self, text):
        self.asked.append(text)
        yield from self.events
        if self.error:
            raise self.error


def wait_until(condition, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        QApplication.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def make_window(bot):
    return ui_app.MainWindow(lambda: bot)


def assistant_messages(window):
    return window.current.view.findChildren(AssistantMessage)


def send(window, text):
    window.input.setPlainText(text)
    window.send()
    return wait_until(lambda: window.current.worker is None)


def test_streamed_answer_tool_card_and_figure(qapp, tmp_path):
    figure = tmp_path / "chart.png"
    image = QImage(40, 30, QImage.Format.Format_RGB32)
    image.fill(0xFFFFFF)
    assert image.save(str(figure))
    entry = {"tool": "attrition_by", "arguments": {"column": "OverTime"}, "result": {"figure": str(figure)}}
    bot = FakeBot([("tool", entry), ("token", "Overtime "), ("token", "**matters**."), ("done", "Overtime **matters**.")])
    window = make_window(bot)

    assert send(window, "Does overtime matter?")
    assert bot.asked == ["Does overtime matter?"]
    (message,) = assistant_messages(window)
    assert "Overtime matters." in message.text.toPlainText()
    (card,) = message.findChildren(ToolCard)
    assert "attrition_by(column='OverTime')" in card.header.text()
    assert card.body.isHidden()
    card.header.setChecked(True)
    assert not card.body.isHidden()
    assert any(label.objectName() == "figure" for label in message.findChildren(QLabel))
    assert window.send_button.isEnabled()
    assert window.chat_list.item(0).text() == "Does overtime matter?"
    assert window.input.toPlainText() == ""


def test_errors_are_shown_inside_the_conversation(qapp):
    window = make_window(FakeBot(error=RuntimeError("Cannot reach Ollama.")))
    assert send(window, "Hi")
    (message,) = assistant_messages(window)
    assert message.failed
    assert "Cannot reach Ollama." in message.status.text()
    assert window.send_button.isEnabled()


def test_new_chat_creates_independent_conversation(qapp):
    bots = []

    def factory():
        bots.append(FakeBot([("token", "ok"), ("done", "ok")]))
        return bots[-1]

    window = ui_app.MainWindow(factory)
    assert send(window, "first")
    window.new_chat()
    assert len(window.conversations) == 2
    assert window.chat_list.count() == 2
    assert window.current.bot is bots[1]
    assert window.current.item.text() == "New chat"
    assert not assistant_messages(window)
    assert send(window, "second")
    assert bots[0].asked == ["first"] and bots[1].asked == ["second"]


def test_empty_input_is_ignored_and_theme_toggles(qapp):
    window = make_window(FakeBot())
    window.input.setPlainText("   ")
    window.send()
    assert window.current.worker is None

    light = window.styleSheet()
    window.toggle_theme()
    assert window.styleSheet() != light
    assert "Light" in window.theme_button.text()
