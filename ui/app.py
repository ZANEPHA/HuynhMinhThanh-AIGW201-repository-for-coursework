"""Desktop chat window for the HR assistant. Run from coursework/:  python -m ui.app"""
from __future__ import annotations

import sys
from pathlib import Path

from PyQt6.QtCore import QObject, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ui.theme import DARK, LIGHT, stylesheet
from ui.widgets import COLUMN_WIDTH, ChatView
from ui.worker import StreamWorker

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
TITLE_LENGTH = 32
INPUT_MIN, INPUT_MAX = 44, 150


class ChatInput(QPlainTextEdit):
    """Enter sends, Shift+Enter inserts a new line; grows with its content."""

    submitted = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setPlaceholderText("Ask about your employees…")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.document().setDocumentMargin(6)
        self.document().documentLayout().documentSizeChanged.connect(self._fit)
        self._fit()

    def _fit(self, *_):
        height = int(self.document().size().height()) + 8
        self.setFixedHeight(max(INPUT_MIN, min(INPUT_MAX, height)))

    def keyPressEvent(self, event):
        is_enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        if is_enter and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
        else:
            super().keyPressEvent(event)


class Conversation(QObject):
    """One chat: its ChatBot, its view, its list entry and the running worker (if any)."""

    busy_changed = pyqtSignal()

    def __init__(self, bot):
        super().__init__()
        self.bot = bot
        self.view = ChatView()
        self.item = QListWidgetItem("New chat")
        self.worker: StreamWorker | None = None
        self.started = False

    def send(self, text: str):
        if not self.started:
            self.started = True
            self.item.setText(text if len(text) <= TITLE_LENGTH else text[: TITLE_LENGTH - 1] + "…")
            self.view.hide_welcome()
        self.view.add_user(text)
        message = self.view.add_assistant()
        worker = StreamWorker(self.bot, text)
        worker.token.connect(message.append)
        worker.tool.connect(message.add_tool)
        worker.failed.connect(message.fail)
        worker.finished.connect(message.finish)
        worker.finished.connect(self._finished)
        self.worker = worker
        self.busy_changed.emit()
        worker.start()

    def _finished(self):
        if self.worker is not None:
            self.worker.wait()  # thread already done; avoids destroying a still-finishing QThread
        self.worker = None
        self.busy_changed.emit()

    def stop(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.worker.wait(3000)


class MainWindow(QWidget):
    def __init__(self, bot_factory):
        super().__init__()
        self.bot_factory = bot_factory
        self.conversations: list[Conversation] = []
        self.dark = False
        self.setWindowTitle("HR Assistant")
        self.resize(1100, 760)
        self.setMinimumSize(720, 520)
        self.setObjectName("central")

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())
        root.addLayout(self._build_main(), 1)

        self._apply_theme()
        self.new_chat()

    # ---- layout -------------------------------------------------------------------
    def _build_sidebar(self) -> QWidget:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(260)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(14, 16, 14, 12)
        layout.setSpacing(8)
        brand = QLabel("✻  HR Assistant")
        brand.setObjectName("brand")
        new_button = QPushButton("＋  New chat")
        new_button.setObjectName("newChat")
        new_button.setCursor(Qt.CursorShape.PointingHandCursor)
        new_button.clicked.connect(self.new_chat)
        self.chat_list = QListWidget()
        self.chat_list.currentRowChanged.connect(self._select)
        self.theme_button = QPushButton()
        self.theme_button.setObjectName("themeBtn")
        self.theme_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.theme_button.clicked.connect(self.toggle_theme)
        layout.addWidget(brand)
        layout.addWidget(new_button)
        layout.addWidget(self.chat_list, 1)
        layout.addWidget(self.theme_button)
        return sidebar

    def _build_main(self) -> QVBoxLayout:
        main = QVBoxLayout()
        main.setContentsMargins(0, 0, 0, 14)
        main.setSpacing(6)
        self.stack = QStackedWidget()
        main.addWidget(self.stack, 1)

        frame = QFrame()
        frame.setObjectName("inputFrame")
        frame.setMaximumWidth(COLUMN_WIDTH)
        row = QHBoxLayout(frame)
        row.setContentsMargins(12, 6, 8, 6)
        self.input = ChatInput()
        self.input.submitted.connect(self.send)
        self.send_button = QPushButton("↑")
        self.send_button.setObjectName("send")
        self.send_button.setFixedSize(34, 34)
        self.send_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.send_button.clicked.connect(self.send)
        row.addWidget(self.input, 1)
        row.addWidget(self.send_button, 0, Qt.AlignmentFlag.AlignBottom)

        holder = QHBoxLayout()
        holder.setContentsMargins(24, 0, 24, 0)
        holder.addStretch(1)
        holder.addWidget(frame, 100)
        holder.addStretch(1)
        main.addLayout(holder)
        hint = QLabel("Enter to send · Shift+Enter for a new line")
        hint.setObjectName("hint")
        hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        main.addWidget(hint)
        return main

    # ---- behaviour ----------------------------------------------------------------
    @property
    def current(self) -> Conversation | None:
        row = self.chat_list.currentRow()
        return self.conversations[row] if 0 <= row < len(self.conversations) else None

    def new_chat(self):
        conversation = Conversation(self.bot_factory())
        conversation.view.suggestion.connect(self.send)
        conversation.busy_changed.connect(self._refresh_controls)
        self.conversations.insert(0, conversation)
        self.stack.insertWidget(0, conversation.view)
        self.chat_list.insertItem(0, conversation.item)
        self.chat_list.setCurrentRow(0)
        self.input.setFocus()

    def _select(self, row: int):
        if 0 <= row < len(self.conversations):
            self.stack.setCurrentWidget(self.conversations[row].view)
            self._refresh_controls()

    def _refresh_controls(self):
        conversation = self.current
        self.send_button.setEnabled(conversation is not None and conversation.worker is None)

    def send(self, text: str | None = None):
        conversation = self.current
        if conversation is None or conversation.worker is not None:
            return
        text = (text if isinstance(text, str) else self.input.toPlainText()).strip()
        if not text:
            return
        self.input.clear()
        conversation.send(text)

    def toggle_theme(self):
        self.dark = not self.dark
        self._apply_theme()

    def _apply_theme(self):
        self.setStyleSheet(stylesheet(DARK if self.dark else LIGHT))
        self.theme_button.setText("☀  Light mode" if self.dark else "☾  Dark mode")

    def closeEvent(self, event):
        for conversation in self.conversations:
            conversation.stop()
        super().closeEvent(event)


def make_bot_factory():
    """Load the data, make sure the models exist, and return a ChatBot constructor."""
    from src import chatbot, models, pipeline, tools

    df = pipeline.clean_data(pipeline.load_data(DATA_PATH))
    if not all((models.MODELS_DIR / f"{kind}.joblib").exists() for kind in ("classifier", "regressor")):
        print("Training the models (first run only)...")
        models.train_all(df)
    tools.configure(df)
    return chatbot.ChatBot


def main() -> int:
    app = QApplication(sys.argv)
    try:
        factory = make_bot_factory()
    except Exception as exc:
        QMessageBox.critical(None, "HR Assistant", f"Could not start the assistant:\n{exc}")
        return 1
    window = MainWindow(factory)
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
