"""Building blocks of the chat view: bubbles, streaming answer, tool cards, figures."""
from __future__ import annotations

import json
from pathlib import Path

from PyQt6.QtCore import Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

COLUMN_WIDTH = 780
BUBBLE_TEXT_WIDTH = 520
SUGGESTIONS = [
    "What information do you have about the employees?",
    "What is the total monthly income of the Sales department?",
    "How many employees in Research & Development are at job level 3 or higher?",
    "Which 3 job roles have the highest average monthly income?",
    "Compare the average age of employees who work overtime and those who don't.",
    "What is most strongly related to monthly income?",
    "Does working overtime affect attrition? Compare the rates.",
    "Will a 29-year-old Sales Executive who works overtime leave?",
]


def _named(widget, name: str):
    widget.setObjectName(name)
    return widget


class AutoTextBrowser(QTextBrowser):
    """Markdown text that grows with its content instead of scrolling."""

    def __init__(self):
        super().__init__()
        self.setObjectName("answer")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setOpenExternalLinks(True)
        self.document().setDocumentMargin(0)
        self.document().documentLayout().documentSizeChanged.connect(
            lambda size: self.setFixedHeight(int(size.height()) + 4)
        )


class UserMessage(QWidget):
    def __init__(self, text: str):
        super().__init__()
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        bubble = _named(QFrame(), "userBubble")
        bubble.setMaximumWidth(560)
        inner = QVBoxLayout(bubble)
        inner.setContentsMargins(16, 10, 16, 10)
        label = QLabel(text)
        label.setWordWrap(True)
        label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        # a word-wrapped QLabel reports a tiny width hint; size it to its text, up to the bubble limit
        wanted = label.fontMetrics().boundingRect(0, 0, BUBBLE_TEXT_WIDTH, 10_000, Qt.TextFlag.TextWordWrap, text)
        label.setMinimumWidth(wanted.width() + 4)
        inner.addWidget(label)
        row.addStretch(1)
        row.addWidget(bubble)


class ToolCard(QFrame):
    """Collapsible record of one tool call: name(arguments) and the JSON result."""

    def __init__(self, entry: dict):
        super().__init__()
        self.setObjectName("toolCard")
        result = entry["result"]
        failed = isinstance(result, dict) and "error" in result
        arguments = ", ".join(f"{key}={value!r}" for key, value in entry["arguments"].items())
        if len(arguments) > 70:
            arguments = arguments[:67] + "..."
        self._title = f"{'✕' if failed else '✓'}  {entry['tool']}({arguments})"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.header = _named(QPushButton(), "toolHeader")
        self.header.setCheckable(True)
        self.header.setFlat(True)
        self.header.setCursor(Qt.CursorShape.PointingHandCursor)
        self.header.toggled.connect(self._toggle)
        self.body = _named(QLabel(json.dumps(result, indent=2, default=str)), "toolBody")
        self.body.setWordWrap(True)
        self.body.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.body.hide()
        layout.addWidget(self.header)
        layout.addWidget(self.body)
        self._toggle(False)

    def _toggle(self, expanded: bool):
        self.header.setText(f"{'▾' if expanded else '▸'}  {self._title}")
        self.body.setVisible(expanded)


def figure_label(path: str) -> QLabel | None:
    """Inline image for a saved chart, or None if the file is missing."""
    if not Path(path).is_file():
        return None
    pixmap = QPixmap(path)
    if pixmap.isNull():
        return None
    label = _named(QLabel(), "figure")
    label.setPixmap(pixmap.scaledToWidth(min(520, pixmap.width()), Qt.TransformationMode.SmoothTransformation))
    label.setAlignment(Qt.AlignmentFlag.AlignLeft)
    label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Maximum)
    return label


class AssistantMessage(QWidget):
    """One assistant turn: tool cards, figures and the streamed markdown answer."""

    def __init__(self):
        super().__init__()
        self.stack = QVBoxLayout(self)
        self.stack.setContentsMargins(0, 0, 0, 0)
        self.stack.setSpacing(8)
        self.status = _named(QLabel("Thinking…"), "muted")
        self.text = AutoTextBrowser()
        self.text.hide()
        self.stack.addWidget(self.status)
        self.stack.addWidget(self.text)
        self.buffer = ""
        self.failed = False
        self._render_timer = QTimer(self)
        self._render_timer.setSingleShot(True)
        self._render_timer.setInterval(40)
        self._render_timer.timeout.connect(self._render)

    def add_tool(self, entry: dict):
        position = self.stack.indexOf(self.text)
        self.stack.insertWidget(position, ToolCard(entry))
        result = entry["result"]
        figure = figure_label(result["figure"]) if isinstance(result, dict) and "figure" in result else None
        if figure is not None:
            self.stack.insertWidget(position + 1, figure)
        self.status.setVisible(not self.buffer)

    def append(self, piece: str):
        self.buffer += piece
        self.status.hide()
        self.text.show()
        if not self._render_timer.isActive():
            self._render_timer.start()

    def _render(self):
        self.text.setMarkdown(self.buffer)

    def fail(self, message: str):
        self.failed = True
        self.status.setObjectName("error")
        self.status.style().unpolish(self.status)  # pick up the new object name's style
        self.status.style().polish(self.status)
        self.status.setText(f"⚠ {message}")
        self.status.show()

    def finish(self):
        self._render_timer.stop()
        if self.buffer:
            self._render()
        if not self.failed:
            self.status.hide()


class ChatView(QScrollArea):
    """Scrollable column of messages for one conversation."""

    suggestion = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = _named(QWidget(), "chatInner")
        outer = QHBoxLayout(inner)
        outer.setContentsMargins(24, 24, 24, 24)
        column = QWidget()
        column.setMaximumWidth(COLUMN_WIDTH)
        self.messages = QVBoxLayout(column)
        self.messages.setContentsMargins(0, 0, 0, 0)
        self.messages.setSpacing(22)
        self.messages.addStretch(1)
        outer.addStretch(1)
        outer.addWidget(column, 100)
        outer.addStretch(1)
        self.setWidget(inner)

        self._stick = True
        bar = self.verticalScrollBar()
        bar.rangeChanged.connect(lambda _lo, hi: self._stick and bar.setValue(hi))
        bar.valueChanged.connect(lambda value: setattr(self, "_stick", value >= bar.maximum() - 40))

        self.welcome = self._build_welcome()
        self._add(self.welcome)

    def _build_welcome(self) -> QWidget:
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 60, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(_named(QLabel("How can I help with your team today?"), "welcomeTitle"))
        layout.addWidget(_named(QLabel("Ask about the employee data, or try one of these:"), "muted"))
        for text in SUGGESTIONS:
            chip = _named(QPushButton(text), "chip")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _checked=False, t=text: self.suggestion.emit(t))
            layout.addWidget(chip)
        return box

    def _add(self, widget: QWidget):
        self.messages.insertWidget(self.messages.count() - 1, widget)

    def hide_welcome(self):
        if self.welcome is not None:
            self.welcome.deleteLater()
            self.welcome = None

    def add_user(self, text: str):
        self._stick = True
        self._add(UserMessage(text))

    def add_assistant(self) -> AssistantMessage:
        message = AssistantMessage()
        self._add(message)
        return message
