"""Runs ChatBot.ask_stream off the GUI thread and relays its events as Qt signals."""
from PyQt6.QtCore import QThread, pyqtSignal


class StreamWorker(QThread):
    token = pyqtSignal(str)
    tool = pyqtSignal(dict)
    failed = pyqtSignal(str)

    def __init__(self, bot, text: str):
        super().__init__()
        self.bot = bot
        self.text = text

    def run(self):
        try:
            for kind, payload in self.bot.ask_stream(self.text):
                if self.isInterruptionRequested():
                    break
                if kind == "token":
                    self.token.emit(payload)
                elif kind == "tool":
                    self.tool.emit(payload)
        except Exception as exc:  # shown inside the conversation instead of crashing the app
            self.failed.emit(str(exc) or exc.__class__.__name__)
