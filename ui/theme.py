"""Light and dark palettes and the Qt style sheet (Claude-like warm colours)."""
from string import Template

LIGHT = dict(
    bg="#FAF9F5", sidebar="#F0EEE6", surface="#EAE7DC", card="#FFFFFF", text="#1F1E1D",
    muted="#6B6A68", border="#DDD9CC", accent="#C96442", accent_text="#FFFFFF", error="#B3261E",
)
DARK = dict(
    bg="#262624", sidebar="#1F1E1D", surface="#3A3935", card="#30302E", text="#ECEBE6",
    muted="#A09F9A", border="#47453F", accent="#D97757", accent_text="#1F1E1D", error="#F2867D",
)

_QSS = Template(
    """
* { font-family: "Segoe UI", sans-serif; font-size: 10.5pt; }
QMainWindow, #central, #chatInner, QScrollArea { background: $bg; color: $text; border: none; }
#sidebar { background: $sidebar; border-right: 1px solid $border; }
#brand { font-size: 13pt; font-weight: 600; color: $text; padding: 4px 4px 8px 4px; }
#newChat { background: transparent; border: 1px solid $border; border-radius: 10px; padding: 9px 12px;
           text-align: left; color: $accent; font-weight: 600; }
#newChat:hover { background: $surface; }
QListWidget { background: transparent; border: none; outline: 0; }
QListWidget::item { padding: 9px 10px; border-radius: 8px; color: $text; }
QListWidget::item:hover { background: $surface; }
QListWidget::item:selected { background: $surface; color: $text; }
#themeBtn { background: transparent; border: none; color: $muted; text-align: left; padding: 8px 4px; }
#themeBtn:hover { color: $text; }
#welcomeTitle { font-size: 20pt; font-weight: 600; color: $text; }
#chip { background: $card; border: 1px solid $border; border-radius: 14px; padding: 9px 14px;
        color: $text; text-align: left; }
#chip:hover { border-color: $accent; }
#userBubble { background: $surface; border-radius: 16px; }
#userBubble QLabel { background: transparent; color: $text; }
#answer { background: transparent; border: none; color: $text; selection-background-color: $accent;
          selection-color: $accent_text; }
#muted { color: $muted; }
#error { color: $error; }
#toolCard { background: $card; border: 1px solid $border; border-radius: 10px; }
#toolHeader { background: transparent; border: none; color: $muted; text-align: left; padding: 6px 10px;
              font-family: "Cascadia Mono", Consolas, monospace; font-size: 9.5pt; }
#toolHeader:hover { color: $text; }
#toolBody { background: transparent; color: $text; padding: 2px 12px 10px 12px;
            font-family: "Cascadia Mono", Consolas, monospace; font-size: 9pt; }
#figure { background: #FFFFFF; border: 1px solid $border; border-radius: 8px; padding: 4px; }
#inputFrame { background: $card; border: 1px solid $border; border-radius: 18px; }
#inputFrame QPlainTextEdit { background: transparent; border: none; color: $text;
                             selection-background-color: $accent; selection-color: $accent_text; }
#send { background: $accent; color: $accent_text; border: none; border-radius: 17px; font-size: 14pt;
        font-weight: bold; }
#send:disabled { background: $border; }
#hint { color: $muted; font-size: 9pt; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 2px; }
QScrollBar::handle:vertical { background: $border; border-radius: 4px; min-height: 30px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
"""
)


def stylesheet(palette: dict) -> str:
    return _QSS.substitute(palette)
