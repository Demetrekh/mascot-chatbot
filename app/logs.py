"""Console logs: one line per event, with a colored stage (HEARD, APP.RAG, REPLY, ...) and the
connection it belongs to:

    14:32:18.911  🎤 HEARD    #a3f2  "what are your opening hours"     2.8 s audio · STT 0.41 s

Use `log_event` for the conversation's events; plain `logger.info/warning/exception` calls work
too and get a stage from the module they come from. Settings: LOG_LEVEL, LOG_COLOR, LOG_TEXT.
"""

import logging
import os
import re
import sys
import time
from contextvars import ContextVar

from app.config import settings

# Short id of the /talk connection being served. Set once per connection: tasks and worker
# threads started from it inherit the value.
connection: ContextVar[str] = ContextVar("connection", default="")

RESET, BOLD, DIM = "\x1b[0m", "\x1b[1m", "\x1b[2m"
RED, GREEN, YELLOW = "\x1b[31m", "\x1b[32m", "\x1b[33m"
BLUE, MAGENTA, CYAN, WHITE = "\x1b[34m", "\x1b[35m", "\x1b[36m", "\x1b[37m"

# stage -> (icon, color). Only icons that are two columns wide everywhere, to keep lines aligned.
STAGES = {
    "APP": ("🚀", WHITE),
    "SERVER": ("🌐", WHITE),
    "CONNECT": ("🔌", WHITE),
    "HEARD": ("🎤", BLUE),
    "VOICE": ("👤", MAGENTA),
    "STT": ("📝", BLUE),
    "PAUSE": ("⏳", MAGENTA),  # is the sentence complete? (turn detection, hold + merge)
    "LLM": ("🧠", GREEN),
    "APP.RAG": ("📚", CYAN),  # document search: startup check and each search
    "REPLY": ("🤖", GREEN),
    "STOP": ("✋", YELLOW),
    "TURN": ("🏁", WHITE),  # where the time of one turn went
}
_OTHER = ("🔹", WHITE)  # other libraries

# Stage of plain logger calls, by logger name (first match)
_LOGGER_STAGES = (
    ("app.services.stt", "STT"),
    ("app.services.turn", "PAUSE"),
    ("app.services.speaker", "VOICE"),
    ("app.services.llm", "LLM"),
    ("app.services.tools", "APP.RAG"),
    ("app.routers.talk", "REPLY"),
    ("app", "APP"),
    ("uvicorn", "SERVER"),
)
# Log every HTTP request at INFO (and much more at DEBUG)
_NOISY = ("httpx", "httpcore", "google_genai")

_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")  # line breaks, terminal escape codes
NOTE_COLUMN = 48  # notes start here, when the message is shorter


def quote(text: str | None, limit: int = 120) -> str:
    """Something the user or the bot said, ready to log: on one line, shortened, or hidden
    (LOG_TEXT=false). Always use this for conversation text."""
    text = _CONTROL.sub(" ", text or "").strip()
    if not settings.log.text:
        return f"({len(text.split())} words, hidden)"
    return f'"{text[:limit].rstrip()}…"' if len(text) > limit else f'"{text}"'


def log_event(
    logger: logging.Logger, stage: str, message: str, note: str = "", level: int = logging.INFO
) -> None:
    """Log one event. `stage`: a key of STAGES; `note`: side details (timings), shown dimmed."""
    logger.log(level, "%s", message, extra={"stage": stage, "note": note})


def _default_stage(logger_name: str) -> str:
    for prefix, stage in _LOGGER_STAGES:
        if logger_name == prefix or logger_name.startswith(prefix + "."):
            return stage
    return logger_name.split(".")[0].upper()[:8]


class ConsoleFormatter(logging.Formatter):
    def __init__(self, color: bool) -> None:
        super().__init__()
        self._color = color

    def _paint(self, text: str, *codes: str) -> str:
        return f"{''.join(codes)}{text}{RESET}" if self._color and text else text

    def format(self, record: logging.LogRecord) -> str:
        stage = getattr(record, "stage", "") or _default_stage(record.name)
        icon, color = STAGES.get(stage, _OTHER)
        message, note = record.getMessage(), getattr(record, "note", "")
        if record.levelno >= logging.ERROR:
            icon, color, body = "❌", RED, self._paint(message, RED)
        elif record.levelno >= logging.WARNING:
            icon, color, body = "🟡", YELLOW, self._paint(message, YELLOW)
        elif record.levelno < logging.INFO:
            body = self._paint(message, DIM)
        else:
            body = message

        clock = time.strftime("%H:%M:%S", time.localtime(record.created))
        who = f"#{connection.get()}" if connection.get() else ""
        line = "  ".join(
            (
                self._paint(f"{clock}.{int(record.msecs):03d}", DIM),
                f"{icon} {self._paint(f'{stage:<8}', BOLD, color)}",
                self._paint(f"{who:<5}", DIM),
                body,
            )
        )
        if note:
            line += " " * max(2, NOTE_COLUMN - len(message)) + self._paint(note, DIM)
        if record.exc_info:
            line += "\n" + self._paint(self.formatException(record.exc_info), RED)
        return line


def _use_color() -> bool:
    if settings.log.color != "auto":
        return settings.log.color == "always"
    # PyCharm's Run window shows colors but isn't a terminal
    return sys.stderr.isatty() or "PYCHARM_HOSTED" in os.environ


def setup_logging() -> None:
    """Call once, when the app is imported: uvicorn has set up its own logging by then."""
    root = logging.getLogger()
    if root.handlers:  # already configured by someone else (pytest)
        return
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")  # icons and all languages, also into a file
    handler = logging.StreamHandler()
    handler.setFormatter(ConsoleFormatter(color=_use_color()))
    root.addHandler(handler)

    # LOG_LEVEL=DEBUG is for our own logs; other libraries would flood the console.
    level = logging.getLevelNamesMapping()[settings.log.level]
    logging.getLogger("app").setLevel(level)
    root.setLevel(max(level, logging.INFO))
    for name in _NOISY:
        logging.getLogger(name).setLevel(max(level, logging.WARNING))
    for name in ("uvicorn", "uvicorn.access"):  # same style for uvicorn's own lines
        uvicorn_logger = logging.getLogger(name)
        if uvicorn_logger.handlers:  # none: turned off (--no-access-log)
            uvicorn_logger.handlers.clear()
            uvicorn_logger.propagate = True
