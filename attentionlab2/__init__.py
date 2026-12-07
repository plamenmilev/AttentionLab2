"""AttentionLab2 – вариант 2 на емпиричната част (само анализ, познати методи)."""
import sys

__version__ = "0.1.0"
VARIANT = "Вариант 2"


def safe_console() -> None:
    """Символ, който конзолата не може да изпише, не бива да спира изчислението."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")
        except (AttributeError, ValueError):
            pass
