from __future__ import annotations

from rich.console import Console
from rich.theme import Theme

theme = Theme(
    {
        "tag": "bold dim white",
        "heard": "bold cyan",
        "reply": "bold green",
        "timing": "dim yellow",
        "warn": "bold yellow",
        "dim": "dim",
    }
)

console = Console(theme=theme, highlight=False)


def log(tag: str, msg: str):
    console.print(f"[tag]\\[{tag}][/tag] {msg}")


def heard(text: str):
    console.print(f"[tag]\\[heard][/tag] [heard]{text}[/heard]")


def reply(text: str):
    console.print(f"[tag]\\[reply][/tag] [reply]{text}[/reply]")


def timing(tag: str, label: str, seconds: float):
    console.print(f"[tag]\\[{tag}][/tag] [timing]{label} in {seconds:.2f}s[/timing]")


def warn(tag: str, msg: str):
    console.print(f"[tag]\\[{tag}][/tag] [warn]{msg}[/warn]")


def debug(tag: str, msg: str):
    console.print(f"[tag]\\[{tag}][/tag] [dim]{msg}[/dim]")
