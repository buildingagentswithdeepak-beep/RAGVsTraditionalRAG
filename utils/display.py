# utils/display.py
"""Colored terminal output helpers using rich"""
from rich.console import Console
from rich.panel import Panel
from rich.text import Text
from rich.table import Table
from rich.markdown import Markdown
from rich import box
import time

console = Console()


def header(title: str, style: str = "bold cyan"):
    """Display a prominent header"""
    console.print()
    console.print(Panel(title, style=style, box=box.DOUBLE_EDGE, expand=True))
    console.print()


def step(number: int, icon: str, title: str, style: str = "bold white"):
    """Display a step header"""
    console.print(f"\n  {icon} [bold]Step {number}: {title}[/bold]", style=style)


def info(message: str, indent: int = 5):
    """Display an info line"""
    prefix = " " * indent
    console.print(f"{prefix}{message}")


def success(message: str, indent: int = 5):
    """Display a success message"""
    prefix = " " * indent
    console.print(f"{prefix}[green]✅ {message}[/green]")


def warning(message: str, indent: int = 5):
    """Display a warning message"""
    prefix = " " * indent
    console.print(f"{prefix}[yellow]⚠️  {message}[/yellow]")


def error(message: str, indent: int = 5):
    """Display an error message"""
    prefix = " " * indent
    console.print(f"{prefix}[red]❌ {message}[/red]")


def chunk_display(chunks: list[dict], show_content: bool = False):
    """Display retrieved chunks with scores"""
    for i, chunk in enumerate(chunks, 1):
        score = chunk.get("score", 0)
        source = chunk.get("metadata", {}).get("source", "unknown")
        score_color = "green" if score > 0.7 else "yellow" if score > 0.5 else "red"
        console.print(
            f"     Chunk {i}: [{score_color}]score={score:.3f}[/{score_color}] "
            f"[dim](source: {source})[/dim]"
        )
        if show_content:
            content_preview = chunk["content"][:100] + "..."
            console.print(f"            [dim]{content_preview}[/dim]")


def graded_chunk_display(chunks: list[dict]):
    """Display chunks with relevance grades"""
    for i, chunk in enumerate(chunks, 1):
        score = chunk.get("relevance_score", 0)
        relevant = score > 0.6
        icon = "✅" if relevant else "❌"
        label = "Relevant" if relevant else "Not relevant"
        score_color = "green" if relevant else "red"
        console.print(
            f"     Chunk {i}: {icon} [{score_color}]{label} (score: {score:.2f})[/{score_color}]"
        )


def metrics(total_time: float, chunks_used: int, total_chunks: int, iterations: int):
    """Display final metrics"""
    console.print()
    console.print(
        f"  ⏱️  [bold]Total time:[/bold] {total_time:.1f}s | "
        f"[bold]Chunks used:[/bold] {chunks_used}/{total_chunks} | "
        f"[bold]Iterations:[/bold] {iterations}"
    )


def answer_display(answer: str):
    """Display the final answer in a panel"""
    console.print()
    console.print(
        Panel(
            Markdown(answer),
            title="[bold green]Answer[/bold green]",
            border_style="green",
            padding=(1, 2),
        )
    )


def separator():
    """Display a separator line"""
    console.print("  " + "─" * 60, style="dim")


def thinking(message: str = "Thinking", duration: float = 0.5):
    """Display a brief thinking animation"""
    with console.status(f"[bold cyan]{message}...[/bold cyan]"):
        time.sleep(duration)
