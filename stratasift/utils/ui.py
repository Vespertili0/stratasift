import sys
from contextlib import contextmanager
from typing import Generator
import click
from rich.console import Console
from rich.text import Text


class TUIConsole:
    """Encapsulates the Rich console to handle Graceful Degradation (Edge Case 3)."""

    def __init__(self) -> None:
        self.is_interactive = sys.stdout.isatty()
        # If not interactive, Rich automatically strips ANSI codes when force_terminal=False.
        self.console = Console(
            force_terminal=self.is_interactive, force_interactive=self.is_interactive
        )

    def print(self, message: str, nl: bool = True) -> None:
        """Print a message to the console."""
        self.console.print(message, end="\n" if nl else "")


tui_console = TUIConsole()


@contextmanager
def AnalysisSpinner(
    message: str = "Analysis Block Active: Populating tmp-ContextDB...",
) -> Generator[None, None, None]:
    """Provides a spinner that gracefully degrades to static logging in non-TTY environments."""
    if tui_console.is_interactive:
        with tui_console.console.status(
            f"[bold cyan]⚙️  {message}[/bold cyan]", spinner="dots"
        ):
            yield
    else:
        click.echo(f"   ⚙️  {message}")
        yield
        click.echo("   ✅ Analysis Block complete.")


def stream_supervisor_thought(model: str, message: str) -> None:
    """Format and stream supervisor thoughts during Triage and Network phases."""
    tui_console.print(f"   [bold blue]👤 Supervisor ({model})[/bold blue]: {message}")


def log_event(message: str) -> None:
    """Generic log event with rich formatting."""
    tui_console.print(message)


LOGO_ART_6_LAYER = r"""
   ░▒▓█████████████████▓▒░       S T R A T A S I F T
      ▀███████████████▀           ━━━━━━━━━━━━━━━━━━━━━━━━━━━━
        ▀███████████▀             Multi-Agent Literature
          ▀███████▀               Synthesis & Knowledge Graph
            ▀███▀
              ▀
"""

COMPACT_LOGO = "[░▒▓█ STRATASIFT █▓▒░] Multi-Agent Synthesis Engine"


def print_banner(console: Console) -> None:
    """Renders the 6-layer StrataSift CLI gradient logo banner."""
    if not console.is_terminal or console.width < 75:
        console.print(f"[bold cyan]{COMPACT_LOGO}[/bold cyan]\n")
        return

    # 6-Layer Functional Color Palette
    layer_colors = [
        "#C2410C",  # Layer 1: Raw Literature Input (Warm Copper)
        "#EA580C",  # Layer 2: Supervisor Triage (Burnt Orange)
        "#F97316",  # Layer 3: Consolidated Specialist (Tangerine)
        "#FB923C",  # Layer 4: Reflection Review (Peach Orange)
        "#FCD34D",  # Layer 5: Supervisor Network (Warm Amber Light)
        "#FFD700",  # Layer 6: Atomic Insight (Pure Gold Tip)
    ]

    lines = LOGO_ART_6_LAYER.strip("\n").split("\n")

    for idx, line in enumerate(lines):
        color = layer_colors[idx] if idx < len(layer_colors) else "#FFD700"

        if "S T R A T A S I F T" in line:
            styled_text = Text()
            parts = line.split("S T R A T A S I F T")
            styled_text.append(parts[0], style=color)
            styled_text.append("S T R A T A S I F T", style="bold #FFD700")
            console.print(styled_text)
        elif "━━━━━━━━━━━" in line:
            styled_text = Text()
            parts = line.split("━")
            styled_text.append(parts[0], style=color)
            styled_text.append("━" * 28, style="dim white")
            console.print(styled_text)
        else:
            console.print(Text(line), style=color)

    console.print()
