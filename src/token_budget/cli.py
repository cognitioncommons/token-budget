"""
Command-line interface for token-budget.
"""

import sys
import json
from pathlib import Path
from typing import Optional

import click
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from .tokenizers import count_tokens, count_conversation_tokens, count_file_tokens
from .pricing import MODELS, PROVIDERS, get_price, estimate_cost, list_models

console = Console()


def format_cost(cost: float) -> str:
    """Format cost for display."""
    if cost < 0.01:
        return f"${cost:.6f}"
    elif cost < 1.0:
        return f"${cost:.4f}"
    else:
        return f"${cost:.2f}"


def format_tokens(count: int) -> str:
    """Format token count for display."""
    if count >= 1_000_000:
        return f"{count / 1_000_000:.2f}M"
    elif count >= 1_000:
        return f"{count / 1_000:.1f}K"
    return str(count)


@click.group()
def main():
    """
    Calculate and compare token costs across LLM providers.

    Examples:

        token-budget count "What is the meaning of life?"

        token-budget count --file document.txt --model gpt-4o

        token-budget count --provider openai --provider anthropic "Hello world"

        echo "Hello" | token-budget count -

        token-budget models

        token-budget models --provider anthropic
    """
    pass


@main.command()
@click.argument("text", required=False, default=None)
@click.option("--model", "-m", default="gpt-4o", help="Model to use for counting/pricing")
@click.option("--provider", "-p", multiple=True, help="Providers to compare (can specify multiple)")
@click.option("--file", "-f", "filepath", type=click.Path(exists=True), help="Read text from file")
@click.option("--output-tokens", "-o", default=0, type=int, help="Expected output tokens")
@click.option("--json-output", is_flag=True, help="Output as JSON")
def count(
    text: Optional[str],
    model: str,
    provider: tuple[str, ...],
    filepath: Optional[str],
    output_tokens: int,
    json_output: bool,
):
    """
    Count tokens and estimate costs for text.

    Examples:

        token-budget count "Hello world"

        token-budget count --file document.txt

        token-budget count --provider openai --provider anthropic "Hello"

        echo "Hello" | token-budget count -
    """
    # Get text from various sources
    if filepath:
        input_tokens = count_file_tokens(filepath, model)
        source = f"file: {filepath}"
    elif text == "-":
        # Read from stdin
        text = sys.stdin.read()
        input_tokens = count_tokens(text, model)
        source = "stdin"
    elif text:
        input_tokens = count_tokens(text, model)
        source = "argument"
    else:
        console.print("[red]Error:[/red] No text provided. Use --file or provide text as argument.")
        return

    # Determine which models to compare
    if provider:
        models_to_compare = []
        for p in provider:
            models_to_compare.extend(PROVIDERS.get(p.lower(), []))
        if not models_to_compare:
            models_to_compare = [model]
    else:
        models_to_compare = [model]

    # Calculate costs
    results = []
    for m in models_to_compare:
        pricing = get_price(m)
        if pricing:
            # Re-count tokens for this specific model
            if filepath:
                tokens = count_file_tokens(filepath, m)
            elif text:
                tokens = count_tokens(text, m)
            else:
                tokens = input_tokens

            cost = pricing.cost_for_tokens(tokens, output_tokens)
            results.append({
                "model": m,
                "provider": pricing.provider,
                "input_tokens": tokens,
                "output_tokens": output_tokens,
                "total_tokens": tokens + output_tokens,
                "cost": cost,
                "context_window": pricing.context_window,
                "input_price_per_million": pricing.input_per_million,
                "output_price_per_million": pricing.output_per_million,
            })

    if json_output:
        click.echo(json.dumps(results, indent=2))
        return

    # Display results
    if len(results) == 1:
        r = results[0]
        console.print(Panel(
            f"[bold]{r['model']}[/bold] ({r['provider']})\n\n"
            f"Input tokens:  [cyan]{format_tokens(r['input_tokens'])}[/cyan]\n"
            f"Output tokens: [cyan]{format_tokens(r['output_tokens'])}[/cyan]\n"
            f"Total tokens:  [cyan]{format_tokens(r['total_tokens'])}[/cyan]\n\n"
            f"Estimated cost: [green bold]{format_cost(r['cost'])}[/green bold]\n"
            f"Context window: {format_tokens(r['context_window'])}",
            title="Token Budget",
            border_style="blue",
        ))
    else:
        table = Table(title="Token Budget Comparison")
        table.add_column("Model", style="cyan")
        table.add_column("Provider", style="dim")
        table.add_column("Tokens", justify="right")
        table.add_column("Cost", justify="right", style="green")
        table.add_column("$/M Input", justify="right", style="dim")
        table.add_column("$/M Output", justify="right", style="dim")

        # Sort by cost
        results.sort(key=lambda x: x["cost"])

        for r in results:
            table.add_row(
                r["model"],
                r["provider"],
                format_tokens(r["total_tokens"]),
                format_cost(r["cost"]),
                f"${r['input_price_per_million']:.2f}",
                f"${r['output_price_per_million']:.2f}",
            )

        console.print(table)

    # Show context window warning if close to limit
    for r in results:
        usage_pct = (r["total_tokens"] / r["context_window"]) * 100
        if usage_pct > 80:
            console.print(
                f"\n[yellow]Warning:[/yellow] {r['model']} is at "
                f"[bold]{usage_pct:.1f}%[/bold] of context window"
            )


@main.command()
@click.option("--provider", "-p", help="Filter by provider")
def models(provider: Optional[str]):
    """List available models and their pricing."""
    table = Table(title="Available Models")
    table.add_column("Model", style="cyan")
    table.add_column("Provider", style="dim")
    table.add_column("$/M Input", justify="right", style="green")
    table.add_column("$/M Output", justify="right", style="green")
    table.add_column("Context", justify="right")

    models_list = list_models(provider)

    for model_name in sorted(models_list):
        pricing = get_price(model_name)
        if pricing:
            table.add_row(
                model_name,
                pricing.provider,
                f"${pricing.input_per_million:.2f}",
                f"${pricing.output_per_million:.2f}",
                format_tokens(pricing.context_window),
            )

    console.print(table)


@main.command()
def providers():
    """List available providers."""
    table = Table(title="Available Providers")
    table.add_column("Provider", style="cyan")
    table.add_column("Models", style="dim")

    for provider_name, model_list in sorted(PROVIDERS.items()):
        table.add_row(provider_name, ", ".join(model_list[:3]) + ("..." if len(model_list) > 3 else ""))

    console.print(table)


@main.command()
@click.argument("filepath", type=click.Path(exists=True))
@click.option("--model", "-m", default="gpt-4o", help="Model to use")
def conversation(filepath: str, model: str):
    """Analyze a conversation JSON file."""
    with open(filepath, "r") as f:
        messages = json.load(f)

    if not isinstance(messages, list):
        console.print("[red]Error:[/red] File must contain a list of messages")
        return

    input_tokens, output_tokens = count_conversation_tokens(messages, model)
    total_tokens = input_tokens + output_tokens

    pricing = get_price(model)
    if pricing:
        cost = pricing.cost_for_tokens(input_tokens, output_tokens)
    else:
        cost = 0

    table = Table(title=f"Conversation Analysis: {filepath}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")

    table.add_row("Messages", str(len(messages)))
    table.add_row("Input tokens", format_tokens(input_tokens))
    table.add_row("Output tokens", format_tokens(output_tokens))
    table.add_row("Total tokens", format_tokens(total_tokens))
    table.add_row("Estimated cost", format_cost(cost))

    if pricing:
        usage_pct = (total_tokens / pricing.context_window) * 100
        table.add_row("Context usage", f"{usage_pct:.1f}%")

    console.print(table)

    # Breakdown by role
    role_tokens: dict[str, int] = {}
    for msg in messages:
        role = msg.get("role", "unknown")
        content = msg.get("content", "")
        if isinstance(content, str):
            tokens = count_tokens(content, model)
            role_tokens[role] = role_tokens.get(role, 0) + tokens

    if role_tokens:
        breakdown = Table(title="Tokens by Role")
        breakdown.add_column("Role", style="cyan")
        breakdown.add_column("Tokens", justify="right")
        breakdown.add_column("Percentage", justify="right")

        for role, tokens in sorted(role_tokens.items(), key=lambda x: -x[1]):
            pct = (tokens / total_tokens) * 100 if total_tokens > 0 else 0
            breakdown.add_row(role, format_tokens(tokens), f"{pct:.1f}%")

        console.print(breakdown)


if __name__ == "__main__":
    main()
