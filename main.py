"""CareerMind AI command-line chat."""
import asyncio
import os
import uuid

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_mcp_adapters.tools import load_mcp_tools
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agent import ask, build_graph, create_mcp_client

DEFAULT_MODEL = "groq:openai/gpt-oss-20b"


# force_terminal keeps the colours when run with "!python main.py" in Colab.
console = Console(force_terminal=True, width=100)


def show_welcome(tools) -> None:
    table = Table(title="Tools loaded from the MCP server", header_style="bold cyan")
    table.add_column("Tool", style="green", no_wrap=True)
    table.add_column("What it does")
    for tool in tools:
        table.add_row(tool.name, tool.description.strip().splitlines()[0])
    console.print(Panel("[bold]CareerMind AI[/bold]\nYour AI/ML career and research assistant",
                        border_style="magenta"))
    console.print(table)
    console.print("Commands: [cyan]/new[/] (clear memory), [cyan]/tools[/], [cyan]/exit[/]\n")


def show_tool(line: str) -> None:
    # Text() stops brackets in tool output being read as styling.
    short = " ".join(line.split())
    if len(short) > 150:
        short = short[:147] + "..."
    console.print(Text("  ⚙ " + short, style="dim yellow"))


def show_reply(reply: str) -> None:
    console.print(Panel(Markdown(reply), title="CareerMind AI", title_align="left",
                        border_style="green", padding=(1, 2)))


async def chat(model) -> None:
    client = create_mcp_client()
    # One MCP session stays open for the whole chat.
    async with client.session("careermind") as session:
        tools = await load_mcp_tools(session)
        graph = build_graph(model, tools)
        thread_id = str(uuid.uuid4())

        show_welcome(tools)
        while True:
            try:
                console.print("[bold cyan]You:[/] ", end="")
                text = input()
            except (EOFError, KeyboardInterrupt):
                break
            command = text.strip().lower()
            if command in {"/exit", "/quit"}:
                break
            if command == "/new":
                thread_id = str(uuid.uuid4())
                console.print("[magenta]Started a new conversation.[/]\n")
            elif command == "/tools":
                show_welcome(tools)
            else:
                show_reply(await ask(graph, text, thread_id, on_tool=show_tool))
        console.print("[magenta]Goodbye![/]")


def main() -> None:
    load_dotenv()
    name = os.getenv("MODEL", DEFAULT_MODEL)
    if name.startswith("groq:") and not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is missing. Copy .env.example to .env and add your key.")
    if not os.getenv("TAVILY_API_KEY"):
        print("Note: TAVILY_API_KEY is not set, so web search will not work.")
    try:
        model = init_chat_model(name, temperature=0.2, max_tokens=1800)
    except Exception as error:
        raise SystemExit(f"Could not set up the model '{name}': {error}")
    try:
        asyncio.run(chat(model))
    except KeyboardInterrupt:
        print("\nGoodbye!")
    except Exception as error:
        raise SystemExit(f"Sorry, the agent could not start or lost its MCP connection: {error}")


if __name__ == "__main__":
    main()
