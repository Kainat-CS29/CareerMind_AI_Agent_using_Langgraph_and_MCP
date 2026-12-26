"""MCP server with CareerMind AI's six tools (stdio transport)."""
import ast
import json
import operator
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import httpx
from mcp.server.fastmcp import FastMCP
from tavily import TavilyClient

mcp = FastMCP("careermind-tools", log_level="WARNING")


@mcp.tool()
def tavily_search_tool(query: str) -> str:
    """Search the live web for recent AI, machine learning, technology and career
    information. Returns summaries with source URLs."""
    if not query.strip():
        raise ValueError("Please provide a search query.")
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        raise ValueError("Web search is unavailable because TAVILY_API_KEY is not set.")
    try:
        data = TavilyClient(api_key=key).search(query, max_results=5, topic="news")
    except Exception as exc:
        raise ValueError(f"Web search failed ({type(exc).__name__}). Please try again later.")
    results = data.get("results", [])
    if not results:
        return "No search results were found."
    return "\n\n".join(
        f"{r.get('title', '')}\n{r.get('url', '')}\n{r.get('content', '')[:600]}" for r in results
    )


@mcp.tool()
def wikipedia_tool(topic: str) -> str:
    """Get background knowledge on an established concept from Wikipedia."""
    if not topic.strip():
        raise ValueError("Please provide a topic.")
    params = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": topic, "gsrlimit": 3, "prop": "extracts",
        "exintro": 1, "explaintext": 1,
    }
    try:
        response = httpx.get(
            "https://en.wikipedia.org/w/api.php", params=params, timeout=15,
            headers={"User-Agent": "CareerMindAI/1.0 (student project)"},
        )
        response.raise_for_status()
        pages = response.json().get("query", {}).get("pages", {})
    except (httpx.HTTPError, ValueError) as exc:
        raise ValueError(f"Wikipedia is unavailable ({type(exc).__name__}). Please try again later.")
    if not pages:
        return f"No Wikipedia article was found for '{topic}'."
    ordered = sorted(pages.values(), key=lambda page: page.get("index", 0))
    return "\n\n".join(f"{p['title']}: {p.get('extract', '')[:1500]}" for p in ordered)

_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

def _safe_calculate_node(node):
    if isinstance(node, ast.Expression):
        return _safe_calculate_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
        left = _safe_calculate_node(node.left)
        right = _safe_calculate_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent is too large (maximum absolute exponent: 100).")
        result = _BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(result, complex) or (isinstance(result, float) and abs(result) > 1e100):
            raise ValueError("Result is outside the supported numeric range.")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
        return _UNARY_OPERATORS[type(node.op)](_safe_calculate_node(node.operand))
    raise ValueError("Only numbers, parentheses and + - * / // % ** are allowed.")

@mcp.tool()
def calculator_tool(expression: str) -> str:
    """Calculate an arithmetic expression safely. Example: (30 - 21) * 4 + 2.
    Do not include variables, names or function calls."""
    try:
        if len(expression) > 200:
            raise ValueError("Expression is too long.")
        tree = ast.parse(expression, mode="eval")
        result = _safe_calculate_node(tree)
        return f"{expression} = {result}"
    except Exception as exc:
        raise ValueError(f"Calculation error: {exc}")

@mcp.tool()
def date_time_tool(timezone: str = "UTC") -> str:
    """Get the current date, time, weekday and ISO timestamp for a timezone.
    Use IANA timezone names such as Asia/Karachi, Europe/London or UTC."""
    try:
        now = datetime.now(ZoneInfo(timezone))
        return (
            f"Timezone: {timezone}\n"
            f"Date: {now:%Y-%m-%d}\n"
            f"Time: {now:%H:%M:%S %Z}\n"
            f"Day: {now:%A}\n"
            f"ISO timestamp: {now.isoformat()}"
        )
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"Unknown timezone: {timezone}. Use an IANA timezone such as Asia/Karachi.")

NOTES_FILE = Path(os.getenv("NOTES_FILE") or Path(__file__).with_name("career_notes.json"))

def _load_notes():
    if not NOTES_FILE.exists():
        return []
    try:
        data = json.loads(NOTES_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        raise ValueError("The notes file is damaged or unreadable. Nothing was changed.")
    if not isinstance(data, list):
        raise ValueError("The notes file has an unexpected format. Nothing was changed.")
    return data

def _write_notes(notes):
    NOTES_FILE.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")

@mcp.tool()
def notes_manager_tool(action: str, title: str = "", content: str = "", query: str = "") -> str:
    """Manage career research notes.
    action must be one of: save, list, search, delete.
    save requires title and content.
    search uses query to match note titles or content.
    delete uses title as the exact note title.
    list returns all saved notes."""
    action = action.strip().lower()
    notes = _load_notes()

    if action == "save":
        if not title.strip() or not content.strip():
            return "To save a note, provide both a non-empty title and content."
        note = {
            "title": title.strip(),
            "content": content.strip(),
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        notes.append(note)
        _write_notes(notes)
        return f"Saved note: {note['title']}"

    if action == "list":
        if not notes:
            return "No notes have been saved yet."
        return "\n\n".join(
            f"{i}. {n['title']} ({n.get('created_at', 'date unavailable')})\n{n['content']}"
            for i, n in enumerate(notes, 1)
        )

    if action == "search":
        term = query.strip().lower()
        if not term:
            return "Provide a search query."
        matches = [n for n in notes if term in n.get("title", "").lower()
                   or term in n.get("content", "").lower()]
        if not matches:
            return f"No notes matched: {query}"
        return "\n\n".join(f"{n['title']}\n{n['content']}" for n in matches)

    if action == "delete":
        if not title.strip():
            return "Provide the exact title of the note to delete."
        remaining = [n for n in notes if n.get("title", "").casefold() != title.strip().casefold()]
        deleted = len(notes) - len(remaining)
        if deleted:
            _write_notes(remaining)
            return f"Deleted {deleted} note(s) titled '{title}'."
        return f"No note found with exact title '{title}'."

    return "Invalid action. Choose save, list, search or delete."

ROLE_SKILLS = {
    "ai engineer": {
        "python", "machine learning", "deep learning", "llm", "rag",
        "prompt engineering", "apis", "git", "deployment"
    },
    "machine learning engineer": {
        "python", "sql", "statistics", "machine learning", "deep learning",
        "scikit-learn", "pytorch", "model evaluation", "deployment", "git"
    },
    "generative ai engineer": {
        "python", "llm", "prompt engineering", "rag", "vector databases",
        "embeddings", "langchain", "langgraph", "apis", "evaluation", "deployment"
    },
    "python backend developer": {
        "python", "sql", "fastapi", "rest apis", "testing", "git",
        "docker", "authentication", "deployment"
    },
}

# Common variants of skill names, so "LLMs" or "REST API" still match.
ALIASES = {
    "llms": "llm", "large language models": "llm", "api": "apis",
    "rest api": "rest apis", "vector database": "vector databases",
    "embedding": "embeddings", "sklearn": "scikit-learn",
}

@mcp.tool()
def career_skill_gap_tool(target_role: str, current_skills: str) -> str:
    """Analyze skills for an AI/ML or Python role.
    target_role examples: AI Engineer, Machine Learning Engineer,
    Generative AI Engineer, Python Backend Developer.
    current_skills: comma-separated skills the user already knows."""
    role = target_role.strip().lower()
    required = ROLE_SKILLS.get(role)
    if required is None:
        available = ", ".join(sorted(ROLE_SKILLS))
        return f"Role template not found. Available role templates: {available}"

    present = {s.strip().lower() for s in current_skills.split(",") if s.strip()}
    present = {ALIASES.get(s, s) for s in present}
    # "REST APIs" also counts as knowing "APIs".
    if "rest apis" in present:
        present.add("apis")
    matched = sorted(required & present)
    missing = sorted(required - present)
    coverage = round((len(matched) / len(required)) * 100)

    priorities = missing[:]
    return (
        f"Target role: {target_role}\n"
        f"Suggested skill coverage: {coverage}% ({len(matched)}/{len(required)})\n"
        f"Matched skills: {', '.join(matched) if matched else 'None listed'}\n"
        f"Skills to develop: {', '.join(missing) if missing else 'No gaps in this starter template'}\n"
        f"Suggested next learning priorities: {', '.join(priorities[:3]) if priorities else 'Build projects and prepare interviews'}\n"
        "Note: This is a guidance template. Validate skills against real job descriptions."
    )

if __name__ == "__main__":
    mcp.run(transport="stdio")
