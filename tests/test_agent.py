"""Runs the real graph and real MCP server; only the LLM is replaced by a script."""
import asyncio

import pytest

from langchain_core.messages import AIMessage, ToolMessage
from langchain_mcp_adapters.tools import load_mcp_tools

from agent import MAX_TOOL_ROUNDS, ask, build_graph, create_mcp_client


class ScriptedModel:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.seen = []

    def bind_tools(self, tools):
        return self

    async def ainvoke(self, messages):
        self.seen.append(list(messages))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def call(name, args, call_id="c1"):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": call_id}])


ALL_TOOLS = {
    "tavily_search_tool", "wikipedia_tool", "calculator_tool",
    "date_time_tool", "notes_manager_tool", "career_skill_gap_tool",
}


@pytest.fixture(autouse=True)
def isolated_environment(tmp_path, monkeypatch):
    """Keep tests away from real notes and real web search."""
    monkeypatch.setenv("NOTES_FILE", str(tmp_path / "notes.json"))
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def run_tool(name, args):
    model = ScriptedModel(call(name, args), AIMessage("done"))
    assert run(model, "please do it") == ["done"]
    return tool_texts(model)[0]


def run(model, *questions):
    async def scenario():
        async with create_mcp_client().session("careermind") as session:
            graph = build_graph(model, await load_mcp_tools(session))
            return [await ask(graph, q, "test") for q in questions]

    return asyncio.run(scenario())


def tool_texts(model):
    return [str(m.text) for m in model.seen[-1] if isinstance(m, ToolMessage)]


def test_tools_load_from_mcp():
    async def names():
        async with create_mcp_client().session("careermind") as session:
            return {t.name for t in await load_mcp_tools(session)}

    assert asyncio.run(names()) == ALL_TOOLS


def test_tool_call_then_finish():
    model = ScriptedModel(call("calculator_tool", {"expression": "25*4"}), AIMessage("It is 100."))
    assert run(model, "What is 25 times 4?") == ["It is 100."]
    assert tool_texts(model) == ["25*4 = 100"]


def test_no_tool_needed():
    model = ScriptedModel(AIMessage("Hello!"))
    assert run(model, "Hi") == ["Hello!"]
    assert len(model.seen) == 1


def test_memory_keeps_previous_turns():
    model = ScriptedModel(AIMessage("Nice to meet you."), AIMessage("Ali."))
    run(model, "My name is Ali", "What is my name?")
    assert any("My name is Ali" in str(m.text) for m in model.seen[-1])


def test_tool_failure_is_reported_politely():
    model = ScriptedModel(call("calculator_tool", {"expression": "1/0"}), AIMessage("Can't divide by zero."))
    assert run(model, "1 divided by 0") == ["Can't divide by zero."]
    assert "division by zero" in tool_texts(model)[0]


def test_bad_tool_arguments_do_not_crash():
    model = ScriptedModel(call("calculator_tool", {"wrong": 1}), AIMessage("Please give an expression."))
    assert run(model, "calculate") == ["Please give an expression."]


def test_invalid_input_never_reaches_model():
    model = ScriptedModel()
    replies = run(model, "   ", "???", "x" * 5000)
    assert model.seen == [] and all(replies)


def test_model_failure_then_recovery():
    model = ScriptedModel(RuntimeError("offline"), AIMessage("Back again."))
    first, second = run(model, "Hi", "Hi again")
    assert first.startswith("Sorry") and second == "Back again."


def test_tool_loop_is_limited():
    calls = [call("calculator_tool", {"expression": "1+1"}, f"c{i}") for i in range(MAX_TOOL_ROUNDS + 1)]
    assert "tool limit" in run(ScriptedModel(*calls), "loop")[0]


def test_notes_save_and_search():
    saved = run_tool("notes_manager_tool", {"action": "save", "title": "RAG", "content": "Retrieval."})
    assert "Saved note: RAG" in saved
    assert "Retrieval." in run_tool("notes_manager_tool", {"action": "search", "query": "rag"})


def test_damaged_notes_file_is_not_overwritten(tmp_path):
    path = tmp_path / "notes.json"
    path.write_text("{broken")
    reply = run_tool("notes_manager_tool", {"action": "save", "title": "a", "content": "b"})
    assert "damaged" in reply and path.read_text() == "{broken"


def test_skill_aliases():
    reply = run_tool(
        "career_skill_gap_tool",
        {"target_role": "AI Engineer", "current_skills": "Python, LLMs, REST API"},
    )
    assert "3/9" in reply


def test_date_tool_and_bad_timezone():
    assert "Asia/Karachi" in run_tool("date_time_tool", {"timezone": "Asia/Karachi"})
    assert "Unknown timezone" in run_tool("date_time_tool", {"timezone": "Mars/Base"})


def test_missing_search_key_is_explained():
    assert "TAVILY_API_KEY" in run_tool("tavily_search_tool", {"query": "AI news"})
