"""CareerMind AI web interface. Run: python app.py  (add --share for a public link)."""
import asyncio
import os
import sys
import uuid

import gradio as gr
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

from agent import ask, build_graph, create_mcp_client
from main import DEFAULT_MODEL

EXAMPLES = [
    "Analyze my skills for a Generative AI Engineer role. I know Python, LLMs, RAG and Git.",
    "Search the latest AI news and explain the main concept using Wikipedia.",
    "Calculate (125 * 8) / 5 and tell me the time in Asia/Karachi.",
    "List my saved career notes.",
]


def create_app(graph) -> gr.Blocks:
    async def respond(message, history, thread_id):
        # An empty chat (first visit or cleared) starts a new memory thread.
        if not history or not thread_id:
            thread_id = str(uuid.uuid4())
        steps = []
        reply = await ask(graph, message, thread_id, on_tool=steps.append)
        used = [s.removeprefix("calling ").split("(")[0] for s in steps if s.startswith("calling ")]
        if used:
            reply += "\n\n---\n*Tools used: " + ", ".join(dict.fromkeys(used)) + "*"
        return reply, thread_id

    with gr.Blocks(title="CareerMind AI") as app:
        gr.Markdown("# 🎯 CareerMind AI\nYour AI/ML career and research assistant")
        thread = gr.State("")
        gr.ChatInterface(
            respond,
            additional_inputs=[thread],
            additional_outputs=[thread],
        )
        gr.Markdown("**Try asking:**\n" + "\n".join(f"- {example}" for example in EXAMPLES))
    return app


async def load_app(model) -> gr.Blocks:
    tools = await create_mcp_client().get_tools()  # loaded from the MCP server
    return create_app(build_graph(model, tools))


def main() -> None:
    load_dotenv()
    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("GROQ_API_KEY is missing. Add it to .env or the environment.")
    model = init_chat_model(os.getenv("MODEL", DEFAULT_MODEL), temperature=0.2, max_tokens=1800)
    password = os.getenv("APP_PASSWORD")
    share = "--share" in sys.argv
    if share and not password:
        raise SystemExit("Set APP_PASSWORD before sharing, so strangers cannot use your API keys.")
    asyncio.run(load_app(model)).launch(
        share=share, auth=("user", password) if password else None
    )


if __name__ == "__main__":
    main()
