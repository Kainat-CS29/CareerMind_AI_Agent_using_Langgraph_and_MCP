# CareerMind_AI_Agent_using_Langgraph_and_MCP

## CareerMind AI: AI/ML Career Intelligence Agent

Author: Kainat Bibi 

A LangGraph agent that researches AI/ML news, explains concepts, calculates,
checks dates, manages notes and analyses skill gaps. Its six tools are served
by a local MCP server.

## Files

| File | Purpose |
|---|---|
| `mcp_server.py` | MCP server: Tavily search, Wikipedia, calculator, date/time, notes, skill gap |
| `agent.py` | MCP client, LangGraph graph, memory, error handling |
| `main.py` | Command-line chat |
| `tests/test_agent.py` | Automated tests (no API keys needed) |

## Graph

```
START -> agent --(tool calls?)--> tools --> agent
              \--(no)-----------> END
```

| Requirement | Implementation |
|---|---|
| MCP integration | `create_mcp_client()`, stdio transport |
| Tool loading | `load_mcp_tools(session)` in `main.py` |
| Tool calling | `bind_tools` and `ToolNode` |
| Conditional edges | `should_continue()` with `add_conditional_edges` |
| Memory | `InMemorySaver`, one `thread_id` per conversation |
| Error handling | Input validation, tool error handler, model `try/except`, tool-loop limit |

## Setup

Python 3.10+ (tested on 3.12, Linux). Get keys from
https://console.groq.com/keys and https://app.tavily.com/

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows: copy .env.example .env
```

Put your keys in `.env`, then run:

```bash
python main.py
```

The MCP server starts automatically. Commands: `/tools`, `/new`, `/exit`.

## Google Colab

Run each block in its own cell.

```python
from google.colab import files
files.upload()   # choose CareerMind_AI_Agent.zip
```
```python
!unzip -o -q CareerMind_AI_Agent.zip
%cd CareerMind_AI_Agent
!pip install -q -r requirements.txt
```
```python
import os
from getpass import getpass
os.environ["GROQ_API_KEY"] = getpass("Groq key: ")
os.environ["TAVILY_API_KEY"] = getpass("Tavily key: ")
```
```python
!python main.py
```

## Try it

1. `Analyze my skills for a Generative AI Engineer role. I know Python, LLMs, RAG and Git.`
2. `Which of those gaps should I learn first?` (memory)
3. `Calculate (125 * 8) / 5 and tell me the time in Asia/Karachi.`
4. `Search the latest AI news, explain the main concept using Wikipedia, calculate the days left this month and save a summary to my notes.`
5. `What is 5 / 0?` (tool failure)
6. `???` (invalid input)

## Tests

```bash
pytest -v
```

Tests run the real graph and MCP server with a scripted stand-in for the model.
They do not call Groq, Tavily or Wikipedia.

## Limitations

- Conversation memory is cleared when the program exits. Notes are kept in `career_notes.json`.
- Skill templates are guidance, not live job requirements.
- Notes are for a single user.
- If a model is retired, change `MODEL` in `.env`.

## Web interface

Local: `python app.py`, then open http://127.0.0.1:7860

Google Colab (after installing and setting your API keys):

```python
os.environ["APP_PASSWORD"] = getpass("Choose a website password: ")
!python app.py --share
```

Open the `gradio.live` link and sign in with username `user` and your password.
The link works only while the cell is running. Everyone signed in shares the
same notes file and uses your API keys.

#Website_Link
https://careermind-ai.ai.studio

#Project in HuggingFace App

<img width="1920" height="1080" alt="Screenshot (106)" src="https://github.com/user-attachments/assets/54fde32d-c48f-4287-8be0-e82c9aa9da07" />
<img width="1920" height="1080" alt="Screenshot (107)" src="https://github.com/user-attachments/assets/0f47de6a-83da-463b-a0cd-8f80f23ccf9b" />

## 🎥 CareerMind AI Demo

<video src="assets/CareerMind_AI_Demo (2).mp4" controls width="100%"></video>

