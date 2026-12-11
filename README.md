# jrba-agent-urk23cs1211
# Kurinji Tiffin Service - AI support agent

A customer support agent in plain Python. It answers questions about orders, delivery and policies
from real data, pays small refunds by the rules, and passes anything risky to a human supervisor.
It uses no framework, no API key and no internet.

## How to run it

You need Python 3.10-3.13. Run every command from this folder.

```
python -m venv .venv
.venv\Scripts\activate          (Windows)      or   source .venv/bin/activate   (Mac/Linux)
pip install -r requirements.txt
python -m pytest
```

## Commands

| Command | What it does |
|---|---|
| `python rag.py "refund for late delivery"` | Searches the policy documents and prints the 3 best paragraphs |
| `python agent.py --customer C106 "Where is my order KTS1013?" "It came very late. I want a refund."` | Talks to the agent; each question is one turn. The trace is saved in `out/trace.jsonl` |
| `python evals.py` | Plays the 12 test conversations and prints a scorecard. The report is saved in `out/eval_report.json` |

Options:

- `--no-guardrails` (agent.py, evals.py) switches the safety checks off, to see the attacks work.
- `--ollama qwen2.5:3b` (agent.py) uses a real model on your own laptop instead of the offline rule-based one.
- `python evals.py data/my_eval_cases.json` runs my own cases. M03 fails on purpose: it shows a real weakness.

## How it works

```
question -> check_input -> model -> check_tool_call -> tool -> clean_tool_result -> model -> answer
            (guardrail)             (guardrail G1-G5)          (guardrail)
```

| File | Job |
|---|---|
| `rag.py` | BM25 search over `docs/` |
| `tools.py` | The 6 tools, their schemas, and the check of every call |
| `agent.py` | The agent loop, memory, step limit, loop detection and trace |
| `guardrails.py` | Input, document and tool-call checks |
| `evals.py` | Scores the agent on test conversations |
| `agent_utils.py` | Helper functions from the previous developer (see `BUGS.md`) |
| `llm.py`, `data/`, `docs/` | Starter pack. Only `data/my_eval_cases.json` is mine |
