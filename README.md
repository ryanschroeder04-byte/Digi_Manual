# Digi-Manual CLI

    ask.py --(MCP, stdio)--> server.py: search_regulations --> index/
      |  score below threshold -> refuse
      +--> Ollama chat (no tools) -> citation check -> terminal

## Setup
    python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    ollama pull qwen2.5:3b
    ollama pull nomic-embed-text

## Run
    python ingest.py chunks.jsonl
    python ask.py "your question"
    python ask.py                 # interactive

chunks.jsonl, one object per line:
    {"text": "...", "page": 12, "section": "Chapter 2 > Section 3", "doc": "Chapter 2"}

## Settings
Environment: DM_CHAT_MODEL, DM_EMBED_MODEL, DM_INDEX, OLLAMA_URL.
Flags: --top-k, --threshold, --num-ctx.

The default threshold (0.5) is a placeholder. Run answerable and out-of-scope
questions from your evaluation set, compare top scores, and pick the cutoff.

## Limits
- Retrieval is guaranteed only through ask.py. Another MCP host that connects to
  server.py lets its model decide whether to call the tool.
- The citation check confirms cited passage numbers exist, not that they support
  the claim.
