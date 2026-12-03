"""Command-line client. Retrieval runs in code, before the model, every time."""
import argparse
import asyncio
import os
import re
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters

import rag

REFUSAL = "Not found in the provided documents."
SYSTEM = f"""You answer questions about Wyoming Game & Fish regulations.
Use only the numbered passages. Cite each claim with its passage number, like [1].
If the passages do not answer the question, reply exactly: {REFUSAL}"""


def check_citations(answer: str, n: int) -> str | None:
    # Accept [1], [1, 2], [1][2], [Passage 1], [Passages 1 and 2].
    groups = re.findall(r"\[(?:passages?\s*)?(\d+(?:\s*(?:,|and|&|-)\s*\d+)*)\]", answer, re.I)
    cited = {int(x) for g in groups for x in re.findall(r"\d+", g)}
    if not cited:
        return "answer has no citations"
    bad = sorted(c for c in cited if not 1 <= c <= n)
    return f"answer cites passages that do not exist: {bad}" if bad else None


def show_sources(passages: list[dict]) -> None:
    for n, p in enumerate(passages, 1):
        print(f"  [{n}] {p['doc']} p.{p['page']} {p['section']} (score {p['score']:.3f})")


async def answer(client: Client, question: str, args) -> None:
    # 1. Always retrieve. The model has no say in this.
    result = await client.call_tool(
        "search_regulations", {"query": question, "top_k": args.top_k})
    if result.is_error:
        print("Retrieval failed:", result.content[0].text, file=sys.stderr)
        return
    passages = result.structured_content["passages"]

    # 2. Code, not the model, decides whether to refuse.
    if not passages or passages[0]["score"] < args.threshold:
        print(f"\n{REFUSAL}\nClosest passages:")
        show_sources(passages)
        return

    # 3. Generate from the retrieved passages. No tools are offered.
    context = "\n\n".join(
        f"[{n}] (page {p['page']}, {p['section']})\n{p['text']}"
        for n, p in enumerate(passages, 1))
    reply = await asyncio.to_thread(rag.ollama, "/api/chat", {
        "model": rag.CHAT_MODEL, "stream": False,
        "options": {"temperature": 0, "num_ctx": args.num_ctx},
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Passages:\n{context}\n\nQuestion: {question}"}]})
    text = reply["message"]["content"].strip()
    if args.debug:
        print(f"\n--- raw model output ---\n{text}\n--- end ---")

    # 4. Check citations before showing the answer.
    problem = None if text == REFUSAL else check_citations(text, len(passages))
    if problem:
        print(f"\nAnswer withheld: {problem}.\nRead these passages directly:")
    else:
        print(f"\n{text}\nSources:")
    show_sources(passages)


async def main() -> None:
    ap = argparse.ArgumentParser(description="Ask the Digi-Manual a question.")
    ap.add_argument("question", nargs="*", help="omit for an interactive prompt")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--threshold", type=float, default=0.5, help="calibrate this")
    ap.add_argument("--debug", action="store_true", help="print the raw model output")
    ap.add_argument("--num-ctx", type=int, default=8192)
    args = ap.parse_args()
    server = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("server.py"))],
        env=dict(os.environ))
    async with Client(server) as client:
        if args.question:
            await answer(client, " ".join(args.question), args)
            return
        while True:
            try:
                q = input("\n> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if q in {"exit", "quit"}:
                break
            if q:
                await answer(client, q, args)


if __name__ == "__main__":
    asyncio.run(main())
