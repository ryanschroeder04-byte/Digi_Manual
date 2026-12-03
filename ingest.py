"""Build the index from parser output: one JSON object per line.

Accepts {"text","page","section","doc"} or {"text","metadata":{"page_number","section","file_name"}}.
"""
import json
import sys

import numpy as np

import rag


def normalize(c: dict, i: int) -> dict:
    """Accept flat chunks or Docling-style chunks with a nested "metadata" dict."""
    m = c.get("metadata") or {}
    page = c.get("page", m.get("page_number"))
    if "text" not in c or page in (None, ""):
        sys.exit(f"Chunk {i} needs 'text' and a page ('page' or metadata.page_number).")
    try:
        page = int(page)
    except (TypeError, ValueError):
        pass  # keep labels such as "iv"
    return {"text": c["text"], "page": page,
            "section": c.get("section", m.get("section", "")),
            "doc": c.get("doc", m.get("file_name", "regulations"))}


def main(path: str) -> None:
    with open(path, encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f if line.strip()]
    if not chunks:
        sys.exit("No chunks found.")
    chunks = [normalize(c, i) for i, c in enumerate(chunks)]
    vectors = np.vstack([
        rag.embed([c["text"] for c in chunks[i:i + 32]], "search_document")
        for i in range(0, len(chunks), 32)])
    rag.INDEX.mkdir(parents=True, exist_ok=True)
    np.save(rag.INDEX / "vectors.npy", vectors)
    (rag.INDEX / "meta.json").write_text(
        json.dumps({"embed_model": rag.EMBED_MODEL, "chunks": chunks}))
    print(f"Indexed {len(chunks)} chunks into {rag.INDEX}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python ingest.py chunks.jsonl")
    main(sys.argv[1])
