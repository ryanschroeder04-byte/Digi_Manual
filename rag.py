"""Shared config, Ollama calls, and the vector index."""
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

OLLAMA = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.environ.get("DM_CHAT_MODEL", "qwen2.5:3b")
EMBED_MODEL = os.environ.get("DM_EMBED_MODEL", "nomic-embed-text")
INDEX = Path(os.environ.get("DM_INDEX", Path(__file__).parent / "index"))
# Ignore system proxy settings: traffic stays on this machine.
_http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def ollama(path: str, payload: dict) -> dict:
    req = urllib.request.Request(
        OLLAMA + path, json.dumps(payload).encode(),
        {"Content-Type": "application/json"})
    with _http.open(req, timeout=600) as r:
        return json.load(r)


def embed(texts: list[str], kind: str) -> np.ndarray:
    """kind is 'search_document' or 'search_query' (prefixes nomic expects)."""
    if "nomic" in EMBED_MODEL:
        texts = [f"{kind}: {t}" for t in texts]
    out = ollama("/api/embed", {"model": EMBED_MODEL, "input": texts})
    v = np.array(out["embeddings"], dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def load_index() -> tuple[list[dict], np.ndarray]:
    meta = json.loads((INDEX / "meta.json").read_text())
    if meta["embed_model"] != EMBED_MODEL:
        raise RuntimeError(
            f"Index built with {meta['embed_model']}, not {EMBED_MODEL}; re-run ingest.py")
    return meta["chunks"], np.load(INDEX / "vectors.npy")
