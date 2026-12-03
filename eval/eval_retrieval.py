"""Score retrieval against an eval set and suggest a refusal threshold.

Run from the digimanual folder (Ollama running, index built):
    python eval/eval_retrieval.py                                  # Ryan's set (eval/ryan_eval.tsv)
    python eval/eval_retrieval.py --questions eval/ryan_eval.tsv eval/questions.jsonl
    python eval/eval_retrieval.py --top-k 5 --refuse-cost 0.5
    python eval/eval_retrieval.py --mode hybrid                    # BM25 + dense, via hybrid.search

--mode dense (the default) is the original cosine ranking. --mode hybrid or
keyword ranks with hybrid.search instead; scoring is the same. Each mode
writes its own file: results.json, results_hybrid.json, results_keyword.json.

Inputs (one or more files, mixed formats are fine):
  * .tsv with columns id, category, difficulty, query, expected_answer,
    expected_pages, expected_quote_1, expected_quote_2, notes.
    expected_pages is "4" or "8;4" (any listed page counts), or NONE for a
    question that should be refused. expected_quote_2 may hold several
    alternatives separated by " | ".
  * .jsonl with id, question, expected_pages (list, empty = refuse), evidence.

What it reports for answerable questions:
  * page hit@k:   any expected page among the pages of the top-k chunks
  * quote hit@k:  any top-k chunk contains an expected quote. This still
                  scores correctly when the index puts a passage on a
                  different page than the PDF does.
  * all-pages@k / all-quotes@k for questions that need several passages
  * hit@1 and MRR, broken down by category and difficulty, plus every miss
For the refusal threshold it compares the top-1 cosine score of answerable
questions with should-refuse ones and suggests the cutoff with the fewest
errors (ask.py refuses when top-1 < --threshold). In hybrid/keyword mode the
score is the best dense cosine among the top-k passages, which is what
ask_hybrid.py tests against --threshold (with --bm25-min off, its default).

A lint step first checks each expected quote against the index text, so a
page-label disagreement or an extraction gap is reported as such instead of
looking like a retrieval miss.

It uses the same index and embedding code as server.py (rag.load_index and
rag.embed), so scores match what ask.py compares against --threshold.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rag  # noqa: E402

_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.translate(_QUOTES)).strip().lower()


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", norm(s))


def contains(chunk_norm: str, chunk_toks: list[str], quote: str) -> bool:
    """Exact match after normalising quotes/whitespace/case. Failing that, the
    quote's words appear in order within a short window of the chunk, which
    tolerates table pipes, hyphenation and extra cells between words."""
    q = norm(quote)
    if q in chunk_norm:
        return True
    qt = tokens(quote)
    if not qt:
        return False
    window = 2 * len(qt) + 2
    for start in (i for i, t in enumerate(chunk_toks) if t == qt[0]):
        j = 1
        for t in chunk_toks[start + 1:start + window]:
            if j < len(qt) and t == qt[j]:
                j += 1
        if j == len(qt):
            return True
    return False


def page_key(p) -> str:
    return str(p).strip()


def load_tsv(path: Path) -> list[dict]:
    out = []
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            pages_raw = (r.get("expected_pages") or "").strip()
            pages = [] if pages_raw.upper() in ("NONE", "") else \
                list(dict.fromkeys(p.strip() for p in pages_raw.split(";") if p.strip()))
            quotes = [q.strip() for q in [r.get("expected_quote_1") or ""] +
                      (r.get("expected_quote_2") or "").split(" | ") if q.strip()]
            out.append({"id": r["id"], "question": r["query"], "category": r.get("category", ""),
                        "difficulty": r.get("difficulty", ""), "expected_pages": pages,
                        "quotes": quotes, "note": r.get("notes", "")})
    return out


def load_jsonl(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        q = json.loads(line)
        out.append({"id": q["id"], "question": q["question"],
                    "category": q.get("kind", ""), "difficulty": "",
                    "expected_pages": [page_key(p) for p in q.get("expected_pages", [])],
                    "quotes": [q["evidence"]] if q.get("evidence") else [],
                    "note": q.get("note", "")})
    return out


def load_questions(paths: list[Path]) -> list[dict]:
    qs = []
    for p in paths:
        qs += load_tsv(p) if p.suffix.lower() in (".tsv", ".txt") else load_jsonl(p)
    ids = [q["id"] for q in qs]
    dup = {i for i in ids if ids.count(i) > 1}
    if dup:
        sys.exit(f"Duplicate question ids: {sorted(dup)}")
    return qs


def locate_quotes(questions: list[dict], chunks: list[dict]) -> tuple[list[str], list[str]]:
    """Attach to each question the chunk indices holding each quote, and
    return (page disagreements, quotes not found anywhere)."""
    normed = [(norm(c["text"]), tokens(c["text"])) for c in chunks]
    moved, missing = [], []
    for q in questions:
        q["quote_chunks"] = []
        for quote in q["quotes"]:
            idx = {i for i, (cn, ct) in enumerate(normed) if contains(cn, ct, quote)}
            q["quote_chunks"].append(idx)
            pages = sorted({page_key(chunks[i]["page"]) for i in idx}, key=lambda p: (len(p), p))
            short = quote if len(quote) <= 60 else quote[:57] + "..."
            if not idx:
                missing.append(f"{q['id']}: not in index text: {short!r}")
            elif not set(pages) & set(q["expected_pages"]):
                moved.append(f"{q['id']}: index has it on p.{','.join(pages)}, "
                             f"expected p.{';'.join(q['expected_pages'])}: {short!r}")
    return moved, missing


def suggest_threshold(pos: np.ndarray, neg: np.ndarray, refuse_cost: float) -> dict:
    """Sweep cutoffs between observed scores. A question is answered when
    top1 >= t. Errors: answerable questions refused (false refusals) and
    should-refuse questions answered (false answers). refuse_cost weights a
    false refusal relative to a false answer (default 1 = equal)."""
    scores = np.sort(np.concatenate([pos, neg]))
    cands = np.unique(np.concatenate([[scores[0] - 1e-3],
                                      (scores[:-1] + scores[1:]) / 2,
                                      [scores[-1] + 1e-3]]))
    rows = []
    for t in cands:
        fr = int((pos < t).sum())
        fa = int((neg >= t).sum())
        rows.append((refuse_cost * fr + fa, fr, fa, float(t)))
    best_cost = min(r[0] for r in rows)
    tied = [r for r in rows if r[0] == best_cost]
    _, fr, fa, t = tied[len(tied) // 2]
    # When the groups separate cleanly, any cutoff in the gap is equally good.
    gap = [round(float(neg.max()), 4), round(float(pos.min()), 4)] if neg.max() < pos.min() else None
    return {"threshold": round(t, 4), "false_refusals": fr, "false_answers": fa, "gap": gap}


def pct(n: int, d: int) -> str:
    return f"{n}/{d} = {n / d:.0%}" if d else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--questions", type=Path, nargs="+", default=[HERE / "ryan_eval.tsv"])
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--refuse-cost", type=float, default=1.0,
                    help="cost of refusing an answerable question relative to answering an "
                         "unanswerable one (e.g. 0.5 = prefer refusing when unsure)")
    ap.add_argument("--mode", choices=["dense", "hybrid", "keyword"], default="dense",
                    help="dense = cosine only (original); hybrid/keyword = hybrid.search")
    ap.add_argument("--out", type=Path, default=None,
                    help="default eval/results.json (dense) or eval/results_<mode>.json")
    args = ap.parse_args()
    if args.out is None:
        args.out = HERE / ("results.json" if args.mode == "dense" else f"results_{args.mode}.json")

    questions = load_questions(args.questions)
    chunks, vectors = rag.load_index()
    moved, missing = locate_quotes(questions, chunks)
    if moved or missing:
        print("Test set vs. index (page hits for these may be unfair; quote hits still work "
              "where the quote was found):")
        for m in moved:
            print("  page differs  " + m)
        for m in missing:
            print("  not found     " + m)
        print()

    k = args.top_k
    if args.mode == "dense":
        qv = np.vstack([rag.embed([q["question"] for q in questions[i:i + 32]], "search_query")
                        for i in range(0, len(questions), 32)])
        sims = qv @ vectors.T  # vectors are unit length, so this is cosine
        orders = [[int(i) for i in s.argsort()[::-1][:k]] for s in sims]
    else:
        import hybrid  # only needed here
        pos_of = {c["text"]: i for i, c in enumerate(chunks)}  # chunk texts are unique
        sims = np.zeros((len(questions), len(chunks)), dtype=np.float32)
        orders = []
        for n, q in enumerate(questions):
            hits = hybrid.search(q["question"], top_k=k, mode=args.mode)
            order = [pos_of[h["text"]] for h in hits]
            sims[n, order] = [h["score"] for h in hits]  # dense cosine of each hit
            orders.append(order)

    results = []
    for q, s, order in zip(questions, sims, orders):
        pages = [page_key(chunks[i]["page"]) for i in order]
        want = set(q["expected_pages"])
        page_rank = next((r for r, p in enumerate(pages, 1) if p in want), None)
        quote_sets = [qc for qc in q["quote_chunks"] if qc]  # quotes the index actually has
        quote_rank = next((r for r, i in enumerate(order, 1)
                           if any(i in qc for qc in quote_sets)), None)
        results.append({
            "id": q["id"], "question": q["question"], "category": q["category"],
            "difficulty": q["difficulty"], "answerable": bool(want),
            "expected_pages": q["expected_pages"], "top_pages": pages,
            "top_scores": [round(float(s[i]), 4) for i in order],
            "top1": round(float(s[order[0]]), 4),
            # What the refusal check compares with --threshold. For dense this
            # equals top1; for hybrid it is ask_hybrid.py's best dense in top k.
            "refuse_score": round(float(max(s[i] for i in order)), 4),
            "page_rank": page_rank,
            "all_pages": want <= set(pages) if want else None,
            "multi_page": len(want) > 1,
            "quote_checkable": bool(quote_sets),
            "quote_rank": quote_rank if quote_sets else None,
            "all_quotes": all(any(i in qc for i in order) for qc in quote_sets) if quote_sets else None,
            "multi_quote": len(quote_sets) > 1,
            "hit": page_rank is not None or quote_rank is not None})

    ans = [r for r in results if r["answerable"]]
    ref = [r for r in results if not r["answerable"]]

    print(f"Retrieval ({args.mode}): {len(ans)} answerable questions, top {k}")
    if ans:
        n = len(ans)
        qc = [r for r in ans if r["quote_checkable"]]
        mp = [r for r in ans if r["multi_page"]]
        mq = [r for r in ans if r["multi_quote"]]
        print(f"  page hit@{k}:   {pct(sum(r['page_rank'] is not None for r in ans), n)}")
        print(f"  quote hit@{k}:  {pct(sum(r['quote_rank'] is not None for r in qc), len(qc))}"
              f"  (questions whose quote is in the index)")
        print(f"  either@{k}:     {pct(sum(r['hit'] for r in ans), n)}")
        print(f"  page hit@1:    {pct(sum(r['page_rank'] == 1 for r in ans), n)}")
        print(f"  page MRR@{k}:   {sum(1 / r['page_rank'] for r in ans if r['page_rank']) / n:.3f}")
        if mp:
            print(f"  all pages@{k}:  {pct(sum(r['all_pages'] for r in mp), len(mp))}"
                  f"  (questions listing 2+ different pages)")
        if mq:
            print(f"  all quotes@{k}: {pct(sum(r['all_quotes'] for r in mq), len(mq))}"
                  f"  (questions with 2+ quotes found in the index)")
        for field in ("category", "difficulty"):
            groups: dict[str, list] = {}
            for r in ans:
                groups.setdefault(r[field] or "-", []).append(r["hit"])
            print(f"  either@{k} by {field}: " +
                  ", ".join(f"{g} {sum(v)}/{len(v)}" for g, v in sorted(groups.items())))
        misses = [r for r in ans if not r["hit"]]
        if misses:
            print(f"  misses (neither an expected page nor an expected quote in top {k}):")
            for r in misses:
                print(f"    {r['id']} [{r['category']}] want p.{';'.join(r['expected_pages'])} "
                      f"got p.{','.join(r['top_pages'])}  {r['question'][:70]}")

    score_name = "Top-1 scores" if args.mode == "dense" else f"Best dense score in top {k}"
    print(f"\n{score_name}, highest first")
    for r in sorted(results, key=lambda r: -r["refuse_score"]):
        tag = "answer" if r["answerable"] else "REFUSE"
        mark = "" if not r["answerable"] or r["hit"] else "  (retrieval miss)"
        print(f"  {r['refuse_score']:.4f}  {tag:6}  {r['id']:5} {r['question'][:68]}{mark}")

    suggestion = None
    if ans and ref:
        pos = np.array([r["refuse_score"] for r in ans])
        neg = np.array([r["refuse_score"] for r in ref])
        suggestion = suggest_threshold(pos, neg, args.refuse_cost)
        rule = "ask.py refuses when top-1 < threshold" if args.mode == "dense" else \
            f"ask_hybrid.py refuses when best dense score in top {k} < threshold"
        print(f"\nRefusal threshold ({rule})")
        lab = "top-1" if args.mode == "dense" else "score"
        print(f"  answerable {lab}:    min {pos.min():.4f}  median {np.median(pos):.4f}  max {pos.max():.4f}")
        print(f"  should-refuse {lab}: min {neg.min():.4f}  median {np.median(neg):.4f}  max {neg.max():.4f}")
        if suggestion["gap"]:
            print(f"  The groups do not overlap: any value between {suggestion['gap'][0]} and "
                  f"{suggestion['gap'][1]} works on this set.")
        else:
            print(f"  The groups overlap between {pos.min():.4f} and {neg.max():.4f}; "
                  "no cutoff gets both sides right.")
        print(f"  Suggested --threshold {suggestion['threshold']:.4f}: refuses "
              f"{suggestion['false_refusals']}/{len(ans)} answerable, answers "
              f"{suggestion['false_answers']}/{len(ref)} should-refuse")
        if len(ref) < 15:
            hint = "" if any(p.name == "extra_refusals.jsonl" for p in args.questions) else \
                " Add eval/extra_refusals.jsonl to --questions for 9 more."
            print(f"  Only {len(ref)} should-refuse questions, so treat this as a rough estimate.{hint}")

    args.out.write_text(json.dumps({
        "mode": args.mode, "top_k": k, "embed_model": rag.EMBED_MODEL,
        "questions": [str(p) for p in args.questions],
        "lint": {"page_differs": moved, "not_found": missing},
        "threshold": suggestion, "results": results}, indent=2))
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
