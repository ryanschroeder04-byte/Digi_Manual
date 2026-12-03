# Retrieval eval

    python eval/eval_retrieval.py                       # Ryan's 100 questions (ryan_eval.tsv)
    python eval/eval_retrieval.py --questions eval/ryan_eval.tsv eval/extra_refusals.jsonl
    python eval/eval_retrieval.py --refuse-cost 0.5     # prefer refusing when unsure

Run from the digimanual folder with Ollama running. Uses the same index and
embedder as server.py, so the suggested threshold plugs straight into
`ask.py --threshold`.

Files
- `ryan_eval.tsv`: Ryan's set. 95 answerable (expected pages, `8;4` = either
  page, plus quotes) and 5 should-refuse (`NONE`). This is the default.
- `extra_refusals.jsonl`: 9 more should-refuse questions (5 off-topic, 4 near
  misses) to firm up the threshold. Three overlap Ryan's (trout, turkey, moose).
- `questions.jsonl`: Claude's first 42-question draft, kept for reference.

What it reports
- page hit@k (any expected page in the top k), quote hit@k (a top-k chunk
  contains an expected quote), and either; hit@1 and MRR
- all-pages@k and all-quotes@k for questions that need several passages
- breakdown by category and difficulty, and every miss
- top-1 score of every question and a suggested refusal threshold
- per-question detail in `eval/results.json`

Before scoring it checks each expected quote against the index. "page differs"
means the index labels that passage with another page than the PDF (quote hit
still scores it fairly). "not found" means the text is missing or garbled in
the chunks, so retrieval can't find it no matter what.
