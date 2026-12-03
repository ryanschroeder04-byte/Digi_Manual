# Fixed chunks: what changed and how to re-index

The fixed script and chunks now live in the main folder (Ryan approved replacing them on 2026-12-02):
- `../pdf_to_chunks.py` (old version: `../pdf_to_chunks.py.old`)
- `../2026_Big_game_regulations.chunks.jsonl` (old version: `../2026_Big_game_regulations.chunks.jsonl.old`)

This folder holds identical copies. `../index/` has not been rebuilt yet.

## How the chunks were made
    python pdf_to_chunks.py --repair 2026_Big_game_regulations.chunks.jsonl.old \
        --pdf 2026_Big_game_regulations.pdf --out 2026_Big_game_regulations.chunks.jsonl

446 -> 427 chunks. Text chunks come from the old Docling run (relabelled). All 19 season-table pages
(17-20, 29-35, 47-54) were rebuilt from the PDF with pdfplumber: 974 rows. Docling is not needed for this.

## What changed
- Season tables: the booklet prints them sideways with ruled cells, which is why Docling scrambled them.
  The script turns the page, uses the cell rules to find rows (multi-line and merged cells included),
  and writes
  `| Hunt area | Type | Archery opens | Archery closes | Regular opens | Regular closes | Quota | Limitations |`
  with the header in every chunk, rows of one hunt area kept together, and the species and area list on top.
- Checked against the old chunks: on the 11 pages where Docling's flat text was readable, all 604 rows
  agree with the PDF rebuild (area, type, dates, quota). Every hunt area described in the antelope, deer
  and elk sections now has season rows (before: 108 areas had none, e.g. deer Area 67 "Closed").
- Headings: "Special Archery Dates Regular Season Dates" is no longer a heading. ALL-CAPS banners
  ("MULE DEER NEED US NOW", "... CHARACTERISTICS") only label their own page. Section paths carry the
  chapter, e.g. `2026 DEER HUNT AREAS > Section 7. Hunt Area Descriptions`.
- Normal tables: a header prefix like "HUNT AREAS ADMINISTERED BY REGIONAL OFFICES.Region" becomes the caption.

## Re-index (on your computer, Ollama running)
Build into a separate index first so the current one stays as a fallback:

    DM_INDEX=index_fixed python ingest.py 2026_Big_game_regulations.chunks.jsonl
    DM_INDEX=index_fixed python eval/eval_retrieval.py --questions eval/ryan_eval.tsv
    DM_INDEX=index_fixed python ask.py "Can I hunt deer in Area 67?"

(Windows PowerShell: `$env:DM_INDEX="index_fixed"` first.) If it scores better, run
`python ingest.py 2026_Big_game_regulations.chunks.jsonl` without DM_INDEX to overwrite `index/`.
The hybrid scripts read the same DM_INDEX.

## Full re-parse with Docling (optional)
    uv run pdf_to_chunks.py 2026_Big_game_regulations.pdf --out new.chunks.jsonl

Uses the same table rebuild and heading rules. Not run here (Docling models cannot be downloaded in the
cloud sandbox), so check its printed report.

## Still missing (not tables)
- Q074 bear claws (p11 infographic): the text is in the PDF text layer but Docling skipped it.
- Q060 youth antler-point sentence (p35) and Q029 "five (5) days prior" sentences: not in the chunks.
