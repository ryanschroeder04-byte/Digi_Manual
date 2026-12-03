#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.13"
# dependencies = ["docling", "pdfplumber"]
# ///
"""Parse a PDF (text, tables, images) into text chunks.

Pipeline
  1. Docling parses the PDF: headings, paragraphs, tables (as Markdown) and
     pictures. Pictures are described by an Ollama vision model.
  2. Items are grouped into chunks by section. Each chunk starts with its
     section path and page number so it is findable and citable.
     - Hunting-season tables (Hunt Area / Type / Opens / Closes / Quota /
       Limitations) are rebuilt row by row from the PDF's word positions
       (pdfplumber), because Docling's table model often returns them as one
       giant cell or as scrambled columns. Every chunk repeats the header row.
     - Headings are filtered: table header text ("Special Archery Dates ...")
       is not a heading, and ALL-CAPS banners/sidebars ("MULE DEER NEED US NOW")
       only label the page they sit on instead of everything that follows.
  3. Chunks are written to a .jsonl file and, with --ingest, sent one at a time
     to PrivateGPT's /v1/artifacts/ingest endpoint as text.

Run with uv (installs Docling into an isolated environment):
  uv run pdf_to_chunks.py regs.pdf --pages 17-19        # quick test on season tables
  uv run pdf_to_chunks.py regs.pdf                      # full run
  python pdf_to_chunks.py --repair old.chunks.jsonl --pdf regs.pdf --out fixed.chunks.jsonl
                                                        # fix an existing chunks file, no PDF needed
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

DEFAULT_MAX_CHARS = 1400  # ~350 tokens, fits mxbai-embed-large's 512-token limit
PICTURE_PROMPT = (
    "Describe this image from a hunting regulations booklet so it can be found by search. "
    "If it is a map, list the area names, numbers, boundaries and legend entries you can read. "
    "If it contains text, transcribe it. "
    "If it is a decorative photo, say so in one short sentence."
)


# ----------------------------------------------------------------------------
# Headings: chapters, numbered sections, ordinary headings and banners
# ----------------------------------------------------------------------------
CHAPTER_RE = re.compile(r"^(?:CHAPTER\s+\d+\b.*|\d{4}\s+[A-Z][A-Z' &-]*\bHUNT AREAS)$")
SECTION_RE = re.compile(r"^Section\s+\d+\.")
# Column headers of the season tables that Docling sometimes labels as headings.
TABLE_HEADER_RE = re.compile(
    r"^(?:(?:Hunt|Area|Type|Special|Archery|Regular|Season|Dates|Opens|Closes|Quota|Limitations)\s*)+$", re.I
)
DEFAULT_BANNER_RE = r"!$|^\$|need us now|donate|scan the qr"


class Headings:
    """Tracks the section path.

    Level 0: chapters ("CHAPTER 7: ...", "2026 DEER HUNT AREAS").
    Level 1: numbered sections ("Section 5. Hunt Area Descriptions").
    Level 2: other headings.
    Banners (ALL-CAPS call-outs, or text matching banner_re) are appended to the
    path only for items on the same page, then dropped, so a sidebar such as
    "MULE DEER NEED US NOW" cannot take over the hunt area descriptions that
    continue on the following pages.
    """

    def __init__(self, banner_re: str = DEFAULT_BANNER_RE):
        self.stack: list[tuple[int, str]] = []
        self.banner: tuple[str, object] | None = None
        self.banner_re = re.compile(banner_re, re.I) if banner_re else None

    def is_banner(self, text: str) -> bool:
        letters = re.sub(r"[^A-Za-z]", "", text)
        if len(letters) >= 3 and text == text.upper():
            return True
        return bool(self.banner_re and self.banner_re.search(text))

    def add(self, text: str, page) -> str:
        """Register a heading. Returns 'ignored', 'banner' or 'heading'."""
        text = text.strip()
        if not text or TABLE_HEADER_RE.match(text):
            return "ignored"
        if CHAPTER_RE.match(text):
            level = 0
        elif SECTION_RE.match(text):
            level = 1
        elif self.is_banner(text):
            self.banner = (text, page)
            return "banner"
        else:
            level = 2
        self.banner = None
        self.stack = [h for h in self.stack if h[0] < level] + [(level, text)]
        return "heading"

    def path(self, page=None) -> str:
        if self.banner and page is not None and self.banner[1] is not None and page != self.banner[1]:
            self.banner = None
        parts = [t for _, t in self.stack] + ([self.banner[0]] if self.banner else [])
        return " > ".join(parts)


# ----------------------------------------------------------------------------
# Season tables: Hunt Area | Type | Archery opens/closes | Regular opens/closes | Quota | Limitations
# ----------------------------------------------------------------------------
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\."
DATE = rf"{MONTH}\s*\d{{1,2}}\b"
DATE_RE = re.compile(DATE)
AREA = r"\d{1,3}(?:\s*,\s*\d{1,3})*"
LTYPE = r"Gen-?\s*Youth\s+only|Gen|Youth\s+only|\d{1,2}"
_NB = r"(?<![\w,.\-/(])"  # not inside a word, number list or "(1)"
_NEXT_ROW = rf"{_NB}(?:{AREA})\s+(?:(?:{LTYPE})\s+)?(?:{DATE}|Closed\b)"
SEASON_ROW = re.compile(
    rf"{_NB}(?P<area>{AREA})\s+(?:(?P<type>{LTYPE})(?P<gap>\s+))?"
    rf"(?P<dates>(?:{DATE}\s*)+|Closed\b)\s*"
    rf"(?:(?P<quota>\d+|Unlimited)\b(?!\s*(?:(?:{LTYPE})\s+)?(?:{DATE}|Closed\b)))?\s*"
    rf"(?P<lim>.*?)(?=\s*{_NEXT_ROW}|\s*$)",
    re.S,
)
SEASON_HEADER_RE = re.compile(
    r"(?:Hunt\s+)?Area\s+Type|Special\s+Archery\s+Dates|Regular\s+Season\s+Dates|Quota\s+Limitations"
    r"|(?:Opens\s+Closes\s*)+|##|^\s*Hunt\b|\bHunt\s*$"
)
# Header words in reverse order mean Docling read the table column by column.
COLUMN_MAJOR_RE = re.compile(r"Limitations\s+Quota\s+Closes\s+Opens", re.I)
SEASON_COLUMNS = ["Hunt area", "Type", "Archery opens", "Archery closes",
                  "Regular opens", "Regular closes", "Quota", "Limitations"]
TYPE_LEGEND = "Type: Gen = general license; numbers are limited quota license types."


def dehyphenate(text: str) -> str:
    return re.sub(r"(?<=[a-z])-\s+(?=[a-z])", "", text)


def norm_space(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def norm_date(d: str) -> str:
    d = norm_space(d).replace("Sept.", "Sep.")
    return re.sub(r"\.\s*", ". ", d)


def norm_area(a: str) -> str:
    return re.sub(r"\s*,\s*", ", ", norm_space(a)).strip(", ")


def norm_type(t: str) -> str:
    t = norm_space(t)
    if re.fullmatch(r"Gen-?\s*Youth\s+only", t):
        return "Gen (youth only)"
    return "Youth only" if re.fullmatch(r"Youth\s+only", t) else t


def looks_like_season_text(text: str) -> bool:
    return len(DATE_RE.findall(text)) >= 4 and bool(re.search(r"Opens|Closes|Limitations|Quota", text))


TRANSPOSED_LABEL_RE = re.compile(
    r"^(?:Limitations|Quota|(?:Special\s+)?Archery|(?:Regular\s+)?Season\s+Dates|Regular|Opens|Closes|Hunt|Area|Type)\b", re.I)


def is_transposed_season_md(md: str) -> bool:
    """Docling read a season table sideways: column names became row labels."""
    lines = [l for l in md.splitlines() if l.startswith("|") and not re.fullmatch(r"[|\s-]+", l)]
    firsts = [l.strip().strip("|").split("|")[0].strip() for l in lines]
    wide = lines and lines[0].count("|") > 9
    return bool(wide and TRANSPOSED_LABEL_RE.match(firsts[0]))


def parse_season_text(raw: str) -> tuple[list[dict], float]:
    """Rows from season-table text read row by row (Docling's one-cell tables,
    or the same rows emitted as paragraphs). Returns (rows, share of text used).

    Docling turns line breaks inside the cell into runs of 2+ spaces. In some
    tables an empty archery column shows up as such a break between Type and
    the first date, which is used to place rows that have only two dates."""
    t = SEASON_HEADER_RE.sub("  ", dehyphenate(raw))
    if not t.strip():
        return [], 0.0
    matches = list(SEASON_ROW.finditer(t))
    rows = []
    for m in matches:
        dates = [norm_date(d) for d in DATE_RE.findall(m["dates"])]
        rows.append({
            "area": norm_area(m["area"]),
            "type": norm_type(m["type"] or ""),
            "dates": dates,
            "closed": m["dates"].strip() == "Closed",
            "gap": len(m["gap"] or ""),
            "quota": norm_space(m["quota"] or ""),
            "lim": norm_space(m["lim"]),
        })
    # A table gives the gap signal only if some 4-date rows have a single space.
    has_breaks = bool(re.search(r"\S {2,}\S", t.strip()))  # paragraph text has lost them
    informative = has_breaks and any(len(r["dates"]) == 4 and r["gap"] == 1 for r in rows)
    for r in rows:
        d = r.pop("dates")
        gap = r.pop("gap")
        r["arch"], r["reg"] = None, None
        if len(d) == 4:
            r["arch"], r["reg"] = (d[0], d[1]), (d[2], d[3])
        elif len(d) == 2:
            if "archery only" in r["lim"].lower() or (informative and gap == 1):
                r["arch"] = (d[0], d[1])
            else:
                r["reg"] = (d[0], d[1])
        elif d:  # odd count: keep everything, flag it
            r["reg"] = (" / ".join(d), "")
            r["lim"] = (r["lim"] + " [dates unclear in source]").strip()
    used = sum(len(m.group(0).strip()) for m in matches)
    return rows, used / max(1, len(t.strip()))


# ---- geometric rebuild from PDF word positions ------------------------------
def _cx(w) -> float:
    return (w["x0"] + w["x1"]) / 2


def _group_lines(words, tol: float = 2.5) -> list[dict]:
    lines: list[dict] = []
    for w in sorted(words, key=lambda w: (w["top"], w["x0"])):
        if lines and abs(w["top"] - lines[-1]["top"]) <= tol:
            lines[-1]["words"].append(w)
            lines[-1]["bottom"] = max(lines[-1]["bottom"], w["bottom"])
        else:
            lines.append({"top": w["top"], "bottom": w["bottom"], "words": [w]})
    for ln in lines:
        ln["words"].sort(key=lambda w: w["x0"])
    return lines


def _header_groups(lines) -> list[dict]:
    """Find 'Opens Closes Opens Closes' header runs and the column positions around them."""
    groups = []
    for ln in lines:
        oc = [w for w in ln["words"] if w["text"] in ("Opens", "Closes")]
        for i in range(0, len(oc) - 3):
            seq = oc[i:i + 4]
            if [w["text"] for w in seq] == ["Opens", "Closes", "Opens", "Closes"] and \
                    not any(seq[0] in g["oc"] for g in groups):
                groups.append({"oc": seq, "top": ln["top"]})
    all_words = [w for ln in lines for w in ln["words"]]
    out = []
    for g in groups:
        oc, y = g["oc"], g["top"]
        near = [w for w in all_words if y - 45 <= w["top"] <= y + 12]
        left_limit = max([o["oc"][3]["x1"] for o in groups if o is not g and abs(o["top"] - y) < 20
                          and o["oc"][3]["x1"] < oc[0]["x0"]], default=float("-inf"))
        lefts = [w for w in near if w["x1"] < oc[0]["x0"] and w["x0"] > left_limit]
        area = [w for w in lefts if w["text"] == "Area"] or [w for w in lefts if w["text"] == "Hunt"]
        typ = [w for w in lefts if w["text"] == "Type"]
        rights = [w for w in near if w["x0"] > oc[3]["x1"]]
        quota = sorted([w for w in rights if w["text"] == "Quota"], key=lambda w: w["x0"])
        lim = sorted([w for w in rights if w["text"].startswith("Limitation")], key=lambda w: w["x0"])
        if not (area and typ and quota and lim):
            continue
        area_w = max(area, key=lambda w: w["x0"])
        type_w = min([w for w in typ if w["x0"] > area_w["x0"]] or typ, key=lambda w: w["x0"])
        quota_w = quota[0]
        centers = [_cx(area_w), _cx(type_w)] + [_cx(w) for w in oc] + [_cx(quota_w)]
        cuts = [(a + b) / 2 for a, b in zip(centers, centers[1:])] + [quota_w["x1"] + 1.5]
        head_words = [area_w, type_w, quota_w, lim[0]] + oc
        out.append({
            "top": y,
            "head_bottom": max(w["bottom"] for w in head_words),
            "left": area_w["x0"] - 0.6 * (centers[1] - centers[0]),
            "cuts": cuts,
            "head_ids": {id(w) for w in near if w["text"] in
                         ("Hunt", "Area", "Type", "Special", "Archery", "Regular", "Season", "Dates",
                          "Opens", "Closes", "Quota", "Limitations")},
        })
    out.sort(key=lambda g: (g["left"], g["top"]))
    for g in out:  # right edge = left edge of the next table side by side; bottom = next header below
        g["right"] = min([o["left"] for o in out if o["left"] > g["left"] and abs(o["top"] - g["top"]) < 20],
                         default=float("inf"))
    for g in out:
        g["bottom"] = min([o["top"] for o in out if o["top"] > g["top"] + 20 and o["left"] < g["right"]
                           and o["right"] > g["left"]], default=float("inf"))
    return out


def _column(w, cuts) -> int:
    if w["x0"] >= cuts[-1] - 0.5:
        return 7
    c = _cx(w)
    return sum(1 for cut in cuts[:-1] if c >= cut)


def _bands_from_rects(rects, x: float, top: float, bottom: float) -> list[tuple[float, float]]:
    """Row bands from cell rectangles and rules that cross the vertical line at x."""
    edges = sorted({round(v, 1) for r in rects if r["x0"] - 0.5 <= x <= r["x1"] + 0.5
                    for v in (r["top"], r["bottom"]) if top - 2 <= v <= bottom + 2})
    merged: list[float] = []
    for e in edges:
        if not merged or e - merged[-1] > 2:
            merged.append(e)
        else:
            merged[-1] = (merged[-1] + e) / 2
    return list(zip(merged, merged[1:]))


def season_rows_from_words(words, rects=None) -> list[dict] | None:
    """Rebuild season rows from pdfplumber words (dicts with text, x0, x1, top, bottom).

    Rows come from the table's cell rectangles when the PDF has them (cells can be
    multi-line and vertically centred, and Hunt Area / Type cells can span several
    rows). Without rectangles, lines are attached to the nearest line that has dates.
    Returns None when no header is found or too many rows fail validation."""
    rects = rects or []
    lines = _group_lines(words)
    groups = _header_groups(lines)
    if not groups:
        return None
    rows: list[dict] = []
    for g in groups:
        body = [w for ln in lines for w in ln["words"]
                if g["left"] <= _cx(w) < g["right"] and g["head_bottom"] < w["top"] < g["bottom"]
                and id(w) not in g["head_ids"]]
        if not body:
            continue
        cuts = g["cuts"]
        btop, bbottom = g["head_bottom"] - 3, max(w["bottom"] for w in body) + 10
        col_x = [((cuts[i - 1] if i else cuts[0] - 12) + cuts[i]) / 2 for i in range(len(cuts))] + [cuts[-1] + 15]
        for w in body:
            w["_col"] = _column(w, cuts)
        has_date = lambda ws: any(DATE_RE.match(" ".join(x["text"] for x in ws if x["_col"] == c))
                                  for c in (2, 3, 4, 5)) or any(x["text"] == "Closed" for x in ws)
        # Row bands: separators that cross the date columns (never merged across rows).
        bands = _bands_from_rects(rects, col_x[4], btop, bbottom)
        mid = lambda w: (w["top"] + w["bottom"]) / 2
        groups_of_words: list[list] = []
        if len(bands) >= 2:
            for t, b in bands:
                ws = [w for w in body if t <= mid(w) < b and w["_col"] not in (0, 1)]
                if ws:
                    groups_of_words.append(ws)
            for c in (0, 1):  # Hunt Area and Type cells; a missing rule means the cell spans rows
                for t, b in _bands_from_rects(rects, col_x[c], btop, bbottom) or bands:
                    ws = [w for w in body if w["_col"] == c and t <= mid(w) < b]
                    if not ws:
                        continue
                    for gw in groups_of_words:
                        gm = sum(mid(w) for w in gw) / len(gw)
                        if t - 1 <= gm <= b + 1:
                            gw.extend(ws)
            # Text in no band of its own (should be rare) goes to the nearest row.
            placed = {id(w) for gw in groups_of_words for w in gw}
            for w in body:
                if id(w) not in placed and w["_col"] not in (0, 1) and groups_of_words \
                        and bands[0][0] <= mid(w) <= bands[-1][1]:  # notes below the table stay out
                    min(groups_of_words, key=lambda gw: min(abs(mid(x) - mid(w)) for x in gw)).append(w)
            groups_of_words = [gw for gw in groups_of_words if has_date(gw)] + \
                [gw for gw in groups_of_words if not has_date(gw) and any(x["_col"] == 7 for x in gw)]
            groups_of_words.sort(key=lambda gw: min(x["top"] for x in gw if x["_col"] > 1) if any(
                x["_col"] > 1 for x in gw) else 0)
        else:
            blines = _group_lines(body)
            for i in range(1, len(blines)):  # a big vertical gap ends the table
                if blines[i]["top"] - blines[i - 1]["bottom"] > 15:
                    blines = blines[:i]
                    break
            anchors = [ln for ln in blines if has_date(ln["words"])]
            if not anchors:
                continue
            # Cells either start on the line with the dates (top-aligned) or are centred on it.
            top_aligned = sum(1 for a in anchors if any(w["_col"] == 0 for w in a["words"])) >= 0.7 * len(anchors)
            members = {id(a): list(a["words"]) for a in anchors}
            for ln in blines:
                if id(ln) in members:
                    continue
                m = (ln["top"] + ln["bottom"]) / 2
                above = [a for a in anchors if a["top"] <= ln["top"] + 1]
                if top_aligned and above:
                    owner = above[-1]
                else:
                    owner = min(anchors, key=lambda a: abs((a["top"] + a["bottom"]) / 2 - m))
                members[id(owner)].extend(ln["words"])
            groups_of_words = [members[id(a)] for a in anchors]

        prev = None
        for gw in groups_of_words:
            if not has_date(gw):  # stray limitation text: add it to the previous row
                if prev:
                    prev["lim"] = norm_space(prev["lim"] + " " + dehyphenate(" ".join(
                        x["text"] for x in sorted(gw, key=lambda x: (x["top"], x["x0"])))))
                continue
            cells: dict[int, list[str]] = {}
            for x in sorted(gw, key=lambda x: (round(x["top"]), x["x0"])):
                cells.setdefault(x["_col"], []).append(x["text"])
            get = lambda c: norm_space(" ".join(cells.get(c, [])))
            area, typ = norm_area(get(0)), norm_type(dehyphenate(get(1)).replace("Gen- ", "Gen-"))
            if not area and prev:  # second season line of the same area and type
                area, typ = prev["area"], typ or prev["type"]
            if typ == "Closed":
                typ = ""
                cells[1] = []
                cells.setdefault(2, []).append("Closed")
            joined = " ".join(get(c) for c in range(2, 7))
            row = {
                "area": area, "type": typ,
                "arch": (norm_date(get(2)), norm_date(get(3))) if DATE_RE.search(get(2) + get(3)) else None,
                "reg": (norm_date(get(4)), norm_date(get(5))) if DATE_RE.search(get(4) + get(5)) else None,
                "quota": dehyphenate(get(6)) if get(6) != "Closed" else "",
                "lim": dehyphenate(get(7)),
                "closed": "Closed" in joined or get(7) == "Closed",
            }
            row["ok"] = bool(re.fullmatch(AREA, area or "x"))
            rows.append(row)
            prev = row
    if not rows or sum(r["ok"] for r in rows) < 0.8 * len(rows):
        return None
    for r in rows:
        r.pop("ok")
    return rows


def season_rows_from_pdf(pdf_path, page_no: int, bbox) -> list[dict] | None:
    """bbox = (x0, top, x1, bottom) in PDF points, top-left origin."""
    try:
        import pdfplumber
    except ImportError:
        return None
    try:
        with pdfplumber.open(str(pdf_path)) as pdf:
            page = pdf.pages[page_no - 1]
            x0, top, x1, bottom = bbox
            box = (max(0, x0 - 30), max(0, top - 30), min(page.width, x1 + 30), min(page.height, bottom + 30))
            crop = page.crop(box)
            words = crop.extract_words(x_tolerance=1.5, y_tolerance=2,
                                       char_dir_rotated="btt", line_dir_rotated="ltr")
            rects = [{k: r[k] for k in ("x0", "x1", "top", "bottom")} for r in crop.rects + crop.lines]
            height = page.height
    except TypeError:  # pdfplumber < 0.11 has no rotated-text options
        return None
    except Exception as e:  # damaged page, bad bbox, ...
        print(f"  page {page_no}: pdfplumber failed ({e})", file=sys.stderr)
        return None
    sideways = [w for w in words if not w.get("upright", True)]
    if len(sideways) > len(words) / 2:
        # Landscape table printed sideways (text reads bottom to top). Turn the
        # coordinates so the table reads left to right, top to bottom.
        turn = lambda r: dict(r, x0=height - r["bottom"], x1=height - r["top"], top=r["x0"], bottom=r["x1"])
        words = [turn(w) for w in sideways]
        rects = [turn(r) for r in rects]
    return season_rows_from_words(words, rects)


def row_key(r: dict) -> tuple:
    """Same row whether its two dates were placed as archery or regular."""
    return (r["area"], r["type"], tuple(d for pair in (r["arch"], r["reg"]) if pair for d in pair if d))


def species_of(rows: list[dict], fallback: str = "") -> str:
    text = " ".join(r["lim"] for r in rows).lower() + " " + fallback.lower()
    counts = {s: len(re.findall(rf"\b{s}\b", text)) for s in ("antelope", "deer", "elk")}
    best = max(counts, key=counts.get)
    return best.capitalize() if counts[best] else ""


def season_chunks(rows: list[dict], max_chars: int, species: str) -> list[str]:
    """Markdown tables, header row repeated in every chunk, rows of one hunt area kept together."""
    def cells(r):
        if r["closed"] and not (r["arch"] or r["reg"]):
            a = b = c = d = "Closed"
        else:
            a, b = r["arch"] or ("", "")
            c, d = r["reg"] or ("", "")
        return [r["area"], r["type"], a, b, c, d, r["quota"], r["lim"].replace("|", "/")]

    fmt = lambda cs: "| " + " | ".join(cs) + " |"
    head = [fmt(SEASON_COLUMNS), "|" + "|".join(" --- " for _ in SEASON_COLUMNS) + "|"]
    title = f"Table: {species + ' ' if species else ''}hunting seasons by hunt area".replace("Table: h", "Table: H")
    groups: list[list[str]] = []
    first_area = None
    for r in rows:
        fa = r["area"].split(",")[0]
        if fa != first_area or not groups:
            groups.append([])
            first_area = fa
        groups[-1].append(fmt(cells(r)))

    def render(lines):
        areas = []
        for ln in lines:
            for a in ln.split("|")[1].split(","):
                if a.strip() and a.strip() not in areas:
                    areas.append(a.strip())
        return "\n".join([title, "Hunt areas: " + ", ".join(areas), TYPE_LEGEND] + head + lines)

    parts, cur = [], []
    for grp in groups:
        for ln in grp if len(render(grp)) > max_chars else [None]:
            add = [ln] if ln is not None else grp
            if cur and len(render(cur + add)) > max_chars:
                parts.append(render(cur))
                cur = []
            cur += add
    if cur:
        parts.append(render(cur))
    return parts


# ----------------------------------------------------------------------------
# Helpers that read Docling items
# ----------------------------------------------------------------------------
def page_of(item):
    prov = getattr(item, "prov", None)
    return prov[0].page_no if prov else None


def bbox_of(item, doc):
    """(x0, top, x1, bottom) with a top-left origin, or None."""
    prov = getattr(item, "prov", None)
    if not prov:
        return None
    bb = prov[0].bbox
    try:
        height = doc.pages[prov[0].page_no].size.height
        if hasattr(bb, "to_top_left_origin"):
            bb = bb.to_top_left_origin(page_height=height)
    except Exception:
        return None
    return (min(bb.l, bb.r), min(bb.t, bb.b), max(bb.l, bb.r), max(bb.t, bb.b))


def inside(bbox, region) -> bool:
    if not bbox or not region:
        return False
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return region[0] - 2 <= cx <= region[2] + 2 and region[1] - 32 <= cy <= region[3] + 2


def picture_description(item) -> str:
    """Description text from a PictureItem (newer meta API, older annotations API)."""
    meta = getattr(item, "meta", None)
    desc = getattr(meta, "description", None) if meta is not None else None
    text = getattr(desc, "text", None)
    if text:
        return text.strip()
    for ann in getattr(item, "annotations", None) or []:
        text = getattr(ann, "text", None)
        if text:
            return text.strip()
    return ""


def caption_of(item, doc) -> str:
    try:
        return item.caption_text(doc).strip()
    except Exception:
        return ""


def squash(text: str) -> str:
    """Collapse dot leaders ("Elk......12") and runs of whitespace."""
    text = re.sub(r"(?:\s?\.){4,}\s*$", "", text)  # leader at the end of a cell or line
    text = re.sub(r"(?:\s?\.){4,}", " ... ", text)  # leader in the middle, before a page number
    return re.sub(r"[ \t]+", " ", text).strip()


def table_raw_text(item) -> str:
    """All cell text in reading order. Line breaks inside a cell become two spaces."""
    cells = getattr(getattr(item, "data", None), "table_cells", None) or []
    cells = sorted(cells, key=lambda c: (c.start_row_offset_idx, c.start_col_offset_idx))
    seen, out = set(), []
    for c in cells:
        key = (c.start_row_offset_idx, c.start_col_offset_idx)
        if key in seen:
            continue
        seen.add(key)
        out.append(re.sub(r"[ \t]+", " ", c.text or "").replace("\n", "  "))
    return "  ".join(out)


def split_header_prefix(cols: list[str]) -> tuple[str, list[str]]:
    """Docling joins multi-row headers as 'TITLE.Column'. Lift a shared TITLE out as a caption."""
    named = [c for c in cols if c]
    if len(named) < 2 or not all("." in c for c in named):
        return "", cols
    prefix = named[0].split(".")[0]
    if not prefix or not all(c.startswith(prefix + ".") for c in named):
        return "", cols
    return prefix, [c[len(prefix) + 1:] if c else c for c in cols]


def compact_table(item, doc) -> tuple[str, str]:
    """(caption from a shared header prefix, Markdown table) without column padding,
    dot leaders, empty columns or the duplicated text that merged cells produce."""
    try:
        try:
            df = item.export_to_dataframe(doc=doc)
        except TypeError:
            df = item.export_to_dataframe()
    except Exception:
        return "", squash(item.export_to_markdown(doc=doc))

    def clean(v) -> str:
        return squash(str(v)).replace("|", "/").replace("\n", " ")

    cols = [clean(c) for c in df.columns]
    rows = [[clean(v) for v in r] for r in df.itertuples(index=False)]
    if cols == [str(i) for i in range(len(cols))] and rows:  # no real header row
        cols, rows = rows[0], rows[1:]
    prefix, cols = split_header_prefix(cols)
    for r in [cols] + rows:  # blank a cell that repeats its left neighbour (merged cells)
        for j in range(len(r) - 1, 0, -1):
            if r[j] and r[j] == r[j - 1]:
                r[j] = ""
    keep = [j for j in range(len(cols)) if cols[j] or any(r[j] for r in rows)]
    if not keep:
        return prefix, ""
    fmt = lambda r: "| " + " | ".join(r[j] for j in keep) + " |"
    lines = [fmt(cols), "|" + "|".join(" --- " for _ in keep) + "|"]
    lines += [fmt(r) for r in rows if any(r[j] for j in keep)]
    return prefix, "\n".join(lines)


def is_decorative(desc: str) -> bool:
    return "decorative" in desc.lower() and len(desc) < 120


def split_long(text: str, max_chars: int) -> list[str]:
    parts = []
    while len(text) > max_chars:
        cut = text.rfind(" ", 0, max_chars)
        if cut <= 0:
            cut = max_chars
        parts.append(text[:cut].strip())
        text = text[cut:].strip()
    if text:
        parts.append(text)
    return parts


def split_table(md: str, max_chars: int) -> list[str]:
    """Split a Markdown table by rows, repeating the header and separator lines."""
    lines = md.splitlines()
    if len(md) <= max_chars or len(lines) < 4:
        return [md]
    header, rows = lines[:2], lines[2:]
    parts, cur = [], []
    for row in rows:
        if cur and len("\n".join(header + cur + [row])) > max_chars:
            parts.append("\n".join(header + cur))
            cur = []
        cur.append(row)
    if cur:
        parts.append("\n".join(header + cur))
    return parts


def make_chunk(kind: str, body: str, page, section: str, file_name: str) -> dict:
    context = []
    if section:
        context.append(f"Section: {section}")
    if page not in (None, ""):
        context.append(f"Page: {page}")
    text = ("\n".join(context) + "\n\n" if context else "") + body
    return {
        "text": text,
        "metadata": {
            "file_name": file_name,
            "page_number": str(page) if page not in (None, "") else "",
            "section": section,
            "content_type": kind,
        },
    }


# ----------------------------------------------------------------------------
# DoclingDocument -> chunks
# ----------------------------------------------------------------------------
def build_chunks(doc, file_name: str, max_chars: int = DEFAULT_MAX_CHARS, skip_sections: str = "",
                 pdf_path=None, banner_re: str = DEFAULT_BANNER_RE, keep_unparsed: bool = False,
                 report: dict | None = None) -> list[dict]:
    from docling_core.types.doc import DocItemLabel, PictureItem, TableItem

    skip_re = re.compile(skip_sections, re.I) if skip_sections else None
    report = report if report is not None else {}
    chunks: list[dict] = []
    heads = Headings(banner_re)
    buf: list[str] = []
    buf_page = None
    buf_section = ""
    season_regions: dict[int, list] = {}  # page -> bboxes of rebuilt season tables
    season_keys: dict[int, set] = {}  # page -> rows already emitted

    def add(kind: str, body: str, page) -> None:
        chunks.append(make_chunk(kind, body, page, heads.path(page), file_name))

    def flush() -> None:
        nonlocal buf, buf_page, buf_section
        if buf:
            chunks.append(make_chunk("text", "\n".join(buf), buf_page, buf_section, file_name))
        buf, buf_page = [], None

    for item, _depth in doc.iterate_items():
        label = getattr(item, "label", None)
        if label in (DocItemLabel.PAGE_HEADER, DocItemLabel.PAGE_FOOTER):
            continue
        page = page_of(item)
        is_heading = label in (DocItemLabel.SECTION_HEADER, DocItemLabel.TITLE)
        if not is_heading and skip_re and skip_re.search(heads.path(page)):
            continue

        if isinstance(item, TableItem):
            caption, md = compact_table(item, doc)
            raw = table_raw_text(item) or md
            if looks_like_season_text(raw) or looks_like_season_text(md) or is_transposed_season_md(md):
                flush()
                bbox = bbox_of(item, doc)
                rows = season_rows_from_pdf(pdf_path, page, bbox) if pdf_path and bbox and page else None
                source = "pdf"
                if not rows:
                    rows, used = parse_season_text(raw)
                    source = "text"
                    if len(rows) < 3 or used < 0.8 or COLUMN_MAJOR_RE.search(raw):
                        rows = None
                if rows:
                    report.setdefault("season_tables", []).append((page, source, len(rows)))
                    season_regions.setdefault(page, []).append(bbox)
                    season_keys.setdefault(page, set()).update(row_key(r) for r in rows)
                    for part in season_chunks(rows, max_chars, species_of(rows, heads.path(page))):
                        add("table", part, page)
                    continue
                report.setdefault("unparsed_pages", set()).add(page)
                if not keep_unparsed:
                    continue
                kind = "table_unparsed"
            else:
                flush()
                kind = "table"
            if not md:
                continue
            cap = " - ".join(x for x in (caption_of(item, doc), caption) if x)
            for part in split_table(md, max_chars):
                add(kind, (f"Table: {cap}\n" if cap else "Table:\n") + part, page)

        elif isinstance(item, PictureItem):
            flush()
            desc = picture_description(item)
            cap = caption_of(item, doc)
            if (not desc and not cap) or (desc and not cap and is_decorative(desc)):
                continue
            body = "Image" + (f" ({cap})" if cap else "") + (f": {desc}" if desc else "")
            add("image", body, page)

        elif is_heading:
            text = squash(getattr(item, "text", "") or "")
            if text and not TABLE_HEADER_RE.match(text):
                flush()
                heads.add(text, page)

        else:
            text = squash(getattr(item, "text", "") or "")
            if not text:
                continue
            # Text that Docling also emits for a season table we already rebuilt.
            if any(inside(bbox_of(item, doc), r) for r in season_regions.get(page, [])):
                continue
            if TABLE_HEADER_RE.match(text):
                continue
            if page in season_keys and looks_like_season_text(text + " Opens"):
                rows, _ = parse_season_text(text)
                if rows and all(row_key(r) in season_keys[page] for r in rows):
                    continue
            if label == DocItemLabel.LIST_ITEM:
                text = "- " + text
            if buf and heads.path(page) != buf_section:  # a banner ended at a page break
                flush()
            for piece in split_long(text, max_chars):
                if buf and sum(len(b) + 1 for b in buf) + len(piece) > max_chars:
                    flush()
                if not buf:
                    buf_page, buf_section = page, heads.path(page)
                buf.append(piece)

    flush()
    return chunks


# ----------------------------------------------------------------------------
# Repair an existing chunks file (no PDF, no Docling)
# ----------------------------------------------------------------------------
def _body(chunk: dict) -> str:
    text = chunk["text"]
    if text.startswith("Section:") or text.startswith("Page:"):
        return text.split("\n\n", 1)[1] if "\n\n" in text else ""
    return text


def _blob_text(md_body: str) -> str | None:
    """The single cell of a one-column table (Docling put the whole table in its header)."""
    lines = [l for l in md_body.splitlines() if l.startswith("|")]
    if len(lines) == 2 and re.fullmatch(r"\|\s*---\s*\|", lines[1].strip()):
        return lines[0].strip().strip("|")
    return None


def repair_chunks(chunks: list[dict], max_chars: int = DEFAULT_MAX_CHARS,
                  banner_re: str = DEFAULT_BANNER_RE, keep_unparsed: bool = False,
                  report: dict | None = None, pdf_path=None) -> list[dict]:
    """Re-label sections and rebuild season tables in chunks made by the old script.

    With pdf_path, every page that has a season table is rebuilt from the PDF's
    word positions instead (pdfplumber only, no Docling), which also recovers
    the tables Docling scrambled.

    Headings are recovered from where the old 'section' value changes. Season
    tables that Docling flattened into one cell are re-parsed into rows; the
    duplicate paragraph copies of those rows are dropped. Tables Docling read
    column by column cannot be repaired without the PDF and are dropped unless
    keep_unparsed is set; their pages are listed in the report."""
    report = report if report is not None else {}
    heads = Headings(banner_re)
    out: list[dict] = []
    prev_section = None
    seen_keys: set = set()
    page_keys: dict = {}
    pending_text: list[tuple[dict, str]] = []

    def page_int(c):
        p = c["metadata"].get("page_number", "")
        return int(p) if str(p).isdigit() else p

    def emit(kind, body, page, file_name):
        out.append(make_chunk(kind, body, page, heads.path(page), file_name))

    pdf_done: set = set()

    def from_pdf(page, fname) -> bool:
        """Emit the page's season rows from the PDF once. False if that is not possible."""
        if not pdf_path or not isinstance(page, int):
            return False
        if page in pdf_done:
            return True
        rows = season_rows_from_pdf(pdf_path, page, (0, 0, 10_000, 10_000))
        if not rows:
            return False
        pdf_done.add(page)
        seen_keys.update(row_key(r) for r in rows)
        report.setdefault("season_tables", []).append((page, "pdf", len(rows)))
        for part in season_chunks(rows, max_chars, species_of(rows, heads.path(page))):
            emit("table", part, page, fname)
        return True

    def flush_text():
        """Season rows that came through as paragraphs: keep only rows no table had."""
        if not pending_text:
            return
        joined = " ".join(b for _, b in pending_text)
        first = pending_text[0][0]
        page, fname = page_int(first), first["metadata"].get("file_name", "")
        pages = sorted({page_int(c) for c, _ in pending_text}, key=str)
        pending_text.clear()
        if all([from_pdf(p, fname) for p in pages]):
            return
        if COLUMN_MAJOR_RE.search(joined):
            report.setdefault("unparsed_pages", set()).update(pages)
            if keep_unparsed:
                emit("text_unparsed", joined, page, fname)
            return
        rows, used = parse_season_text(joined)
        new = [r for r in rows if row_key(r) not in seen_keys]
        report["duplicate_rows_dropped"] = report.get("duplicate_rows_dropped", 0) + len(rows) - len(new)
        if new:
            report.setdefault("rows_from_text", []).append((pages, len(new)))
            seen_keys.update(row_key(r) for r in new)
            for part in season_chunks(new, max_chars, species_of(new, heads.path(page))):
                emit("table", part, page, fname)
        if rows and used < 0.8:
            report.setdefault("low_coverage_text", []).append((pages, round(used, 2)))

    for c in chunks:
        meta = c.get("metadata", {})
        section, page, kind = meta.get("section", ""), page_int(c), meta.get("content_type", "text")
        fname = meta.get("file_name", "")
        if section != prev_section:
            for part in [section]:  # old path was flat; one heading per change
                heads.add(part, page)
            prev_section = section
        body = _body(c)

        if kind == "table":
            md = body.split("\n", 1)[1] if body.startswith("Table:") else body
            cap_line = body.split("\n", 1)[0] if body.startswith("Table:") else "Table:"
            blob = _blob_text(md)
            if blob is not None and looks_like_season_text(blob):
                flush_text()
                if from_pdf(page, fname):
                    continue
                rows, used = parse_season_text(blob)
                if len(rows) >= 3 and used >= 0.8:
                    seen_keys.update(row_key(r) for r in rows)
                    report.setdefault("season_tables", []).append((page, "text", len(rows)))
                    for part in season_chunks(rows, max_chars, species_of(rows, heads.path(page))):
                        emit("table", part, page, fname)
                    continue
            if looks_like_season_text(md) or is_transposed_season_md(md):
                flush_text()
                if from_pdf(page, fname):
                    continue
                report.setdefault("unparsed_pages", set()).add(page)
                if keep_unparsed:
                    emit("table_unparsed", body, page, fname)
                continue
            flush_text()
            lines = md.splitlines()
            if lines and lines[0].startswith("|"):
                cols = [x.strip() for x in lines[0].strip().strip("|").split("|")]
                prefix, cols = split_header_prefix(cols)
                if prefix:
                    lines[0] = "| " + " | ".join(cols) + " |"
                    cap = cap_line[len("Table:"):].strip()
                    cap_line = "Table: " + " - ".join(x for x in (cap, prefix) if x)
            emit("table", cap_line + "\n" + "\n".join(lines), page, fname)
            continue

        # Text chunk
        stripped = body.strip()
        if TABLE_HEADER_RE.match(re.sub(r"\s+", " ", stripped)):
            continue  # "Hunt\nArea Type" fragments of a season table header
        flat = re.sub(r"\s+", " ", stripped)
        if SEASON_ROW.search(flat) and len(DATE_RE.findall(flat)) >= 4 and (
                pending_text or looks_like_season_text(flat) or COLUMN_MAJOR_RE.search(flat)
                or len(DATE_RE.findall(flat)) >= 10):
            pending_text.append((c, stripped))
            continue
        flush_text()
        emit(kind, stripped, page, fname)

    flush_text()
    return out


# ----------------------------------------------------------------------------
# PDF -> DoclingDocument
# ----------------------------------------------------------------------------
def convert_pdf(pdf: Path, args):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, PictureDescriptionApiOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = args.ocr
    opts.do_table_structure = True
    if not args.no_images:
        opts.do_picture_description = True
        opts.enable_remote_services = True  # required for API-based picture description
        opts.picture_description_options = PictureDescriptionApiOptions(
            url=f"{args.ollama.rstrip('/')}/v1/chat/completions",
            params={"model": args.vision_model},
            prompt=PICTURE_PROMPT,
            timeout=args.timeout,
        )

    converter = DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})
    kwargs = {}
    if args.pages:
        start, _, end = args.pages.partition("-")
        kwargs["page_range"] = (int(start), int(end or start))
    return converter.convert(str(pdf), **kwargs).document


# ----------------------------------------------------------------------------
# PrivateGPT ingestion
# ----------------------------------------------------------------------------
def ingest(chunks: list[dict], base_url: str, prefix: str, collection: str | None, start_at: int) -> None:
    url = f"{base_url.rstrip('/')}/v1/artifacts/ingest"
    for i in range(start_at, len(chunks)):
        c = chunks[i]
        # The server checks that file_name matches the content type. Each chunk is
        # plain text, so name it .txt and keep the PDF name in "source_file".
        meta = dict(c["metadata"])
        meta["source_file"] = meta.get("file_name", "")
        meta["file_name"] = f"{prefix}_{i:05d}.txt"
        body = {
            "input": {"type": "text", "value": c["text"]},
            "artifact": f"{prefix}_{i:05d}",
            "metadata": meta,
        }
        if collection:
            body["collection"] = collection
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        try:
            urllib.request.urlopen(req, timeout=600).read()
        except urllib.error.HTTPError as e:
            detail = e.read()[:400].decode(errors="replace")
            sys.exit(f"\nChunk {i} failed: HTTP {e.code}: {detail}\nFix the cause, then resume with --start-at {i}")
        except Exception as e:  # connection refused, timeout, ...
            sys.exit(f"\nChunk {i} failed: {e}\nFix the cause, then resume with --start-at {i}")
        print(f"ingested {i + 1}/{len(chunks)}", end="\r", flush=True)
    print(f"\nIngested {len(chunks) - start_at} chunks into {base_url}")


# ----------------------------------------------------------------------------
def print_report(report: dict) -> None:
    tables = report.get("season_tables", [])
    if tables:
        by_src = Counter(src for _, src, _ in tables)
        print(f"Season tables rebuilt: {len(tables)} ({sum(n for *_, n in tables)} rows; "
              f"from PDF positions: {by_src.get('pdf', 0)}, from text: {by_src.get('text', 0)})")
    if report.get("rows_from_text"):
        print(f"Extra rows recovered from paragraph text: {sum(n for _, n in report['rows_from_text'])}")
    if report.get("duplicate_rows_dropped"):
        print(f"Duplicate season rows dropped: {report['duplicate_rows_dropped']}")
    pages = sorted(report.get("unparsed_pages", set()), key=str)
    if pages:
        print(f"WARNING: season tables on pages {', '.join(map(str, pages))} could not be rebuilt "
              f"and were left out (use --keep-unparsed to keep the raw text).", file=sys.stderr)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("pdf", nargs="?", type=Path, help="PDF to parse")
    p.add_argument("--from-jsonl", type=Path, help="skip parsing; load chunks from this file")
    p.add_argument("--repair", type=Path, help="rewrite a chunks file made by the old script (needs --out)")
    p.add_argument("--out", type=Path, help="chunks file (default: <pdf name>.chunks.jsonl)")
    p.add_argument("--pages", help="page range to parse, e.g. 1-5 (good for a first test)")
    p.add_argument("--no-images", action="store_true", help="do not describe pictures")
    p.add_argument("--vision-model", default="qwen2.5vl:3b", help="Ollama vision model (default: %(default)s)")
    p.add_argument("--ollama", default="http://localhost:11434", help="Ollama base URL")
    p.add_argument("--timeout", type=int, default=180, help="seconds per picture description")
    p.add_argument("--ocr", action="store_true", help="OCR scanned or bitmap text (slower)")
    p.add_argument("--max-chars", type=int, default=DEFAULT_MAX_CHARS)
    p.add_argument(
        "--skip-sections",
        default=r"table of contents|^contents$|^index$",
        help="regex; content under matching headings is dropped (default: %(default)s; '' keeps all)",
    )
    p.add_argument("--banner", default=DEFAULT_BANNER_RE,
                   help="regex for headings that are banners, in addition to ALL-CAPS ones (default: %(default)s)")
    p.add_argument("--pdf", type=Path, dest="repair_pdf",
                   help="with --repair: rebuild season tables from this PDF (pdfplumber; Docling not needed)")
    p.add_argument("--keep-unparsed", action="store_true",
                   help="keep season tables that could not be rebuilt (content_type table_unparsed)")
    p.add_argument("--ingest", action="store_true", help="send chunks to PrivateGPT")
    p.add_argument("--privategpt", default="http://localhost:8080", help="PrivateGPT base URL")
    p.add_argument("--collection", help="PrivateGPT collection (optional)")
    p.add_argument("--prefix", help="artifact name prefix (default: derived from file name)")
    p.add_argument("--start-at", type=int, default=0, help="resume ingestion at this chunk index")
    args = p.parse_args()

    report: dict = {}
    if args.repair:
        if not args.out:
            p.error("--repair needs --out (the input file is never overwritten)")
        if args.out.resolve() == args.repair.resolve():
            p.error("--out must differ from the --repair input")
        old = [json.loads(line) for line in args.repair.read_text().splitlines() if line.strip()]
        chunks = repair_chunks(old, args.max_chars, args.banner, args.keep_unparsed, report,
                               pdf_path=args.repair_pdf)
        args.out.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n")
        name = args.repair.name.removesuffix(".chunks.jsonl").removesuffix(".jsonl")
        counts = Counter(c["metadata"]["content_type"] for c in chunks)
        print(f"Repaired {len(old)} -> {len(chunks)} chunks in {args.out}: {dict(counts)}")
    elif args.from_jsonl:
        chunks = [json.loads(line) for line in args.from_jsonl.read_text().splitlines() if line.strip()]
        name = args.from_jsonl.name.removesuffix(".chunks.jsonl").removesuffix(".jsonl")
    elif args.pdf:
        doc = convert_pdf(args.pdf, args)
        chunks = build_chunks(doc, args.pdf.name, args.max_chars, args.skip_sections,
                              pdf_path=args.pdf, banner_re=args.banner,
                              keep_unparsed=args.keep_unparsed, report=report)
        out = args.out or args.pdf.with_suffix(".chunks.jsonl")
        out.write_text("\n".join(json.dumps(c, ensure_ascii=False) for c in chunks) + "\n")
        name = args.pdf.stem
        counts = Counter(c["metadata"]["content_type"] for c in chunks)
        print(f"Wrote {len(chunks)} chunks to {out}: {dict(counts)}")
    else:
        p.error("give a PDF, --repair or --from-jsonl")
    print_report(report)

    if args.ingest:
        prefix = args.prefix or re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        ingest(chunks, args.privategpt, prefix, args.collection, args.start_at)


if __name__ == "__main__":
    main()
