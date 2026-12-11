"""PDF -> cleaned, chunked text.

PyMuPDF (in the evaluation image) is the primary extractor: it is ~50x faster
than Docling and keeps paragraph blocks.  pypdf is used as a fallback for any
file PyMuPDF cannot read.  Everything here runs inside worker processes, so it
must be importable at module level and must never raise.
"""

import os
import re
import time
from collections import Counter

from dsqa_text import normalize, tokenize

MAX_PAGES = 600
TABLE_TIME_PER_DOC = 8.0  # seconds of find_tables() per document at most
TABLE_MARK = "[Table (structured extraction)]"
_TABLE_CAP_RE = re.compile(r"^\s*(Table|TABLE|Tab\.)\s*[0-9IVXL]+[.:\s]")
TARGET_WORDS = 190     # chunk size target (~260 Olmo tokens)
MAX_WORDS = 280
OVERLAP_WORDS = 45

_WS_RE = re.compile(r"[ \t  -​]+")
_REF_HEAD_RE = re.compile(
    r"^\s*(?:\d+\.?\s*|[IVX]+\.?\s*)?(references|bibliography|literature cited|references and notes|works cited)\s*:?\s*$",
    re.I,
)
_APPENDIX_HEAD_RE = re.compile(
    r"^\s*(?:appendix|appendices|supplementary|supplemental material|a\s+proofs?|a\.\s+\w|a\s+[A-Z][a-z]+)", re.I
)
_PAGE_NUM_RE = re.compile(r"^\s*(?:page\s*)?\d{1,4}(?:\s*(?:/|of)\s*\d{1,4})?\s*$", re.I)


# --------------------------------------------------------------------------
# Extraction back-ends
# --------------------------------------------------------------------------
def _clean_block(t: str) -> str:
    t = normalize(t)
    t = t.replace("\r", "\n")
    # join hyphenated line breaks that survived, then lines inside a block
    t = re.sub(r"(\w)-\n(\w)", r"\1\2", t)
    t = re.sub(r"\s*\n\s*", " ", t)
    t = _WS_RE.sub(" ", t).strip()
    return t


def _extract_pymupdf(path):
    try:
        import pymupdf as fitz  # PyMuPDF >= 1.24
    except Exception:
        import fitz  # type: ignore
    flags = 0
    for name in ("TEXT_PRESERVE_WHITESPACE", "TEXT_MEDIABOX_CLIP", "TEXT_DEHYPHENATE", "TEXT_USE_CID_FOR_UNKNOWN_UNICODE"):
        flags |= int(getattr(fitz, name, 0))
    doc = fitz.open(path)
    pages = []  # list of list of (text, y0_rel, y1_rel)
    title_font = ""
    try:
        meta_title = (doc.metadata or {}).get("title") or ""
    except Exception:
        meta_title = ""
    n = min(len(doc), MAX_PAGES)
    table_time = [0.0]
    for pno in range(n):
        page = doc[pno]
        try:
            h = float(page.rect.height) or 1.0
            blocks = page.get_text("blocks", flags=flags)
        except Exception:
            pages.append([])
            continue
        items = []
        for b in blocks:
            if len(b) < 7 or b[6] != 0:
                continue
            txt = _clean_block(b[4])
            if txt:
                items.append((txt, b[1] / h, b[3] / h))
        # structured copy of tables (rows kept together) for pages with a table caption
        if table_time[0] < TABLE_TIME_PER_DOC and hasattr(page, "find_tables"):
            if any(_TABLE_CAP_RE.match(t) for (t, _, _) in items):
                t1 = time.time()
                try:
                    for md in _tables_markdown(page):
                        items.append((md, 0.5, 0.5))
                except Exception:
                    pass
                table_time[0] += time.time() - t1
        pages.append(items)
        if pno == 0:
            try:
                title_font = _title_from_dict(page.get_text("dict", flags=flags), h)
            except Exception:
                title_font = ""
    doc.close()
    return pages, title_font, meta_title


def _tables_markdown(page, max_tables=4, max_chars=5000):
    out = []
    tabs = page.find_tables()
    for t in list(getattr(tabs, "tables", []) or [])[:max_tables]:
        try:
            if getattr(t, "row_count", 0) < 2 or getattr(t, "col_count", 0) < 2:
                continue
            md = t.to_markdown(clean=False)
        except Exception:
            continue
        md = normalize(md or "").strip()
        if not md or sum(c.isalnum() for c in md) < 20:
            continue
        lines = [re.sub(r"[ \t]+", " ", l).strip() for l in md.split("\n")]
        lines = [l for l in lines if l and not re.fullmatch(r"[|\-: ]+", l)]
        out.append(TABLE_MARK + "\n" + "\n".join(lines)[:max_chars])
    return out


def _join_spans(spans):
    """Join the spans of one line. Small-caps words are split into adjacent spans
    (no gap: concatenate), while some PDFs put every word in its own span without
    space characters (visible gap: insert a space)."""
    out, prev = "", None
    for s in spans:
        t = s.get("text") or ""
        if prev is not None and out and not out[-1].isspace() and t and not t[0].isspace():
            try:
                pb, cb = prev.get("bbox", (0, 0, 0, 0)), s.get("bbox", (0, 0, 0, 0))
                size = max(float(prev.get("size", 0) or 0), float(s.get("size", 0) or 0), 1.0)
                if float(cb[0]) - float(pb[2]) > 0.12 * size:
                    out += " "
            except Exception:
                out += " "
        out += t
        prev = s
    return out


def _title_from_dict(d, h):
    """Title = the page-1 lines (top 55 %) set in the largest font. Spans are
    aggregated per line so that small-caps titles (ZERODIFF: SOLIDIFIED ...)
    are recovered as whole words."""
    lines = []
    for b in d.get("blocks", []):
        for l in b.get("lines", []):
            dr = l.get("dir", (1, 0))
            try:
                if abs(float(dr[1])) > 0.1:  # rotated text, e.g. the arXiv side stamp
                    continue
            except Exception:
                pass
            spans = [s for s in l.get("spans", []) if (s.get("text") or "").strip()]
            if not spans:
                continue
            text = _join_spans(spans).strip()
            if not text or re.match(r"^arXiv:\s*\d", text):
                continue
            size = max(float(s.get("size", 0)) for s in spans)
            y0 = min(s.get("bbox", (0, 0, 0, 0))[1] for s in spans) / h
            lines.append((size, y0, text))
    cand = [x for x in lines if x[1] < 0.55 and sum(c.isalpha() for c in x[2]) >= 3]
    if not cand:
        return ""
    big = max(x[0] for x in cand)
    parts = [x[2] for x in cand if x[0] >= big - 0.6][:6]
    title = normalize(" ".join(parts))
    title = _WS_RE.sub(" ", title).strip()
    return title[:300]


def _extract_pypdf(path):
    from pypdf import PdfReader

    reader = PdfReader(path)
    meta_title = ""
    try:
        if reader.metadata and reader.metadata.title:
            meta_title = str(reader.metadata.title)
    except Exception:
        pass
    pages = []
    for i, page in enumerate(reader.pages):
        if i >= MAX_PAGES:
            break
        try:
            raw = page.extract_text() or ""
        except Exception:
            raw = ""
        raw = normalize(raw)
        # pypdf gives lines; rebuild paragraphs on blank lines / sentence ends
        lines = [l.strip() for l in raw.split("\n")]
        paras, cur = [], []
        for ln in lines:
            if not ln:
                if cur:
                    paras.append(" ".join(cur))
                    cur = []
                continue
            cur.append(ln)
            if ln.endswith((".", ":", "?", "!")) and len(" ".join(cur)) > 400:
                paras.append(" ".join(cur))
                cur = []
        if cur:
            paras.append(" ".join(cur))
        nparas = max(1, len(paras))
        items = []
        for k, p in enumerate(paras):
            p = re.sub(r"(\w)- (\w)", r"\1\2", p)
            p = _WS_RE.sub(" ", p).strip()
            if p:
                items.append((p, k / nparas, (k + 1) / nparas))
        pages.append(items)
    # pypdf has no font information: take the first line(s) of page 1
    title = ""
    try:
        first_lines = [l.strip() for l in normalize(reader.pages[0].extract_text() or "").split("\n") if l.strip()]
        for l in first_lines[:3]:
            if re.match(r"^(arxiv|doi|http|www\.|journal|vol\.|proceedings)", l, re.I):
                continue
            title = (title + " " + l).strip()
            if len(title.split()) >= 6:
                break
    except Exception:
        pass
    if not title and pages and pages[0]:
        title = " ".join(pages[0][0][0].split()[:16])
    return pages, title[:250], meta_title


# --------------------------------------------------------------------------
# Cleaning: running headers/footers, reference lists
# --------------------------------------------------------------------------
def _sig(t):
    return re.sub(r"[\d\W_]+", " ", t.lower()).strip()[:80]


def _remove_headers_footers(pages):
    npg = len(pages)
    if npg < 3:
        return pages
    cnt = Counter()
    for items in pages:
        seen = set()
        for (t, y0, y1) in items:
            if len(t) <= 160 and (y0 < 0.1 or y1 > 0.9):
                s = _sig(t)
                if s and s not in seen:
                    seen.add(s)
                    cnt[s] += 1
    thr = max(3, int(0.3 * npg))
    rep = {s for s, c in cnt.items() if c >= thr}
    out = []
    for items in pages:
        keep = []
        for (t, y0, y1) in items:
            if _PAGE_NUM_RE.match(t):
                continue
            if len(t) <= 160 and (y0 < 0.1 or y1 > 0.9) and _sig(t) in rep:
                continue
            keep.append((t, y0, y1))
        out.append(keep)
    return out


_CIT_PATTERNS = [
    re.compile(r"\bet al\b"),
    re.compile(r"\b(19|20)\d\d[a-z]?\b"),
    re.compile(r"\b(proc|proceedings|conference|journal|trans|vol|pp|arxiv|doi|preprint|press|ieee|acm|springer|elsevier)\b", re.I),
    re.compile(r"^\s*\[\d+\]"),
    re.compile(r"\b[A-Z]\.\s?[A-Z]?\.?\s?[A-Z][a-z]+,"),
]


def citation_density(text):
    """Rough score in [0, 1+] of how much a span looks like a bibliography."""
    if not text:
        return 0.0
    words = max(1, len(text.split()))
    hits = 0
    for p in _CIT_PATTERNS:
        hits += len(p.findall(text))
    return hits / (words / 12.0)


def _mark_references(flat):
    """flat: list of [text, page, is_ref].  Marks blocks after a 'References'
    heading (in the second half of the document) until an appendix-like
    heading."""
    n = len(flat)
    start = None
    for i in range(n - 1, -1, -1):
        t = flat[i][0]
        if len(t) <= 40 and _REF_HEAD_RE.match(t) and i > 0.35 * n:
            start = i
            break
        # heading glued to the first entry e.g. "References [1] A. Smith ..."
        if i > 0.5 * n and re.match(r"^\s*(references|bibliography)\s+(\[1\]|1\.|\[\w+\d{2}\])", t, re.I):
            start = i
            break
    if start is None:
        return
    for j in range(start, n):
        t = flat[j][0]
        if j > start and (len(t) <= 80 and _APPENDIX_HEAD_RE.match(t)) and citation_density(t) < 0.5:
            break
        flat[j][2] = True


# --------------------------------------------------------------------------
# Chunking
# --------------------------------------------------------------------------
_SENT_SPLIT = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\[])")


def _split_long(text, max_words):
    words = text.split()
    if len(words) <= max_words:
        return [text]
    if text.startswith(TABLE_MARK):
        rows = text.split("\n")
        head = rows[:2]
        out, cur, cw = [], [], 0
        for r in rows[2:]:
            rw = len(r.split())
            if cur and cw + rw > max_words - 20:
                out.append("\n".join(head + cur))
                cur, cw = [], 0
            cur.append(" ".join(r.split()[:max_words]))
            cw += rw
        if cur:
            out.append("\n".join(head + cur))
        return out or [" ".join(words[:max_words])]
    sents = _SENT_SPLIT.split(text)
    out, cur, cw = [], [], 0
    for s in sents:
        sw = len(s.split())
        if sw > max_words:  # no sentence boundary: hard split
            if cur:
                out.append(" ".join(cur))
                cur, cw = [], 0
            ws = s.split()
            for k in range(0, len(ws), max_words):
                out.append(" ".join(ws[k:k + max_words]))
            continue
        if cw + sw > max_words and cur:
            out.append(" ".join(cur))
            cur, cw = [], 0
        cur.append(s)
        cw += sw
    if cur:
        out.append(" ".join(cur))
    return out


def make_units(flat):
    """Split over-long blocks so that every unit fits in a chunk."""
    units = []
    for (t, p, r) in flat:
        for piece in _split_long(t, MAX_WORDS):
            units.append((piece, p, r, len(piece.split())))
    return units


def chunk_units(units):
    """units: list of (text, page, is_ref, n_words) -> list of chunk dicts with
    unit range [u0, u1) so that adjacent chunks can be merged without
    duplicating their overlap."""
    chunks = []
    i = 0
    n = len(units)
    while i < n:
        cw, j = 0, i
        while j < n and (cw < TARGET_WORDS or j == i):
            if j > i and cw + units[j][3] > MAX_WORDS:
                break
            cw += units[j][3]
            j += 1
        text = "\n".join(u[0] for u in units[i:j])
        ref_words = sum(u[3] for u in units[i:j] if u[2])
        chunks.append({"text": text, "page": units[i][1] + 1, "is_ref": ref_words > 0.5 * max(1, cw),
                       "u0": i, "u1": j})
        if j >= n:
            break
        back, bw = j, 0
        while back - 1 > i and bw + units[back - 1][3] <= OVERLAP_WORDS:
            back -= 1
            bw += units[back][3]
        i = back if back > i else j
    for c in chunks:
        if not c["is_ref"] and citation_density(c["text"]) > 0.9:
            c["is_ref"] = True
    return chunks


# --------------------------------------------------------------------------
# Worker entry point
# --------------------------------------------------------------------------
def _choose_title(title_font, meta_title, first_text):
    mt = (meta_title or "").strip()
    bad_meta = (
        len(mt) < 12
        or mt.lower().startswith(("microsoft word", "untitled", "slide", "presentation"))
        or re.search(r"\.(docx?|pdf|tex|dvi)$", mt.lower()) is not None
    )
    tf = (title_font or "").strip()
    bad_font = len(tf) < 10 or tf.lower().startswith(("arxiv", "journal", "proceedings", "contents lists"))
    if not bad_font and not bad_meta and mt.lower() not in tf.lower():
        return f"{tf} | {mt}"[:400]
    if not bad_font:
        return tf
    if not bad_meta:
        return mt
    return (first_text or "")[:200]


def process_pdf(path):
    """Parse one PDF.  Returns a dict; never raises."""
    res = {"path": path, "name": os.path.basename(path), "title": "", "chunks": [], "units": [], "n_pages": 0,
           "error": None, "head": ""}
    pages = None
    errs = []
    for fn in (_extract_pymupdf, _extract_pypdf):
        try:
            pages, title_font, meta_title = fn(path)
            if sum(len(p) for p in pages) == 0:
                errs.append(f"{fn.__name__}: empty")
                pages = None
                continue
            break
        except Exception as e:  # noqa
            errs.append(f"{fn.__name__}: {type(e).__name__}: {e}")
            pages = None
    if pages is None:
        res["error"] = "; ".join(errs)[:500]
        return res
    try:
        res["n_pages"] = len(pages)
        pages = _remove_headers_footers(pages)
        flat = []
        for pno, items in enumerate(pages):
            for (t, y0, y1) in items:
                flat.append([t, pno, False])
        _mark_references(flat)
        first_text = flat[0][0] if flat else ""
        res["title"] = _choose_title(title_font, meta_title, first_text)
        units = make_units(flat)
        chunks = chunk_units(units)
        for c in chunks:
            c["tokens"] = tokenize(c["text"])
        res["chunks"] = chunks
        res["units"] = [(u[0], u[1] + 1, u[2]) for u in units]
        # head: title + first ~250 words of non-reference text (abstract area)
        words, head = 0, []
        for (t, p, r) in flat:
            if r:
                continue
            head.append(t)
            words += len(t.split())
            if words >= 250:
                break
        res["head"] = " ".join(head)[:2500]
    except Exception as e:  # noqa
        res["error"] = f"post: {type(e).__name__}: {e}"
    return res
