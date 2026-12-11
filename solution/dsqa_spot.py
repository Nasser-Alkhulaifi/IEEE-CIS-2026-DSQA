"""Key-statement spotlight (v9).

The evidence given to the model is long (up to ~20k tokens), and the model often answers from the general
gist of the excerpts instead of the one sentence that states the answer (the value for the exact system, the
method used, the purpose given by the authors). The spotlight ranks every sentence of the assembled evidence
by its similarity to the question (dense embedding of the bundled retriever + BM25 over the sentences) and
repeats the closest few, verbatim and with their document number, right before the question. Nothing is
removed from the evidence; the statements are only a pointer, and the prompt asks the model to verify them.
"""
import math
import re
from collections import Counter

import numpy as np

_STOP = set("""a an the and or of to in on for with by from at as is are was were be been being this that these
those it its which who whom whose what when where why how than then there here such can could may might will would
shall should do does did not no nor so if into over under about between both each other more most also only same
any all some we our they their them he she his her you your i me my one paper authors""".split())
_HDR = re.compile(r"^###\s+(?:Document\s+(\d+)|Additional document)", re.I)
_PAGE = re.compile(r"^\[(?:p|pp)\.[^\]]*\]$")
_CONN = re.compile(r"^(?:Thus|Therefore|Hence|This|These|That|It|They|Such|So|Consequently|As a result|In this way|"
                   r"To this end|For this reason|Accordingly|Then|Here|However|Instead)\b")
_CAUSAL_Q = re.compile(r"\b(?:why|how|purpose|reason|explain|role|motivat\w*|what makes|what causes|rationale)\b", re.I)
_CAUSAL_S = re.compile(r"\b(?:because|since|due to|in order to|so that|to avoid|to prevent|to ensure|to allow|thus|"
                       r"therefore|hence|reason|purpose|cannot|allows?|enables?|used to|is used|are used|was used|"
                       r"were used|computed|calculated|obtained|determined|estimated|designed to|aims? to)\b", re.I)
_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"“])")
_ABBR = re.compile(r"(?:\b(?:Fig|Figs|Eq|Eqs|Ref|Refs|Sec|Secs|No|Nos|Vol|vs|cf|approx|resp|Tab|Chap|al|e\.g|i\.e|"
                   r"Dr|Prof|Inc|Ltd|Co|Corp|St|Mr|Ms|ca)\.)$", re.I)
_NUM = re.compile(r"^[\(\[]?[-+−]?\d[\d.,]*%?[\)\],;:.]*$")
_WORD = re.compile(r"^[\(\[\"“]?[A-Za-z][A-Za-z\-'’]+[.,;:)\]\"”]*$")


def _toks(text):
    return [w for w in re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower().replace("‐", "-"))
            if w not in _STOP and (len(w) > 1 or w.isdigit())]


def _junk(s):
    """Figure residue, author/affiliation lists, formula debris: few real words among the non-numeric tokens."""
    w = [t for t in s.split() if not _NUM.match(t)]
    if len(w) < 4:
        return True
    return sum(1 for t in w if _WORD.match(t)) < 0.5 * len(w)


def _sentences(text):
    parts = _SPLIT.split(text)
    out = []
    for p in parts:
        if out and _ABBR.search(out[-1]):
            out[-1] = out[-1] + " " + p
        else:
            out.append(p)
    return out


def split_statements(context, max_words=60):
    """List of dicts {doc, span, pos, text} for the kept sentences, in reading order, and a map
    (span, pos) -> raw sentence text (kept or not) for joining a sentence with its predecessor."""
    kept, raw = [], {}
    buf, doc, span = [], "?", 0

    def flush():
        nonlocal span
        if not buf:
            return
        text = re.sub(r"\s+", " ", " ".join(buf)).strip()
        buf.clear()
        text = re.sub(r"\[(?:page|p\.|pp\.)\s*[\d\-– ]+\]\s*", "", text)
        for pos, s in enumerate(_sentences(text)):
            w = s.split()
            if len(w) > max_words:
                s = " ".join(w[:max_words]) + " …"
            ok = len(w) >= 6 and not _junk(s)
            raw[(span, pos)] = s if ok else None
            if ok:
                kept.append({"doc": doc, "span": span, "pos": pos, "text": s})
        span += 1

    for line in context.split("\n"):
        st = line.strip()
        m = _HDR.match(st)
        if m:
            flush()
            doc = m.group(1) or "additional"
            continue
        if _PAGE.match(st):
            flush()
            continue
        if st:
            buf.append(st)
    flush()
    return kept, raw


def _dense_scores(embedder, question, texts, log=None):
    try:
        model = getattr(embedder, "model", embedder)
        qp = getattr(embedder, "qprefix", "")
        dp = getattr(embedder, "dprefix", "")
        q = model.encode([qp + question], normalize_embeddings=True, convert_to_numpy=True)
        e = model.encode([dp + t for t in texts], batch_size=128, normalize_embeddings=True,
                         convert_to_numpy=True, show_progress_bar=False)
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        sc = np.asarray(e, dtype=np.float32) @ q
        if sc.shape == (len(texts),) and np.isfinite(sc).all():
            return [float(x) for x in sc]
    except Exception as ex:  # noqa
        if log:
            log(f"[spot] dense scoring failed: {type(ex).__name__}: {ex}")
    return None


def spotlight(question, context, embedder=None, k=6, log=None, window=0):
    """Return the key-statement block (str) or '' if nothing useful."""
    S, raw = split_statements(context)
    n = len(S)
    if n < 8:
        return ""
    texts = [s["text"] for s in S]
    toks = [_toks(t) for t in texts]
    df = Counter(w for tt in toks for w in set(tt))
    qt = set(_toks(question))
    avg = sum(len(t) for t in toks) / max(1, n)
    lex = []
    for tt in toks:                                   # BM25 over the sentences of this context
        tf = Counter(tt)
        lex.append(sum(math.log(1 + (n - df[w] + 0.5) / (df[w] + 0.5)) * tf[w] * 2.2 /
                       (tf[w] + 1.2 * (0.25 + 0.75 * len(tt) / max(avg, 1e-6))) for w in qt if w in tf))
    dense = _dense_scores(embedder, question, texts, log) if embedder is not None else None

    def norm(v):
        lo, hi = min(v), max(v)
        return [0.0] * len(v) if hi <= lo else [(x - lo) / (hi - lo) for x in v]

    if dense is None:
        score = norm(lex)
        eligible = [i for i in range(n) if lex[i] > 0]
    else:
        score = [0.65 * a + 0.35 * b for a, b in zip(norm(dense), norm(lex))]
        eligible = list(range(n))
    if _CAUSAL_Q.search(question):
        score = [s + (0.05 if _CAUSAL_S.search(t) else 0.0) for s, t in zip(score, texts)]
    order = sorted(eligible, key=lambda i: -score[i])

    chosen = []                                      # [doc, key, text]

    def keyof(t):
        return " " + re.sub(r"\W+", " ", t.lower()).strip() + " "

    for i in order:
        if len(chosen) >= k:
            break
        s = S[i]
        text = s["text"]
        prev = raw.get((s["span"], s["pos"] - 1))
        nxt = raw.get((s["span"], s["pos"] + 1))
        if prev and (window > 0 or _CONN.match(text)):
            text = prev + " " + text
        if nxt and window > 0:
            text = text + " " + nxt
        key = keyof(text)
        dup = False
        for c in chosen:
            if key in c[1]:                           # already covered by a chosen statement
                dup = True
                break
            if c[1] in key:                           # extends a chosen statement: replace it
                c[1], c[2] = key, text
                dup = True
                break
        if not dup:
            chosen.append([s["doc"], key, text])
    if not chosen:
        return ""
    lines = []
    for doc, _, text in chosen:
        label = ("[Additional document] " if doc == "additional" else "" if doc == "?" else f"[Document {doc}] ")
        lines.append(f"- {label}{text}")
    return ("<key_statements>\n(The sentences of the excerpts that are closest to the question, copied verbatim. "
            "Check them first, but verify them against the excerpts: a statement may concern a different "
            "system, condition or design version than the one the question asks about.)\n"
            + "\n".join(lines) + "\n</key_statements>")


# Question-type gate (v10). The spotlight helps when the answer is an explanation the paper states somewhere
# (why / purpose / mechanism / method / comparison); for value, fact and prediction questions it can pull the
# answer towards a highlighted statement before the premise and the exact conditions are checked, so those
# questions are answered exactly as without it.
_EXPLAIN = re.compile(r"\b(why|purpose|reason|reasons|rationale|role of|explain\w*|motivat\w*|differen\w*|compar\w*|"
                      r"contrast\w*|advantage\w*|benefit\w*|what makes|how does|how do|how is|how are|how can|"
                      r"how did|how was|how were)\b", re.I)
_NUMERIC = re.compile(r"\b(how many|how much|how long|how large|how high|how low|how often|how far|calculate\w*|"
                      r"compute\w*|what (?:is|was|are|were) the (?:value|temperature|number|size|duration|rate|ratio|"
                      r"volume|mass|pressure|flow|energy|current|power|length|width|height))\b", re.I)


def explanatory(question):
    return bool(_EXPLAIN.search(question or "")) and not _NUMERIC.search(question or "")

