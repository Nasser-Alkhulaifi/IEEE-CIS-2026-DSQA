"""Corpus construction and lexical retrieval.

Three BM25 views of the corpus are kept:
  * chunk  - passages of ~190 words (retrieval unit, reference lists excluded)
  * head   - title (x2) + first ~250 words of every document (title/abstract)
  * full   - bag of words of the whole document (topic-level evidence)
plus surface-form matching of the paper/system names that questions usually
mention ("In the WinStat paper ..."). Document-level evidence is fused into a
document prior that is later combined with LLM relevance judgements.
"""

import math
import os
import re
import time
from collections import Counter, defaultdict

import numpy as np

try:
    from scipy import sparse as _sp
except Exception:  # pragma: no cover
    _sp = None

from dsqa_text import QUERY_STOPWORDS, name_tokens, normalize, quoted_phrases, query_tokens, tokenize

try:
    from rapidfuzz import fuzz as _fuzz  # in the evaluation image

    def _partial_ratio(a, b):
        return float(_fuzz.partial_ratio(a, b))

    def _token_set_ratio(a, b):
        return float(_fuzz.token_set_ratio(a, b))

except Exception:  # pragma: no cover
    import difflib

    def _partial_ratio(a, b):
        if not a or not b:
            return 0.0
        s, l = (a, b) if len(a) <= len(b) else (b, a)
        best = 0.0
        step = max(1, len(s) // 4)
        for k in range(0, max(1, len(l) - len(s) + 1), step):
            best = max(best, difflib.SequenceMatcher(None, s, l[k:k + len(s)]).ratio())
        return 100.0 * best

    def _token_set_ratio(a, b):
        sa, sb = set(a.split()), set(b.split())
        if not sa or not sb:
            return 0.0
        return 100.0 * len(sa & sb) / min(len(sa), len(sb))


# --------------------------------------------------------------------------
# BM25 on a sparse matrix
# --------------------------------------------------------------------------
_LOWER_WORD_RE = re.compile(r"(?<![A-Za-z0-9])[a-z][a-z]{2,}(?![A-Za-z0-9])")

class BM25:
    def __init__(self, token_lists, k1=1.2, b=0.75):
        self.n = len(token_lists)
        self.vocab = {}
        rows, cols, vals = [], [], []
        lens = np.zeros(self.n, dtype=np.float32)
        for i, toks in enumerate(token_lists):
            lens[i] = len(toks)
            if not toks:
                continue
            for t, f in Counter(toks).items():
                j = self.vocab.get(t)
                if j is None:
                    j = len(self.vocab)
                    self.vocab[t] = j
                rows.append(i)
                cols.append(j)
                vals.append(f)
        V = max(1, len(self.vocab))
        rows = np.asarray(rows, dtype=np.int64)
        cols = np.asarray(cols, dtype=np.int64)
        tf = np.asarray(vals, dtype=np.float32)
        avgdl = float(lens[lens > 0].mean()) if (lens > 0).any() else 1.0
        df = np.bincount(cols, minlength=V).astype(np.float32) if len(cols) else np.zeros(V, np.float32)
        self.df = df
        self.idf = np.log1p((self.n - df + 0.5) / (df + 0.5)).astype(np.float32)
        if len(cols):
            denom = tf + k1 * (1.0 - b + b * lens[rows] / avgdl)
            w = self.idf[cols] * tf * (k1 + 1.0) / denom
        else:
            w = tf
        if _sp is not None:
            self.W = _sp.csc_matrix((w, (rows, cols)), shape=(self.n, V), dtype=np.float32)
            self._post = None
        else:  # postings fallback
            self.W = None
            post = defaultdict(list)
            for r, c, x in zip(rows.tolist(), cols.tolist(), w.tolist()):
                post[c].append((r, x))
            self._post = {c: (np.array([p[0] for p in v]), np.array([p[1] for p in v], dtype=np.float32))
                          for c, v in post.items()}

    def score(self, weighted_terms):
        """weighted_terms: dict term -> query weight. Returns dense scores."""
        out = np.zeros(self.n, dtype=np.float32)
        cols, ws = [], []
        for t, w in weighted_terms.items():
            j = self.vocab.get(t)
            if j is not None and w > 0:
                cols.append(j)
                ws.append(w)
        if not cols:
            return out
        if self.W is not None:
            sub = self.W[:, cols]
            out = np.asarray(sub @ np.asarray(ws, dtype=np.float32)).ravel().astype(np.float32)
        else:
            for j, w in zip(cols, ws):
                r, x = self._post[j]
                out[r] += w * x
        return out


_TITLE_CUT_RE = re.compile(r"\s(?:\d+\.?\s*)?(?:Introduction|INTRODUCTION|Abstract|ABSTRACT|Keywords|KEYWORDS|"
                           r"Highlights|HIGHLIGHTS)\b.*$")
_TITLE_JUNK_RE = re.compile(r"\.eps\b|\.ps\b|\.dot\b|template|powerpoint|arxiv:|arial|title style|instructions for|"
                            r"^title\b|preparing contributions|^untitled|^microsoft|^slide", re.I)
_VENUE_TAIL_RE = re.compile(r"\s(?:Fusion Engineering and Design|Nuclear Engineering and Technology|Nuclear Materials "
                            r"and Energy|Nuclear Fusion|Journal of Nuclear Materials|Fusion Science and Technology)\s*$",
                            re.I)


def title_candidates(title):
    """Clean title candidates of a parsed document: the first-page title and the metadata title
    (joined by ' | ' in the parse), each cut before 'Abstract' / '1. Introduction' text that the
    layout analysis may have glued to it, journal names and template/file-name junk removed."""
    out = []
    for cand in (title or "").split(" | "):
        c = _TITLE_CUT_RE.sub("", cand.strip())
        c = _VENUE_TAIL_RE.sub("", c).strip(" .,;:-")
        if not c or _TITLE_JUNK_RE.search(c):
            continue
        words = c.split()
        if len(words) < 3:
            continue
        c = " ".join(words[:30])
        if c.lower() not in [o.lower() for o in out]:
            out.append(c)
    return out


_GREEK_TEX = {"alpha": "α", "beta": "β", "gamma": "γ", "delta": "δ", "epsilon": "ε", "varepsilon": "ε",
              "zeta": "ζ", "eta": "η", "theta": "θ", "kappa": "κ", "lambda": "λ", "mu": "μ", "nu": "ν",
              "xi": "ξ", "pi": "π", "rho": "ρ", "sigma": "σ", "tau": "τ", "phi": "φ", "varphi": "φ",
              "chi": "χ", "psi": "ψ", "omega": "ω", "ell": "ℓ"}
_GREEK_TEX_RE = re.compile(r"\\(" + "|".join(sorted(_GREEK_TEX, key=len, reverse=True)) + r")(?![A-Za-z])")
_GREEK_CHARS = set("αβγδεζηθκλμνξπρστφχψωℓ")
_PHRASE_TOK_RE = re.compile(r"[a-z0-9α-ωℓ]+")


def delatex(text):
    """LaTeX math in a question as the characters a PDF title shows: '$(\\alpha,f)$' -> '(α,f)'."""
    s = _GREEK_TEX_RE.sub(lambda m: _GREEK_TEX[m.group(1)], text or "")
    s = re.sub(r"\\(?:mathcal|mathbf|mathrm|mathit|tilde|hat|bar|text|operatorname)\s*", "", s)
    return s.replace("$", " ").replace("{", "").replace("}", "")


_DEF_VERB = (r"(?:present|presents|presented|propose|proposes|proposed|introduce|introduces|introduced|call|"
             r"calls|called|dub|dubbed|named|term|termed|coin|coined)")


def defines_name(head, nm):
    """True if a document's title/abstract introduces the name ('This paper presents SimCLR: ...',
    'we propose Krum', 'We introduce Bootstrap Your Own Latent (BYOL)')."""
    e = re.escape(nm)
    h = re.sub(r"\s+", " ", head or "")
    return bool(re.search(_DEF_VERB + r"\b[^.;]{0,60}?(?<![A-Za-z0-9])" + e + r"(?![A-Za-z0-9])", h)
                or re.search(r"(?<![A-Za-z0-9])" + e + r"\s*:\s+(?:a|an|the|A|An|The)\b", h))


def phrase_tokens(text):
    return _PHRASE_TOK_RE.findall(normalize(delatex(text)).lower())


def weighted_query(tokens, weight=1.0, cap=2):
    c = Counter(tokens)
    return {t: weight * min(cap, f) for t, f in c.items()}


def merge_queries(*qs):
    out = defaultdict(float)
    for q in qs:
        for t, w in q.items():
            out[t] += w
    return dict(out)


def _norm(x):
    x = np.asarray(x, dtype=np.float32)
    m = float(x.max()) if x.size else 0.0
    if m <= 0:
        return np.zeros_like(x)
    return x / m


# --------------------------------------------------------------------------
# Corpus
# --------------------------------------------------------------------------
class Corpus:
    def __init__(self, parsed_docs):
        t0 = time.time()
        self.docs = []
        self.chunks = []  # dicts: doc, idx (in doc), page, text, is_ref, u0, u1
        self.units = []   # per doc list of (text, page, is_ref)
        chunk_tokens = []
        for d in parsed_docs:
            if not d or not d.get("chunks"):
                continue
            di = len(self.docs)
            start = len(self.chunks)
            for k, c in enumerate(d["chunks"]):
                self.chunks.append({"doc": di, "idx": k, "page": c["page"], "text": c["text"],
                                    "is_ref": bool(c["is_ref"]), "u0": c.get("u0", k), "u1": c.get("u1", k + 1)})
                chunk_tokens.append([] if c["is_ref"] else c["tokens"])
            units = d.get("units") or [(c["text"], c["page"], c["is_ref"]) for c in d["chunks"]]
            if not d.get("units"):
                for k, c in enumerate(self.chunks[start:]):
                    c["u0"], c["u1"] = k, k + 1
            self.units.append(units)
            raw_title = d.get("title") or d.get("name") or ""
            cands = title_candidates(raw_title)
            title = cands[0] if cands else raw_title[:200]
            self.docs.append({"name": d.get("name", ""), "title": title, "titles": cands or [title],
                              "raw_title": raw_title, "head": d.get("head", ""),
                              "start": start, "end": len(self.chunks), "n_pages": d.get("n_pages", 0)})
        self.n_docs = len(self.docs)
        self.chunk_doc = np.array([c["doc"] for c in self.chunks], dtype=np.int64)
        self.is_ref = np.array([c["is_ref"] for c in self.chunks], dtype=bool)
        self.chunk_bm25 = BM25(chunk_tokens, k1=1.2, b=0.75)
        head_tokens, full_tokens = [], []
        for di, d in enumerate(self.docs):
            tt = tokenize(d["title"])
            head_tokens.append(tt + tt + tokenize(d["head"]))
            bag = []
            for k in range(d["start"], d["end"]):
                bag.extend(chunk_tokens[k])
            full_tokens.append(bag)
        self.head_token_sets = [set(h) for h in head_tokens]
        self.full_counts = [Counter(f) for f in full_tokens]
        self.head_bm25 = BM25(head_tokens, k1=1.2, b=0.5)
        self.full_bm25 = BM25(full_tokens, k1=1.5, b=0.5)
        self.doc_titles_low = [normalize(d["title"]).lower() for d in self.docs]
        self.doc_title_cands_low = [[normalize(t).lower() for t in d["titles"]] for d in self.docs]
        self.title_token_sets = [set(tokenize(d["title"][:250], stopwords=QUERY_STOPWORDS,
                                              keep_compounds=False)) for d in self.docs]
        self.title_cand_token_sets = [[set(tokenize(t[:250], stopwords=QUERY_STOPWORDS, keep_compounds=False))
                                       for t in d["titles"]] for d in self.docs]
        self.doc_heads_low = [normalize(d["title"] + " " + d["head"][:600]).lower() for d in self.docs]
        # word sequences of the title candidates, and in how many titles each word occurs
        self.title_phrase_toks = [[phrase_tokens(t[:250]) for t in d["titles"]] for d in self.docs]
        self.title_word_df = Counter(w for tl in self.title_phrase_toks for w in set(x for t in tl for x in t))
        # in how many documents a word is used in lower case: capitalised common words of a
        # question ("Heat Exchanger") are then not mistaken for paper/system names
        lc = Counter()
        for di, d in enumerate(self.docs):
            seen = set()
            for k in range(d["start"], d["end"]):
                if not self.chunks[k]["is_ref"]:
                    seen.update(_LOWER_WORD_RE.findall(self.chunks[k]["text"]))
            lc.update(seen)
        self.lower_df = lc
        # tokens of a whole doc, for estimating sizes
        self.doc_words = [sum(len(u[0].split()) for u in self.units[i] if not u[2]) for i in range(self.n_docs)]
        self.build_time = time.time() - t0

    # ------------------------------------------------------------------
    def doc_prior(self, question, extra_terms=None, title_guess=None, name_filter=True, cov_lock_min=0.75,
                  cov_lock_len=4):
        """Document-level relevance in [0, 1] plus a confidence that the
        question targets one specific document."""
        n = self.n_docs
        if n == 0:
            return np.zeros(0, np.float32), {}
        qt = weighted_query(query_tokens(question))
        if extra_terms:
            qt = merge_queries(qt, extra_terms)
        head = _norm(self.head_bm25.score(qt))
        full = _norm(self.full_bm25.score(qt))

        # names (WinStat, ONB-MACF, SimCLR, Be7 ...) present in title/abstract
        names = [w for w in name_tokens(question)
                 if not (name_filter and w[:1].isupper() and w[1:].islower() and w.isalpha()
                         and self.lower_df.get(w.lower(), 0) >= max(3, 0.05 * n))]
        name_score = np.zeros(n, np.float32)
        used = []
        for nm in names:
            toks = tokenize(nm)
            if not toks:
                continue
            key = max(toks, key=len)
            dfh = sum(1 for s in self.head_token_sets if key in s)
            if dfh == 0 or dfh > max(3, 0.25 * n):
                continue
            w = math.log1p(n / dfh)
            used.append((nm, key, dfh))
            for i in range(n):
                if key in self.head_token_sets[i]:
                    occ = self.full_counts[i].get(key, 0)
                    name_score[i] += w * (1.0 + math.log1p(occ) / 3.0)
        name_n = _norm(name_score)

        # quoted titles (explicit in the question) and the LLM's title guess:
        # fuzzy match against document titles
        fuzzy = np.zeros(n, np.float32)
        for ph in quoted_phrases(question):
            fuzzy = np.maximum(fuzzy, self._title_fuzzy(ph))
        guess = np.zeros(n, np.float32)
        if title_guess and len(title_guess) >= 12:
            guess = self._title_fuzzy(title_guess)

        # unquoted title mentions ("In Dynamic Behavior of Fuzzy Cognitive Maps, ..."):
        # share of a title's content words that occur in the question
        qset = set(tokenize(question, stopwords=QUERY_STOPWORDS, keep_compounds=False))
        cov = np.zeros(n, np.float32)
        cov_lock = np.zeros(n, np.float32)
        for i in range(n):
            for ts in self.title_cand_token_sets[i] or [self.title_token_sets[i]]:
                if len(ts) >= 4:
                    c = len(ts & qset) / len(ts)
                    if c >= 0.5:
                        cov[i] = max(cov[i], (c - 0.5) / 0.5)
                    if c >= cov_lock_min and len(ts) >= cov_lock_len:  # (nearly) the whole title is in the question
                        cov_lock[i] = max(cov_lock[i], (c - 0.5) / 0.5)

        prior = 0.40 * head + 0.30 * full + 0.20 * name_n + 0.35 * np.maximum(fuzzy, cov) + 0.25 * guess
        prior = _norm(prior)
        order = np.argsort(-prior)
        fuzzy = np.maximum(fuzzy, cov_lock)
        info = {"names": used, "fuzzy_max": float(fuzzy.max()) if n else 0.0,
                "fuzzy_doc": int(np.argmax(fuzzy)) if n and fuzzy.max() > 0 else -1,
                "guess_max": float(guess.max()) if n else 0.0,
                "guess_doc": int(np.argmax(guess)) if n and guess.max() > 0 else -1,
                "name_max": float(name_score.max()) if n else 0.0}
        if n >= 2:
            info["margin"] = float(prior[order[0]] - prior[order[1]])
        else:
            info["margin"] = 1.0
        info["top_doc"] = int(order[0])
        return prior, info

    def _title_fuzzy(self, phrase):
        out = np.zeros(self.n_docs, np.float32)
        p = normalize(phrase).lower().strip()
        if len(p) < 8:
            return out
        for i in range(self.n_docs):
            best = 0.0
            for t in self.doc_title_cands_low[i] or [self.doc_titles_low[i]]:
                if not t:
                    continue
                s = _token_set_ratio(p, t)
                if len(p) <= len(t) + 10:
                    s = max(s, _partial_ratio(p, t))
                best = max(best, s)
            if best >= 70:
                out[i] = (best - 70.0) / 30.0
        return out

    def anchor_doc(self, question, title_guess=None):
        """The document a question explicitly identifies, from the question text alone (no
        retrieval evidence, so passages of near-duplicate distractor papers cannot overrule it):
          * (nearly) its whole cleaned title appears in the question (or in a quoted phrase),
          * a paper-defining name of the question opens its title ("Mamba: ...",
            "WinStat: ...") or is given in parentheses in it ("... (ONB-MACF): ..."),
          * the LLM's guess of the paper title matches its title closely.
        Returns (doc index or None, reason)."""
        n = self.n_docs
        if n == 0:
            return None, ""
        qn = normalize(question)
        qset = set(query_tokens(question))
        # (1) title coverage
        cov = np.zeros(n, np.float32)
        for i in range(n):
            for ts in self.title_cand_token_sets[i]:
                if len(ts) >= 5:          # short generic titles are matched by chance
                    c = len(ts & qset) / len(ts)
                    # titles of 5 content words must be (almost) entirely in the question
                    need = 0.8 if len(ts) >= 6 else 0.95
                    cov[i] = max(cov[i], c if c >= need else 0.0)
        order = np.argsort(-cov)
        if cov[order[0]] > 0 and (n == 1 or cov[order[1]] <= cov[order[0]] - 0.15):
            return int(order[0]), f"title-coverage {cov[order[0]]:.2f}"
        # (2) paper-defining names
        hits = {}
        for nm in name_tokens(question):
            if len(nm) < 3:
                continue
            # the name opens the title ("Mamba: ...", "REVEL framework ...") or is defined in
            # parentheses in it ("... counterfactuals (ONB-MACF): ...")
            pat = re.compile(r"^\W*" + re.escape(nm) + r"(?![A-Za-z0-9+])|\(\s*" + re.escape(nm) + r"\s*\)", re.I)
            docs_with = [i for i in range(n) if any(pat.search(t) for t in self.docs[i]["titles"])]
            # a facility/common name used in many titles does not identify one paper
            in_titles = sum(1 for i in range(n)
                            if any(re.search(r"(?<![A-Za-z0-9])" + re.escape(nm) + r"(?![A-Za-z0-9+])", t, re.I)
                                   for t in self.docs[i]["titles"]))
            if len(docs_with) == 1 and in_titles <= 2:
                hits[docs_with[0]] = nm
        if len(hits) == 1:
            d, nm = next(iter(hits.items()))
            return d, f"name '{nm}' defines the title"
        # (2a) a method name the question uses that exactly one document introduces in its title or
        # abstract (SimCLR, Krum, LIME are not words of their papers' titles); names also used as
        # ordinary lower-case words or found in several titles are skipped
        defd = {}
        for nm in set(name_tokens(question)):
            if len(nm) < 3 or self.lower_df.get(nm.lower(), 0) >= 3:
                continue
            in_titles = sum(1 for i in range(n)
                            if any(re.search(r"(?<![A-Za-z0-9])" + re.escape(nm) + r"(?![A-Za-z0-9+])", t, re.I)
                                   for t in self.docs[i]["titles"]))
            if in_titles > 2:
                continue
            ds = [i for i in range(n) if defines_name(self.docs[i]["title"] + " " + self.docs[i]["head"][:2500], nm)]
            if len(ds) == 1:
                defd[ds[0]] = nm
        if len(defd) == 1:
            d, nm = next(iter(defd.items()))
            return d, f"name '{nm}' introduced in its abstract"
        # (2b) a distinctive phrase of the question found in exactly one title, e.g. the concept a
        # paper is named after ("(α,f)-Byzantine resilience"): longest common word run with a title,
        # holding a math symbol or at least three words that occur in at most two titles
        d, ph = self._title_phrase(question)
        if d is not None:
            return d, f"title phrase '{ph}'"
        # (3) quoted phrase or LLM title guess matching a title closely
        best, reason = None, ""
        for ph, tag in [(ph, "quoted") for ph in quoted_phrases(question)] + (
                [(title_guess, "title-guess")] if title_guess and len(title_guess) >= 12 else []):
            f = self._title_fuzzy(ph)
            o = np.argsort(-f)
            if f[o[0]] >= 0.8 and (n == 1 or f[o[1]] <= f[o[0]] - 0.2):
                best, reason = int(o[0]), f"{tag} {f[o[0]]:.2f}"
                break
        return best, reason

    def _title_phrase(self, question):
        qt = phrase_tokens(question)
        if len(qt) < 2:
            return None, ""
        stop = QUERY_STOPWORDS
        runs = []
        for i in range(self.n_docs):
            best = (0, [])
            for tt in self.title_phrase_toks[i]:
                prev = [0] * (len(tt) + 1)
                for a in range(1, len(qt) + 1):
                    cur = [0] * (len(tt) + 1)
                    for b in range(1, len(tt) + 1):
                        if qt[a - 1] == tt[b - 1]:
                            cur[b] = prev[b - 1] + 1
                            if cur[b] > best[0]:
                                best = (cur[b], qt[a - cur[b]:a])
                    prev = cur
            run = best[1]
            content = [w for w in run if w not in stop and not w.isdigit()
                       and (len(w) > 1 or w in _GREEK_CHARS)]
            if len(content) < 2:
                continue
            symbol = any(ch in _GREEK_CHARS for w in content for ch in w)
            rare = [w for w in content if self.title_word_df.get(w, 0) <= 2]
            if (symbol and len(rare) >= 1) or len(rare) >= 3:
                runs.append((len(content), i, " ".join(run)))
        if not runs:
            return None, ""
        runs.sort(key=lambda r: -r[0])
        if len(runs) > 1 and runs[1][0] >= runs[0][0]:
            return None, ""
        return runs[0][1], runs[0][2]

    # ------------------------------------------------------------------
    def lexical(self, question, expansion_text=None):
        q = weighted_query(query_tokens(question), 1.0)
        s = _norm(self.chunk_bm25.score(q))
        if expansion_text:
            e = weighted_query(query_tokens(expansion_text), 1.0, cap=1)
            # don't let expansion re-weight question terms
            e = {t: w for t, w in e.items() if t not in q}
            s = s + 0.5 * _norm(self.chunk_bm25.score(e))
        s[self.is_ref] = 0.0
        return _norm(s)

    def candidates(self, lex, prior, k_global=48, k_per_doc=8, n_docs=3):
        if len(self.chunks) == 0:
            return []
        pre = lex + 0.30 * prior[self.chunk_doc]
        pre[self.is_ref] = -1.0
        k = min(k_global, len(pre))
        top = np.argpartition(-pre, k - 1)[:k]
        cand = set(int(i) for i in top if pre[i] > 0)
        for d in np.argsort(-prior)[:n_docs]:
            d = int(d)
            if prior[d] <= 0:
                continue
            s, e = self.docs[d]["start"], self.docs[d]["end"]
            sub = lex[s:e].copy()
            sub[self.is_ref[s:e]] = -1
            kk = min(k_per_doc, e - s)
            if kk <= 0:
                continue
            best = np.argsort(-sub)[:kk]
            for b in best:
                if sub[b] > 0:
                    cand.add(s + int(b))
        cand = sorted(cand, key=lambda i: -pre[i])
        return cand

    # ------------------------------------------------------------------
    def span_text(self, doc, u0, u1):
        units = self.units[doc]
        parts = [u[0] for u in units[u0:u1] if not u[2]]
        return "\n".join(parts)

    def doc_full_text(self, doc):
        units = self.units[doc]
        out, last_page = [], None
        for (t, p, r) in units:
            if r:
                continue
            if p != last_page:
                out.append(f"[page {p}]")
                last_page = p
            out.append(t)
        return "\n".join(out)


# --------------------------------------------------------------------------
# Fuzzy (Choquet) fusion of evidence
# --------------------------------------------------------------------------
# Criteria: 0 = LLM relevance judgement, 1 = lexical match, 2 = document prior.
# The fuzzy measure encodes that LLM relevance is the dominant criterion,
# that agreement between the LLM and the document prior is synergistic
# (super-additive) and that lexical and document evidence are partly
# redundant (sub-additive).
_MU = {
    frozenset(): 0.0,
    frozenset([0]): 0.60,
    frozenset([1]): 0.15,
    frozenset([2]): 0.20,
    frozenset([0, 1]): 0.72,
    frozenset([0, 2]): 0.88,
    frozenset([1, 2]): 0.30,
    frozenset([0, 1, 2]): 1.0,
}


def choquet(values, mu=_MU):
    idx = sorted(range(len(values)), key=lambda i: values[i])
    total, prev = 0.0, 0.0
    remaining = set(range(len(values)))
    for i in idx:
        v = values[i]
        total += (v - prev) * mu[frozenset(remaining)]
        prev = v
        remaining.discard(i)
    return total
