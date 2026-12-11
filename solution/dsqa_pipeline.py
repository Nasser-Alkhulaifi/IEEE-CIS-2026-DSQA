"""Question answering pipeline.

  question
    -> (LLM) query expansion: paper title guess, keywords, hypothetical passage
    -> lexical retrieval (BM25 chunks) + document prior (title/abstract, whole
       document, paper-name matching, fuzzy title matching)
    -> (LLM) pointwise relevance judgements P(Yes) for ~50 candidates
    -> Choquet-integral fusion of {LLM relevance, lexical, document prior}
    -> document lock (question about one specific paper -> whole paper or its
       best sections) or multi-document evidence set with neighbour expansion
    -> (LLM) analysis + final answer, only the final answer is returned
Every LLM stage is optional: failures and time pressure degrade gracefully.
"""

import re
import time

import numpy as np

from dsqa_index import choquet
from dsqa_prompts import (ANSWER_PREFIX, ANSWER_SYSTEM, ANSWER_USER, ANSWER_USER_DIRECT, ANSWER_USER_FULL,
                          ANSWER_USER_QUOTE, ANSWER_USER_V3, ANSWER_USER_V3A, AUTHOR_RULE, CHALLENGE_NOTE, QUANTITY_NOTE, QUANTITY_PREFIX, RULE5_END, SOURCE_NOTE, VERIFY_USER,
                          EXPAND_SYSTEM, EXPAND_TITLE_USER, EXPAND_USER, FALLBACK_USER, RERANK_SYSTEM, RERANK_USER,
                          METHOD_RULE, SPOT_FROM, SPOT_TO)

CTX_BUDGET = 12000        # tokens of evidence in multi-document mode
WHOLE_DOC_BUDGET = 20000  # a locked document up to this size is given in full
LOCKED_BUDGET = 14000     # otherwise, budget for its best sections
RERANK_N = 56
RERANK_CHARS = 1500
PER_Q_BUDGET = 52.0       # target average seconds per question (1 h / 50 q and 2 h / 100 q limits)

# Default configuration (can be overridden for experiments with the DSQA_CONFIG
# environment variable, a JSON object with any of these keys).
DEFAULT_CFG = {
    "expand": True,          # v6: full expansion (title guess + keywords + hypothetical passage, as in v2); "title": title guess only (v3-v5)
    "dense": True,           # use the dense index if one was built
    "w_dense": 0.5,          # weight of dense similarity in the first-stage score
    "dense_hyde": True,      # also query the dense index with the hypothetical passage
    "k_global": 48,          # first-stage candidates by hybrid score
    "k_dense": 16,           # extra candidates by dense score alone
    "rerank_n": RERANK_N,    # candidates judged by the LLM
    "lock": True,            # document locking for questions about one paper
    "whole_doc_budget": WHOLE_DOC_BUDGET,
    "locked_budget": LOCKED_BUDGET,
    "ctx_budget": CTX_BUDGET,
    "min_rel_frac": 0.40,
    "max_chunks": 18,        # passages selected in multi-document mode
    "name_filter": True,     # capitalised common words are not paper/system names
    "cov_lock": 0.75,        # title coverage that makes a question "about one paper" (v0 rule; v1 used 0.85)
    "cov_lock_len": 4,       # minimum title length (content words) for that rule (v1 used 5)
    "verify": False,         # second pass checking the draft answer against the evidence
    "author_rule": True,     # answer questions that challenge a paper's choices from the authors' view
    "retry_refusal": True,   # second, broader attempt when the answer says the information is missing
    "answer_style": "quote", # v6: v2 answer writing (evidence-first). Other styles: v3s (capped analysis, then answer) | v3a (short analysis + answer, one call) | v3 (answer-first) | quote (evidence-first analysis) | analysis | full | direct
    "max_new": 1100,         # token cap of the analysis styles
    "v3_max_new": 520,       # token cap of the v3 single call (answers are ~80-250 words)
    "v3a_max_new": 750,      # token cap of the v3a call (analysis ~90 words + answer ~80-180 words)
    "v3s_analysis_tokens": 400,  # cap of the v3s reasoning (~290 words; 220 cut 64 % of the analyses)
    "v3s_answer_tokens": 450,    # cap of the v3s answer (~330 words)
    "source_note": False,    # single-paper note: tested, no gain (one hard question broke), kept off
    "quantity_plan": True,   # quantity questions: structured analysis (stated? inputs, calculation, result)
    "challenge_note": True,  # questions challenging a paper's choice: answer as the authors (defence)
    "single_source": False,  # always read the single most likely source document (soft lock)
    "anchor_lock": True,     # lock to the paper the question explicitly identifies (title / defining name)
    "anchor_fast": True,     # anchored paper that fits whole: skip title guess and LLM passage judgements
    "arith_check": True,     # re-evaluate explicit 'expression = result' statements (dsqa_arith)
    "spotlight": True,       # v9: repeat the sentences closest to the question before it (dsqa_spot)
    "spot_k": 6,
    "spot_gate": True,       # v10: spotlight only for explanatory questions (dsqa_spot.explanatory)
    "key_passages": 0,       # best passages of a locked document repeated right before the question
}


def load_cfg(overrides=None):
    import json
    import os

    cfg = dict(DEFAULT_CFG)
    env = os.environ.get("DSQA_CONFIG")
    if env:
        try:
            cfg.update(json.loads(env))
        except Exception:
            pass
    if overrides:
        cfg.update(overrides)
    return cfg

_TAG_RE = re.compile(r"</?(analysis|answer)>", re.I)
_CHALLENGE_RE = re.compile(
    r"\b(?:unfair|biased|flawed|impractical|not practical|invalid|questionable|unjustified|arbitrary|"
    r"overstat\w*|cherry[- ]pick\w*|confound\w*)\b"
    r"|\b(?:doesn'?t|does not|wouldn'?t|would not|isn'?t|is not|shouldn'?t)\s+(?:this|that|it|the)\b[^?]*\?"
    r"|\bshould\b[^?]{0,80}\b(?:be included|be added|have been|include|add)\b"
    r"|\bwhy (?:not|didn'?t|did the authors not)\b", re.I)
_QNOUN = (r"(?:ratio|fraction|percentage|proportion|volume|volumen|rate|power|activity|constant|density|flow|"
          r"temperature|pressure|depth|margin|energy|dose|dose-rate|mass|current|length|width|thickness|efficiency|"
          r"inventory|amount|speed|velocity|area|load|size|duration|lifetime|half-life|number)s?\b")
_QUANTITY_RE = re.compile(
    r"\bhow (?:much|many|long|large|deep|high|far|fast|big|heavy|wide|thick)\b"
    r"|\bwhat (?:[\w-]+\s+){0,5}?" + _QNOUN +
    r"|\b(?:compare|comparing) the (?:[\w-]+\s+){0,4}?" + _QNOUN +
    r"|\b(?:calculate|compute|estimate|derive)\b", re.I)
_NOT_QUANTITY_RE = re.compile(r"\b(?:why|advantages?|purpose|explain|differences?|distinguish|mechanism|what happened)\b",
                              re.I)
_PAPER_CUE = re.compile(r"\b(paper|article|framework|authors?|publication|proposed|this work)\b", re.I)
# "the information is not in the excerpts" style answers (only the opening of the answer is checked,
# so that a caveat inside an otherwise substantive answer does not count)
_REFUSAL_RE = re.compile(
    r"\b(?:not|never)\b[^.]{0,40}?\b(?:specified|provided|mentioned|stated|given|available|included|reported|"
    r"found|present|contained|discussed|addressed|described|detailed|explicitly)\b[^.]{0,50}?\b(?:excerpts?|"
    r"documents?|texts?|context|sources?|references?|materials?|information provided)\b"
    r"|\b(?:excerpts?|documents?|provided (?:texts?|information|materials?)|sources?)\b[^.]{0,30}?\b(?:do(?:es)? not|"
    r"don't|did not|lack)\b[^.]{0,40}?\b(?:contain|specify|provide|mention|include|state|give|report|address|"
    r"describe|discuss)"
    r"|\b(?:cannot|can ?not|unable to) (?:be )?(?:determine|determined|answer|provide|find|calculate|computed?)\b"
    r"|\bnot possible to (?:provide|determine|give|calculate|answer)\b"
    r"|\binsufficient information\b", re.I)


class _SpotSkip(Exception):
    """v10: question outside the spotlight gate (answered exactly as without the spotlight)."""


def is_refusal(ans):
    if not ans or len(ans.strip()) < 20:
        return True
    head = " ".join(re.split(r"(?<=[.!?])\s+", ans.strip())[:2])[:400]
    return _REFUSAL_RE.search(head) is not None
HARD_DEADLINE = 6300.0    # seconds since start: switch to the cheapest mode (private run limit is 7200 s)


def _clip(text, n):
    return text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " ..."


class Pipeline:
    def __init__(self, corpus, llm, log=print, t_start=None, dense=None, cfg=None):
        self.C = corpus
        self.llm = llm
        self.log = log
        self.dense = dense
        self.cfg = cfg or load_cfg()
        self.t_start = t_start or time.time()
        self.q_times = []
        self._tok_cache = {}

    # ------------------------------------------------------------------
    def _ntok(self, text):
        k = hash(text)
        v = self._tok_cache.get(k)
        if v is None:
            v = self.llm.count_tokens(text)
            if len(self._tok_cache) < 200000:
                self._tok_cache[k] = v
        return v

    def _level(self):
        """0 = full pipeline, 1 = no expansion, 2 = no expansion + no rerank."""
        if time.time() - self.t_start > HARD_DEADLINE:
            return 2
        n = len(self.q_times)
        if n == 0:
            return 0
        avg = sum(self.q_times[-10:]) / len(self.q_times[-10:])
        if avg > 1.35 * PER_Q_BUDGET:
            return 2
        if avg > PER_Q_BUDGET:
            return 1
        return 0

    # ------------------------------------------------------------------
    def expand(self, question):
        prompt = self.llm.build_prompt(EXPAND_SYSTEM, EXPAND_USER.format(question=question))
        out = self.llm.generate(prompt, max_new_tokens=160, max_time=15)
        title, kw, passage = None, "", ""
        for line in out.splitlines():
            l = line.strip().lstrip("*-# ").strip()
            low = l.lower()
            if low.startswith("title:"):
                t = l.split(":", 1)[1].strip().strip('"').strip()
                if t and t.lower() not in ("none", "n/a", "unknown", "none.") and len(t) >= 12:
                    title = t
            elif low.startswith("keywords:"):
                kw = l.split(":", 1)[1]
            elif low.startswith("passage:"):
                passage = l.split(":", 1)[1]
        if not kw and not passage:
            passage = out
        return title, kw, passage

    def expand_title(self, question):
        prompt = self.llm.build_prompt(EXPAND_SYSTEM, EXPAND_TITLE_USER.format(question=question))
        out = self.llm.generate(prompt, max_new_tokens=48, max_time=8)
        for line in out.splitlines():
            l = line.strip().lstrip("*-# ").strip()
            if l.lower().startswith("title:"):
                t = l.split(":", 1)[1].strip().strip('"').strip()
                if t and t.lower().rstrip(".") not in ("none", "n/a", "unknown") and len(t) >= 12:
                    return t
        return None

    def rerank(self, question, cand):
        prompts = []
        for ci in cand:
            c = self.C.chunks[ci]
            d = self.C.docs[c["doc"]]
            user = RERANK_USER.format(question=question, title=_clip(d["title"], 160), page=c["page"],
                                      text=_clip(c["text"], RERANK_CHARS))
            prompts.append(self.llm.build_prompt(RERANK_SYSTEM, user))
        return self.llm.yes_probs(prompts)

    # ------------------------------------------------------------------
    def _span_for(self, ci, expand_neighbors=True):
        c = self.C.chunks[ci]
        d = c["doc"]
        s, e = self.C.docs[d]["start"], self.C.docs[d]["end"]
        u0, u1 = c["u0"], c["u1"]
        if expand_neighbors:
            if ci - 1 >= s and not self.C.chunks[ci - 1]["is_ref"]:
                u0 = min(u0, self.C.chunks[ci - 1]["u0"])
            if ci + 1 < e and not self.C.chunks[ci + 1]["is_ref"]:
                u1 = max(u1, self.C.chunks[ci + 1]["u1"])
        return d, u0, u1

    def _assemble(self, ranked, budget, allowed_docs=None, max_chunks=18, min_rel=0.0):
        """Greedy evidence selection: best chunks first (with neighbours when
        budget allows), merged into contiguous spans, grouped by document."""
        spans = {}  # doc -> list of [u0, u1]
        doc_rank = []
        used = 0
        n_sel = 0
        for rank, (ci, score) in enumerate(ranked):
            if n_sel >= max_chunks:
                break
            if rank >= 4 and score < min_rel:
                break
            d = self.C.chunks[ci]["doc"]
            if allowed_docs is not None and d not in allowed_docs:
                continue
            for expand in (True, False):
                dd, u0, u1 = self._span_for(ci, expand_neighbors=expand)
                new = self._merged_cost(spans.get(dd, []), dd, u0, u1)
                if used + new <= budget:
                    break
            else:
                continue
            lst = spans.setdefault(dd, [])
            lst.append([u0, u1])
            lst.sort()
            merged = []
            for a, b in lst:
                if merged and a <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            spans[dd] = merged
            used = sum(self._spans_cost(k, v) for k, v in spans.items())
            if dd not in doc_rank:
                doc_rank.append(dd)
            n_sel += 1
        return self._format(doc_rank, spans), used

    def _spans_cost(self, d, lst):
        return sum(self._ntok(self.C.span_text(d, a, b)) + 8 for a, b in lst)

    def _merged_cost(self, lst, d, u0, u1):
        before = self._spans_cost(d, lst) if lst else 0
        tmp = sorted(lst + [[u0, u1]])
        merged = []
        for a, b in tmp:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        return self._spans_cost(d, merged) - before

    def _format(self, doc_rank, spans):
        parts = []
        for k, d in enumerate(doc_rank, 1):
            doc = self.C.docs[d]
            parts.append(f"### Document {k}: {_clip(doc['title'], 220)}")
            for a, b in spans[d]:
                units = self.C.units[d][a:b]
                pages = sorted({u[1] for u in units})
                ptxt = f"p. {pages[0]}" if len(pages) == 1 else f"pp. {pages[0]}-{pages[-1]}" if pages else ""
                parts.append(f"[{ptxt}]\n{self.C.span_text(d, a, b)}")
            parts.append("")
        return "\n".join(parts).strip()

    # ------------------------------------------------------------------
    def first_stage(self, question, title_guess=None, kw="", passage="", n_rr=None):
        """Candidate generation without the LLM: hybrid lexical/dense scores,
        document prior and the ordered candidate list (used by retrieve() and by
        the offline retrieval benchmark)."""
        C = self.C
        cfg = self.cfg
        from dsqa_index import weighted_query
        from dsqa_text import query_tokens
        extra = weighted_query(query_tokens(kw), 0.3, cap=1) if kw else None
        prior, info = C.doc_prior(question, extra_terms=extra, title_guess=title_guess,
                                  name_filter=bool(cfg.get("name_filter", True)),
                                  cov_lock_min=float(cfg.get("cov_lock", 0.75)),
                                  cov_lock_len=int(cfg.get("cov_lock_len", 4)))
        lex = C.lexical(question, expansion_text=(kw + " " + passage).strip() or None)
        dense_s = None
        if self.dense is not None and cfg["dense"] and len(lex):
            try:
                from dsqa_dense import DenseIndex
                dense_s = DenseIndex.normalize(self.dense.score(question))
                if passage and cfg["dense_hyde"]:
                    dense_s = np.maximum(dense_s, 0.8 * DenseIndex.normalize(self.dense.score(passage)))
                w = float(cfg["w_dense"])
                lex = (1.0 - w) * lex + w * dense_s
                m = float(lex.max()) if lex.size else 0.0
                if m > 0:
                    lex = lex / m
            except Exception as e:  # noqa
                self.log(f"[pipe] dense retrieval failed: {type(e).__name__}: {e}")
                dense_s = None
        n_rr = int(cfg["rerank_n"]) if n_rr is None else n_rr
        cand = C.candidates(lex, prior, k_global=int(cfg["k_global"]), k_per_doc=8, n_docs=3)
        if dense_s is not None and int(cfg["k_dense"]) > 0:
            seen = set(cand)
            ds = dense_s.copy()
            ds[C.is_ref] = -1
            k = min(int(cfg["k_dense"]), len(ds))
            extra_c = [int(i) for i in np.argsort(-ds)[:k] if ds[i] > 0 and int(i) not in seen]
            # interleave so that dense-only candidates survive the rerank cut
            cand = cand[: max(0, n_rr - len(extra_c))] + extra_c + cand[max(0, n_rr - len(extra_c)):]
        return cand[:n_rr], lex, prior, info, dense_s

    def retrieve(self, question, level, reuse_expansion=False):
        C = self.C
        if not reuse_expansion:
            self._title_guess = None
        title_guess, kw, passage = None, "", ""
        cfg = self.cfg
        last = getattr(self, "_last_exp", None)
        if reuse_expansion and last is not None and last[0] == question:
            title_guess, kw, passage = last[1]
        elif level == 0 and cfg["expand"] == "title":
            try:
                title_guess = self.expand_title(question)
                self._title_guess = title_guess
                self._last_exp = (question, (title_guess, kw, passage))
            except Exception as e:  # noqa
                self.log(f"[pipe] title expansion failed: {type(e).__name__}: {e}")
        elif level == 0 and cfg["expand"]:
            try:
                title_guess, kw, passage = self.expand(question)
                self._last_exp = (question, (title_guess, kw, passage))
            except Exception as e:  # noqa
                self.log(f"[pipe] expansion failed: {type(e).__name__}: {e}")
        self._title_guess = title_guess
        cand, lex, prior, info, dense_s = self.first_stage(question, title_guess, kw, passage,
                                                          n_rr=int(cfg["rerank_n"]) if level < 2 else 30)
        if not cand:
            return [], info, prior, None
        rel = None
        if level <= 1:
            try:
                rel = self.rerank(question, cand)
            except Exception as e:  # noqa
                self.log(f"[pipe] rerank failed: {type(e).__name__}: {e}")
                self.llm.free() if hasattr(self.llm, "free") else None
                rel = None
        self._last = {"lex": lex, "prior": prior, "lex_max": float(max(lex[i] for i in cand))}
        lex_c = np.array([lex[i] for i in cand], dtype=np.float32)
        lex_c = lex_c / lex_c.max() if lex_c.max() > 0 else lex_c
        pri_c = np.array([prior[C.chunks[i]["doc"]] for i in cand], dtype=np.float32)
        scored = []
        for k, ci in enumerate(cand):
            if rel is not None:
                s = choquet([float(rel[k]), float(lex_c[k]), float(pri_c[k])])
            else:
                s = 0.6 * float(lex_c[k]) + 0.4 * float(pri_c[k])
            scored.append((ci, s))
        scored.sort(key=lambda x: -x[1])
        rel_map = {ci: (float(rel[k]) if rel is not None else None) for k, ci in enumerate(cand)}
        return scored, info, prior, rel_map

    def choose_lock(self, question, scored, info, prior, rel_map):
        """Return the document the question is specifically about, or None."""
        d = self._choose_lock_rules(question, scored, info, prior, rel_map)
        if d is not None or not scored or not self.cfg.get("single_source", False) or not self.cfg["lock"]:
            return d
        # every benchmark question is written from ONE source document, and the distractor
        # documents carry conflicting values (older designs, other phases, other papers): read the
        # most likely source document as a whole instead of a mix of passages from many documents
        agg = {}
        for ci, s in scored[:20]:
            agg.setdefault(self.C.chunks[ci]["doc"], []).append(s)
        dscore = {k: v[0] + 0.5 * (v[1] if len(v) > 1 else 0.0) + 0.25 * (v[2] if len(v) > 2 else 0.0)
                  for k, v in agg.items()}
        best = max(dscore, key=lambda k: dscore[k])
        self.log(f"[pipe] single-source document {self.C.docs[best]['name']}")
        return best

    def _choose_lock_rules(self, question, scored, info, prior, rel_map):
        if self.cfg.get("anchor_lock", True) and self.cfg["lock"]:
            try:
                d, why = self.C.anchor_doc(question, getattr(self, "_title_guess", None))
            except Exception as e:  # noqa
                d, why = None, ""
                self.log(f"[pipe] anchor failed: {type(e).__name__}: {e}")
            if d is not None and self.C.docs[d]["end"] > self.C.docs[d]["start"]:
                self.log(f"[pipe] anchored to {self.C.docs[d]['name']} ({why})")
                self._anchored = d
                return d
        if not scored:
            return None
        C = self.C
        top_prior = int(np.argmax(prior)) if len(prior) else -1
        agg = {}
        for ci, s in scored[:20]:
            d = C.chunks[ci]["doc"]
            agg.setdefault(d, []).append(s)
        dscore = {d: v[0] + 0.5 * (v[1] if len(v) > 1 else 0.0) for d, v in agg.items()}
        best = max(dscore, key=lambda d: dscore[d])
        # only paper-specific identifiers (a name found in the title/abstract of
        # at most two documents) or a fuzzy title match justify locking
        specific = any(dfh <= 2 for _, _, dfh in info.get("names", []))
        quoted = info.get("fuzzy_max", 0) >= 0.4
        guessed = (info.get("guess_max", 0) >= 0.75 and _PAPER_CUE.search(question) is not None)
        named = specific or quoted or guessed
        if not named or not self.cfg["lock"]:
            return None
        if best != top_prior:
            return None
        # evidence: the best chunk overall comes from this doc, or most of the top-5 do
        top5 = [C.chunks[ci]["doc"] for ci, _ in scored[:5]]
        if C.chunks[scored[0][0]]["doc"] != best and top5.count(best) < 3:
            return None
        rels = [r for ci, r in (rel_map or {}).items() if r is not None and C.chunks[ci]["doc"] == best]
        if rels and max(rels) < 0.35:
            return None
        if info.get("margin", 0) < 0.08 and not quoted:
            return None
        return best

    def extend_locked(self, question, locked, scored, rel_map, level, max_new=40):
        """For a locked document that is too long to be given in full, judge the
        relevance of its passages that were not among the first candidates."""
        C = self.C
        if level > 1 or rel_map is None or all(v is None for v in rel_map.values()):
            return scored
        if C.doc_words[locked] <= self.cfg["whole_doc_budget"]:
            return scored
        s, e = C.docs[locked]["start"], C.docs[locked]["end"]
        lex = self._last["lex"]
        prior = self._last["prior"]
        seen = {ci for ci, _ in scored}
        extra = [ci for ci in range(s, e) if ci not in seen and not C.chunks[ci]["is_ref"]]
        extra.sort(key=lambda ci: -lex[ci])
        extra = extra[:max_new]
        if not extra:
            return scored
        try:
            rel = self.rerank(question, extra)
        except Exception as ex:  # noqa
            self.log(f"[pipe] locked rerank failed: {type(ex).__name__}: {ex}")
            return scored
        lmax = self._last.get("lex_max") or 1.0
        out = list(scored)
        for k, ci in enumerate(extra):
            out.append((ci, choquet([float(rel[k]), float(min(1.0, lex[ci] / lmax)), float(prior[locked])])))
        out.sort(key=lambda x: -x[1])
        return out

    def _key_passages(self, scored, locked):
        """Best-ranked passages of the locked document, repeated after it (closest to the
        question): long-context models use evidence at the end of the prompt best
        (Liu et al. 2024, "Lost in the Middle"), while the full text keeps the coverage."""
        kp = int(self.cfg.get("key_passages", 0))
        if kp <= 0 or locked is None:
            return ""
        C = self.C
        top = [ci for ci, _ in scored if C.chunks[ci]["doc"] == locked and not C.chunks[ci].get("is_ref")][:kp]
        if not top:
            return ""
        parts = [f"[p. {C.chunks[ci]['page']}] {C.chunks[ci]['text']}" for ci in top]
        return "\n\n### Key passages of Document 1 (repeated from above):\n" + "\n\n".join(parts)

    def build_context(self, question, scored, locked, scale=1.0):
        C = self.C
        WHOLE, LOCKED, CTX = (self.cfg["whole_doc_budget"], self.cfg["locked_budget"], self.cfg["ctx_budget"])
        if locked is not None:
            fits = C.doc_words[locked] <= WHOLE * scale  # >= 1 token per word
            full = C.doc_full_text(locked) if fits else ""
            if fits and self._ntok(full) <= WHOLE * scale:
                title = C.docs[locked]["title"]
                ctx = f"### Document 1 (full text): {_clip(title, 220)}\n{full}"
                # strongly relevant evidence from other documents, if any
                top = scored[0][1] if scored else 0.0
                others = [(ci, s) for ci, s in scored[:6] if C.chunks[ci]["doc"] != locked and s >= 0.8 * top]
                if getattr(self, "_anchored", None) == locked:
                    others = []   # the question names this paper: no passages of look-alike papers
                if others:
                    extra, _ = self._assemble(others[:2], 1500 * scale, max_chunks=2)
                    if extra:
                        ctx += "\n\n" + re.sub(r"### Document \d+:", "### Additional document:", extra)
                return ctx + self._key_passages(scored, locked), "whole"
            ranked = [(ci, s) for ci, s in scored if C.chunks[ci]["doc"] == locked]
            # make sure the beginning (title/abstract) of the paper is present
            s0 = C.docs[locked]["start"]
            if s0 not in [ci for ci, _ in ranked[:3]]:
                ranked = ranked[:1] + [(s0, 0.0)] + ranked[1:]
            ctx, used = self._assemble(ranked, LOCKED * scale, allowed_docs={locked}, max_chunks=24)
            # a little room for the best outside evidence
            others = [(ci, s) for ci, s in scored[:6] if C.chunks[ci]["doc"] != locked]
            if getattr(self, "_anchored", None) == locked:
                others = []
            if others and used < LOCKED * scale * 0.85:
                extra, _ = self._assemble(others[:2], LOCKED * scale - used, max_chunks=2)
                if extra:
                    ctx = ctx + "\n\n" + re.sub(r"### Document \d+:", "### Additional document:", extra)
            return ctx + self._key_passages(scored, locked), "locked"
        top = scored[0][1] if scored else 0.0
        ctx, used = self._assemble(scored, CTX * scale, max_chunks=int(self.cfg.get("max_chunks", 18)),
                                   min_rel=float(self.cfg["min_rel_frac"]) * top)
        return ctx, "multi"

    # ------------------------------------------------------------------
    def _parse_answer_loose(self, text):
        """Like _parse_answer, but also accepts an answer whose opening <answer> tag is missing
        (text closed by </answer>, after the analysis if that was closed)."""
        if re.search(r"<answer>", text, re.I):
            return self._parse_answer(text)
        m = re.search(r"</answer>", text, re.I)
        if not m:
            return ""
        body = text[:m.start()]
        parts = re.split(r"</analysis>", body, flags=re.I)
        return _TAG_RE.sub("", parts[-1]).strip()

    def _generate_staged(self, question, context, level):
        """v3s: short reasoning first, with a hard token cap, then the answer. One call when the
        model completes both within the cap; otherwise the analysis is closed and the answer is
        generated in a second call (bounded reasoning keeps the time per question predictable)."""
        llm = self.llm
        user = ANSWER_USER_V3A.format(context=context, question=question)
        prefix = ANSWER_PREFIX
        if self.cfg.get("challenge_note", True) and _CHALLENGE_RE.search(question):
            user = user + CHALLENGE_NOTE
            self.log("[pipe] question challenges the paper: authors' defence requested")
        elif (self.cfg.get("quantity_plan", True) and _QUANTITY_RE.search(question)
              and not _NOT_QUANTITY_RE.search(question)):
            user = user + QUANTITY_NOTE
            prefix = ANSWER_PREFIX + QUANTITY_PREFIX
            self.log("[pipe] quantity question: structured derivation")
        elif (self.cfg.get("source_note", True) and context.startswith("### Document 1")
              and not re.search(r"^### (?:Document [2-9]|Document \d\d|Additional document)", context, re.M)):
            user = user + SOURCE_NOTE
            self.log("[pipe] single-paper question: authors' points requested")
        prompt = llm.build_prompt(ANSWER_SYSTEM, user, prefix=prefix)
        a_cap = int(self.cfg.get("v3s_analysis_tokens", 220))
        ans_cap = int(self.cfg.get("v3s_answer_tokens", 450)) if level < 2 else 350
        t_ans = 45 if level < 2 else 30
        out = llm.generate(prompt, max_new_tokens=a_cap, max_time=30 if level < 2 else 20)
        low = out.lower()
        # kept for the arithmetic check: a slip in the analysis often reaches the answer as a bare result
        self._last_analysis = re.split(r"</analysis>|<answer>|</answer>", out, flags=re.I)[0]
        ans = ""
        if "</answer>" in low and ("<answer>" in low or "</analysis>" in low):
            ans = self._parse_answer_loose(out)
        elif "</answer>" in low:
            # analysis and answer merged without tags: use it as the analysis, write a clean answer
            analysis = re.split(r"</answer>", out, flags=re.I)[0].rstrip()
            cont = llm.generate(prompt + analysis + "\n</analysis>\n\n<answer>\n", max_new_tokens=ans_cap,
                                max_time=t_ans)
            ans = _TAG_RE.sub("", re.split(r"</answer>", cont, flags=re.I)[0]).strip()
            if len(ans) < 20:
                ans = _TAG_RE.sub("", analysis).strip()
        elif "<answer>" in low:
            cont = llm.generate(prompt + out, max_new_tokens=ans_cap, max_time=t_ans)
            ans = self._parse_answer(out + cont)
        else:
            analysis = re.split(r"</analysis>", out, flags=re.I)[0].rstrip()
            cont = llm.generate(prompt + analysis + "\n</analysis>\n\n<answer>\n", max_new_tokens=ans_cap,
                                max_time=t_ans)
            ans = _TAG_RE.sub("", re.split(r"</answer>", cont, flags=re.I)[0]).strip()
        if len(ans) < 20:
            ans = _TAG_RE.sub("", out).strip() or ans
        return ans

    def _parse_answer(self, text):
        m = re.search(r"<answer>(.*?)(?:</answer>|$)", text, re.S | re.I)
        if m:
            ans = m.group(1).strip()
        else:
            ans = ""
        ans = _TAG_RE.sub("", ans).strip()
        return ans

    def generate_answer(self, question, context, level):
        llm = self.llm
        style = self.cfg.get("answer_style", "analysis")
        def _rules(u):
            if self.cfg.get("author_rule", False):
                u = u.replace(RULE5_END, RULE5_END + AUTHOR_RULE, 1)
            return u

        if style == "v3s":
            return self._generate_staged(question, context, level)
        if style == "v3":
            user = ANSWER_USER_V3.format(context=context, question=question)
            prompt = llm.build_prompt(ANSWER_SYSTEM, user)
            cap = int(self.cfg.get("v3_max_new", 520))
            out = llm.generate(prompt, max_new_tokens=cap if level < 2 else min(cap, 400),
                               max_time=45 if level < 2 else 30)
            ans = _TAG_RE.sub("", out).strip()
            return ans if len(ans) >= 20 else (ans or out)
        if style == "direct":
            user = _rules(ANSWER_USER_DIRECT.format(context=context, question=question))
            prompt = llm.build_prompt(ANSWER_SYSTEM, user)
            out = llm.generate(prompt, max_new_tokens=700 if level < 2 else 500, max_time=50 if level < 2 else 35)
            ans = _TAG_RE.sub("", out).strip()
            return ans if len(ans) >= 20 else (ans or out)
        if style == "v3a":
            user = ANSWER_USER_V3A.format(context=context, question=question)
        else:
            tmpl = ANSWER_USER_FULL if style == "full" else ANSWER_USER_QUOTE if style == "quote" else ANSWER_USER
            user = _rules(tmpl.format(context=context, question=question))
            self._last_spot = ""
            if self.cfg.get("spotlight", False) and level < 2 and style == "quote":
                try:
                    from dsqa_spot import explanatory, spotlight
                    if self.cfg.get("spot_gate", True) and not explanatory(question):
                        raise _SpotSkip()
                    block = spotlight(question, context, embedder=getattr(self, "dense", None),
                                      k=int(self.cfg.get("spot_k", 6)), log=self.log,
                                      window=int(self.cfg.get("spot_window", 0)))
                    if block and "</excerpts>\n\nQuestion:" in user:
                        user = user.replace("</excerpts>\n\nQuestion:", "</excerpts>\n\n" + block + "\n\nQuestion:", 1)
                        user = user.replace(SPOT_FROM, SPOT_TO, 1).replace(RULE5_END, RULE5_END + METHOD_RULE, 1)
                        self._last_spot = block
                except _SpotSkip:
                    pass
                except Exception as e:  # noqa
                    self.log(f"[pipe] spotlight failed: {type(e).__name__}: {e}")
        prompt = llm.build_prompt(ANSWER_SYSTEM, user, prefix=ANSWER_PREFIX)
        max_new = int(self.cfg.get("max_new", 1100)) if level == 0 else 900 if level == 1 else 700
        if style == "v3a":
            max_new = min(max_new, int(self.cfg.get("v3a_max_new", 750)))
        max_time = 80 if level == 0 else 60 if level == 1 else 45
        if style == "full" and level == 0:
            max_time = 95
        out = llm.generate(prompt, max_new_tokens=max_new, max_time=max_time)
        stop = getattr(llm, "last_stop", None)
        low = out.lower()
        if "<answer>" in low and "</answer>" not in low and level < 2 and stop != "eos":
            # the final answer was cut by the token/time cap: let it finish
            try:
                more = llm.generate(prompt + out, max_new_tokens=350, max_time=25)
                out = out + more
            except Exception as e:  # noqa
                self.log(f"[pipe] answer completion failed: {type(e).__name__}: {e}")
        ans = self._parse_answer(out) if style != "v3a" else self._parse_answer_loose(out)
        # v6: the calculations are written in the analysis; let the arithmetic check see them
        self._last_analysis = re.split(r"</analysis>|<answer>", out, flags=re.I)[0]
        if len(ans) < 20:
            # analysis ran out of budget or tags missing: force the final answer
            if "<answer>" in out.lower():
                cont_prompt = prompt + out.rstrip() + "\n"
            else:
                body = out.rstrip()
                if "</analysis>" not in body.lower():
                    body += "\n</analysis>"
                cont_prompt = prompt + body + "\n\n<answer>\n"
            try:
                cont = llm.generate(cont_prompt, max_new_tokens=500, max_time=35)
                ans2 = _TAG_RE.sub("", cont.split("</answer>")[0]).strip()
                if len(ans2) >= 20:
                    ans = ans2
            except Exception as e:  # noqa
                self.log(f"[pipe] continuation failed: {type(e).__name__}: {e}")
        if len(ans) < 20:
            # last resort: the analysis itself is better than nothing
            ans = _TAG_RE.sub("", out).strip() or ans
        return ans

    def verify_answer(self, question, context, draft, level):
        """Second pass: check the draft against the evidence and correct it if needed."""
        llm = self.llm
        user = VERIFY_USER.format(context=context, question=question, draft=draft.strip())
        prompt = llm.build_prompt(ANSWER_SYSTEM, user, prefix=ANSWER_PREFIX)
        out = llm.generate(prompt, max_new_tokens=900, max_time=60 if level == 0 else 40)
        ans = self._parse_answer(out)
        if len(ans) < 20 and "<answer>" in out.lower() and getattr(llm, "last_stop", None) != "eos":
            try:
                out = out + llm.generate(prompt + out, max_new_tokens=350, max_time=25)
                ans = self._parse_answer(out)
            except Exception as e:  # noqa
                self.log(f"[pipe] verification completion failed: {type(e).__name__}: {e}")
        return ans if len(ans) >= 20 else draft

    # ------------------------------------------------------------------
    def answer(self, question):
        t0 = time.time()
        level = self._level()
        self._anchored = None
        self._last_analysis = ""
        try:
            fast = None
            if (self.cfg.get("anchor_fast", True) and self.cfg.get("anchor_lock", True) and self.cfg["lock"]
                    and level < 2):
                # the question names its paper and the whole paper fits the context: neither the title
                # guess nor the LLM passage judgements can change the evidence, so skip them
                try:
                    d, why = self.C.anchor_doc(question, None)
                    if d is not None and self.C.doc_words[d] * 1.45 <= self.cfg["whole_doc_budget"]:
                        fast = d
                        self.log(f"[pipe] anchored to {self.C.docs[d]['name']} ({why}), whole paper, no rerank")
                except Exception as e:  # noqa
                    self.log(f"[pipe] anchor fast path failed: {type(e).__name__}: {e}")
            if fast is not None:
                scored, info, prior, rel_map = self.retrieve(question, 2)
                locked = fast
                self._anchored = fast
            else:
                scored, info, prior, rel_map = self.retrieve(question, level)
                locked = self.choose_lock(question, scored, info, prior, rel_map) if scored else None
            if locked is not None:
                scored = self.extend_locked(question, locked, scored, rel_map, level)
            ans = None
            for scale in (1.0, 0.55, 0.3):
                try:
                    if scored:
                        context, mode = self.build_context(question, scored, locked, scale=scale)
                    else:
                        context, mode = "", "none"
                    if context:
                        ans = self.generate_answer(question, context, level)
                        if (self.cfg.get("verify", False) and level == 0 and ans and not is_refusal(ans)
                                and time.time() - self.t_start < HARD_DEADLINE - 600):
                            try:
                                ans = self.verify_answer(question, context, ans, level)
                            except Exception as e:  # noqa
                                self.log(f"[pipe] verification failed: {type(e).__name__}: {e}")
                                if hasattr(self.llm, "free"):
                                    self.llm.free()
                    else:
                        ans = self.zero_shot(question)
                    break
                except Exception as e:  # noqa
                    if hasattr(self.llm, "is_oom") and self.llm.is_oom(e):
                        self.log(f"[pipe] OOM at scale {scale}, retrying smaller")
                        self.llm.free()
                        continue
                    raise
            if (self.cfg.get("retry_refusal", True) and level < 2 and is_refusal(ans)
                    and time.time() - self.t_start < HARD_DEADLINE - 300):
                ans = self.retry_after_refusal(question, ans, locked, level)
            if ans and self.cfg.get("arith_check", True):
                try:
                    from dsqa_arith import check_and_fix, check_with_analysis, check_reversed
                    ans = check_and_fix(ans, log=self.log)
                    ans = check_with_analysis(ans, getattr(self, "_last_analysis", ""), log=self.log)
                    # v8: results stated before their formula ("about 637,000 m3, calculated as 137 m x ...")
                    ans = check_reversed(ans, log=self.log)
                except Exception as e:  # noqa
                    self.log(f"[pipe] arithmetic check failed: {type(e).__name__}: {e}")
            self.log(f"[pipe] q{len(self.q_times) + 1} level={level} lock={locked} "
                     f"names={[n for n, _, _ in info.get('names', [])]} t={time.time() - t0:.1f}s")
            return ans or self.zero_shot(question)
        finally:
            self.q_times.append(time.time() - t0)

    def retry_after_refusal(self, question, ans, locked, level):
        """The answer says the evidence is missing: retrieve more broadly (larger candidate
        pool, no document lock, larger multi-document context) and answer again; if that
        still fails, a knowledge-based answer is better than a refusal."""
        self.log("[pipe] answer looks like a refusal, retrying with broader retrieval")
        saved = self.cfg
        try:
            self.cfg = dict(saved, rerank_n=max(int(saved["rerank_n"]) + 32, 80), lock=False,
                            ctx_budget=max(int(saved["ctx_budget"]), 16000), min_rel_frac=0.15,
                            max_chunks=max(int(saved.get("max_chunks", 18)), 28))
            scored, info, prior, rel_map = self.retrieve(question, level, reuse_expansion=True)
            if scored:
                context, _ = self.build_context(question, scored, None)
                if context:
                    ans2 = self.generate_answer(question, context, level)
                    if not is_refusal(ans2):
                        return ans2
            ans3 = self.zero_shot(question)
            if ans3 and not is_refusal(ans3):
                return ans3
        except Exception as e:  # noqa
            self.log(f"[pipe] refusal retry failed: {type(e).__name__}: {e}")
            if hasattr(self.llm, "free"):
                self.llm.free()
        finally:
            self.cfg = saved
        return ans

    def zero_shot(self, question):
        prompt = self.llm.build_prompt(ANSWER_SYSTEM, FALLBACK_USER.format(question=question))
        return self.llm.generate(prompt, max_new_tokens=500, max_time=40).strip()
