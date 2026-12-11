"""Text normalisation and tokenisation shared by indexing and querying.

Pure Python, no third-party dependency is required (nltk's Porter stemmer is
used when available, otherwise a light plural stemmer).
"""

import re
import unicodedata

# --------------------------------------------------------------------------
# Stop words
# --------------------------------------------------------------------------
STOPWORDS = set(
    """a about above after again against all am an and any are aren as at be because been before being below
    between both but by can cannot could couldn did didn do does doesn doing don down during each few for from
    further had hadn has hasn have haven having he her here hers herself him himself his how i if in into is isn
    it its itself just ll me more most mustn my myself needn no nor not now of off on once only or other our ours
    ourselves out over own re s same shan she should shouldn so some such t than that the their theirs them
    themselves then there these they this those through to too under until up ve very was wasn we were weren
    what when where which while who whom why will with won would wouldn y you your yours yourself yourselves
    also may might must shall via per et al etc ie eg i.e e.g thus hence therefore however within without upon
    onto among whether either neither yet although though""".split()
)

# Words that are frequent in questions but carry no retrieval signal.
QUERY_STOPWORDS = STOPWORDS | set(
    """paper papers article context according describe described explain explained question questions
    answer answers authors author study studies work works mention mentioned discuss discussed regarding
    consider considering given provide provided please briefly summarize summarise summary small paragraph
    main specific specifically particular exactly approximately approximate roughly would could will
    happen called named say says said state stated stating tell""".split()
)

# --------------------------------------------------------------------------
# Isotope normalisation (7Be, Be-7, Be7, ^7Be ... -> be7)
# --------------------------------------------------------------------------
_ELEMENTS = (
    "H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr "
    "Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W "
    "Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf"
).split()
_EL_ALT = "|".join(sorted(_ELEMENTS, key=len, reverse=True))
# mass number before symbol: "7Be", "7 Be", "^{7}Be", "^7Be"
_ISO_PRE = re.compile(r"(?<![A-Za-z0-9])\^?\{?(\d{1,3})\}?\s?(" + _EL_ALT + r")(?![a-z])")
# symbol then mass number: "Be-7", "Be7", "Li-6"
_ISO_POST = re.compile(r"(?<![A-Za-z])(" + _EL_ALT + r")-?(\d{1,3})(?![0-9])")
# 1-letter symbols that are too ambiguous in "symbol-number" order (e.g. "C-3", "S1", "V2")
_AMBIGUOUS_POST = {"B", "C", "F", "I", "K", "N", "O", "P", "S", "U", "V", "W", "Y"}


def isotope_tokens(text: str):
    """Return extra normalised isotope tokens found in *original-case* text."""
    out = []
    for m in _ISO_PRE.finditer(text):
        mass, el = int(m.group(1)), m.group(2)
        if 1 <= mass <= 300 and (len(el) == 2 or el in ("H", "C", "N", "O", "U", "B", "F", "K", "P", "S", "W")):
            # single-letter: require a plausible isotope mass to avoid "3D", "2B" noise
            if len(el) == 1 and not _plausible_mass(el, mass):
                continue
            out.append(f"{el.lower()}{mass}")
    for m in _ISO_POST.finditer(text):
        el, mass = m.group(1), int(m.group(2))
        if el in _AMBIGUOUS_POST:
            continue
        if 1 <= mass <= 300 and _plausible_mass(el, mass):
            out.append(f"{el.lower()}{mass}")
    return out


_Z = {el: i + 1 for i, el in enumerate(_ELEMENTS)}


def _plausible_mass(el, mass):
    z = _Z.get(el)
    if z is None:
        return False
    return z <= mass <= 2.7 * z + 12


# --------------------------------------------------------------------------
# Stemming
# --------------------------------------------------------------------------
_stem_cache = {}
try:  # nltk is in the evaluation image; it needs no data files for Porter.
    from nltk.stem.porter import PorterStemmer as _PS  # type: ignore

    _porter = _PS()

    def _stem_impl(w):
        return _porter.stem(w)

except Exception:  # pragma: no cover - fallback

    def _stem_impl(w):
        if len(w) <= 3 or not w.isalpha():
            return w
        if w.endswith("ies") and len(w) > 4:
            return w[:-3] + "y"
        if w.endswith("sses"):
            return w[:-2]
        if w.endswith("s") and not w.endswith(("ss", "us", "is")):
            return w[:-1]
        return w


def stem(w: str) -> str:
    s = _stem_cache.get(w)
    if s is None:
        s = _stem_impl(w) if (w.isalpha() and len(w) > 3) else w
        if len(_stem_cache) < 2_000_000:
            _stem_cache[w] = s
    return s


# --------------------------------------------------------------------------
# Tokenisation
# --------------------------------------------------------------------------
_LIGATURES = {
    "ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
}
_LIG_RE = re.compile("|".join(_LIGATURES))
_TOKEN_RE = re.compile(r"[a-z0-9α-ω]+")
_COMPOUND_RE = re.compile(r"[a-z0-9]+(?:[-‐‑‒–/][a-z0-9]+)+")


def normalize(text: str) -> str:
    if not text:
        return ""
    text = _LIG_RE.sub(lambda m: _LIGATURES[m.group(0)], text)
    text = unicodedata.normalize("NFKC", text)
    return text


def tokenize(text: str, stopwords=STOPWORDS, keep_compounds=True):
    """Tokenise for BM25: lowercase, stem, drop stop words, add joined compounds
    ("rq-vae" -> rq, vae, rqvae) and normalised isotope tokens (be7)."""
    text = normalize(text)
    extra = isotope_tokens(text)
    low = text.lower()
    toks = []
    for t in _TOKEN_RE.findall(low):
        if t in stopwords or (len(t) == 1 and not t.isdigit()):
            continue
        toks.append(stem(t))
    if keep_compounds:
        for c in _COMPOUND_RE.findall(low):
            j = re.sub(r"[^a-z0-9]", "", c)
            if 3 <= len(j) <= 30:
                toks.append(j)
    toks.extend(extra)
    return toks


def query_tokens(text: str):
    return tokenize(text, stopwords=QUERY_STOPWORDS)


# --------------------------------------------------------------------------
# Named-entity like tokens of a question (paper names, acronyms, methods)
# --------------------------------------------------------------------------
_NAME_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:[-_][A-Za-z0-9]+)*\b")
_COMMON_CAPS = set(
    """In The A An What Which Why How When Where Who Whom Whose Is Are Was Were Does Do Did Can Could Would Should
    Given Considering According Compared Comparing Explain Describe Summarize Summarise If For On Of And Or To By
    With From At As It Its This That These Those Both Each Let Then Theorem Lemma Definition Section Figure Fig
    Table Eq Equation Algorithm Appendix Proposition Corollary Example Note Using Based Also Moreover However
    I II III IV V VI""".split()
)


def name_tokens(question: str):
    """Distinctive surface forms likely to identify a paper/system: mixed case
    (WinStat, ZeroDiff), all caps acronyms (REVEL, ONB-MACF), alnum mixes
    (RQ-VAE, SimCLR) and quoted phrases."""
    q = normalize(question)
    names = []
    for m in _NAME_RE.finditer(q):
        w = m.group(0)
        if w in _COMMON_CAPS or len(w) < 3:
            continue
        has_upper_inside = any(c.isupper() for c in w[1:])
        has_digit = any(c.isdigit() for c in w) and any(c.isalpha() for c in w)
        if has_upper_inside or has_digit or (w[0].isupper() and m.start() > 0 and q[m.start() - 1] not in ".?!\n"):
            names.append(w)
    return names


_QUOTE_RE = re.compile(r"[\"'‘’“”]([^\"'‘’“”]{12,250})[\"'‘’“”]")


def quoted_phrases(question: str):
    return [m.group(1).strip() for m in _QUOTE_RE.finditer(normalize(question))]
