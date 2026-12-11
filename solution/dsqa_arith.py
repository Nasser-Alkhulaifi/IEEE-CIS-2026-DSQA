"""Arithmetic check of the final answer (program-aided verification of explicit calculations).

LLMs often set up a calculation correctly and then slip in the multiplication or division
("137 m x 111 m x 40.5 m = 611,386.5 m3"). Every explicit statement "<pure arithmetic
expression> = <number>" in the answer is re-evaluated in Python; when the stated result is
wrong at the precision it is written with, that number (and its rounded repetitions in the
answer) is replaced by the correct value. Conservative by design: only expressions made of
numbers, + - x / ^, parentheses, sqrt/ln/exp after removing unit words are evaluated; results
off by a power of ten (unit conversions such as MW -> kW) or with unparsable notation are left
untouched."""
import math
import re
import warnings

_NUM = r"[-+−]?\d[\d,]*(?:\.\d+)?(?:\s*(?:×|x|\*|\\times)\s*10\s*\^\s*\{?[-−]?\d+\}?)?"
_STMT = re.compile(r"([^=≈:;\n]{3,200}?)\s*(=|≈|\\approx)\s*\$?\s*(" + _NUM + r")")
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")


def _to_py(expr):
    e = expr
    e = re.sub(r"\\(?:text|mathrm|mathit|operatorname)\s*\{[^{}]*\}", " ", e)
    for _ in range(3):
        e = re.sub(r"\\frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", e)
    e = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", e)
    e = (e.replace("\\times", "*").replace("\\cdot", "*").replace("×", "*").replace("·", "*")
         .replace("÷", "/").replace("−", "-").replace("–", "-").replace("√", "sqrt")
         .replace("\\ln", "ln").replace("\\left", "").replace("\\right", "").replace("\\,", " "))
    e = re.sub(r"(?<=\d),(?=\d{3}\b)", "", e)
    e = re.sub(r"\^\s*\{?\s*(-?\d+(?:\.\d+)?)\s*\}?", r"**(\1)", e)
    # " x " between quantities is a multiplication sign; units with an attached power (m3, s-1)
    e = re.sub(r"(?<=[\d\s)])x(?=\s*[\d(])", "*", e)
    e = re.sub(r"\b[A-Za-zµμΩ°]+(?:\^?-?\d)(?![\d.])", " ", e)
    # unit words (anything alphabetic that is not a function name) are dropped
    e = re.sub(r"\b(?!(?:ln|sqrt|exp)\b)[A-Za-zµμΩ°%]+[³²]?", " ", e)
    e = e.replace("$", " ").replace("{", "(").replace("}", ")")
    e = re.sub(r"\s+", " ", e).strip()
    return e


def _eval(e):
    if not e or not re.fullmatch(r"(?:[\d\s.+\-*/()]|ln|sqrt|exp)+", e):
        return None
    nums = re.findall(r"\d+(?:\.\d+)?", e)
    if len(nums) < 2 or not re.search(r"[*/+\-]|sqrt|ln|exp", e.replace("**", "")):
        return None
    if re.search(r"\d\s+\d", e):          # two numbers with nothing between them: unparsed notation
        return None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = eval(e, {"__builtins__": {}}, {"ln": math.log, "sqrt": math.sqrt, "exp": math.exp})  # noqa: S307
        v = float(v)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _parse_num(s):
    s = s.replace(",", "").replace("−", "-")
    m = re.match(r"([-+]?\d+(?:\.\d+)?)\s*(?:(?:×|x|\*|\\times)\s*10\s*\^\s*\{?([-−]?\d+)\}?)?", s)
    if not m:
        return None, 0, False
    mant = m.group(1)
    v = float(mant)
    sci = m.group(2) is not None
    if sci:
        v *= 10 ** int(m.group(2).replace("−", "-"))
    digits = mant.lstrip("+-").replace(".", "").lstrip("0") or "0"
    return v, len(digits), sci


def _close_at_precision(true, stated, sig):
    if stated == 0:
        return abs(true) < 1e-12
    sig = max(1, min(sig, 15))
    mag = math.floor(math.log10(abs(stated)))
    unit = 10 ** (mag - sig + 1)                 # value of one unit in the last stated digit
    return abs(true - stated) <= 1.01 * unit       # allow +-1 in the last digit (rounding)


def _fmt_like(v, template):
    """Format v with the decimals/grouping of the stated number."""
    t = template.strip()
    dec = len(t.split(".")[1]) if "." in t and not re.search(r"10\s*\^", t) else 0
    s = f"{v:,.{dec}f}" if "," in t else f"{v:.{dec}f}"
    return s


def _statements(text):
    """(expression, stated result) pairs, including chains such as 'a = b x c = d'."""
    out = []
    eqs = [m for m in re.finditer(r"=|≈|\\approx", text)]
    for i, m in enumerate(eqs):
        start = eqs[i - 1].end() if i > 0 else 0
        seg = text[start:m.start()]
        # the expression starts after the last clause boundary
        seg = re.split(r"(?<![\d])[.;:!?](?!\d)\s|,\s(?=[A-Za-z])|\n", seg)[-1]
        seg = re.sub(r"^\s*(?:[A-Za-z]+\s*)?\d+\s*[:)]\s+", "", seg)   # 'Step 2: ...', '2) ...'
        if len(seg) > 200:
            seg = seg[-200:]
        rm = re.match(r"\s*\$?\s*(" + _NUM + r")", text[m.end():])
        if rm and seg.strip():
            out.append((seg, rm.group(1)))
    return out


def check_and_fix(answer, log=None):
    if not answer or "=" not in answer and "≈" not in answer and "approx" not in answer:
        return answer
    fixes = []
    for lhs, rhs in _statements(answer):
        if re.search(r"10\s*\^|\\times\s*10|×\s*10", rhs):
            continue                                  # scientific notation results: not rewritten
        v = _eval(_to_py(lhs.translate(_SUP)))
        stated, sig, _ = _parse_num(rhs)
        if v is None or stated is None or v == 0 or stated == 0 or sig < 2:
            continue
        if (v < 0) != (stated < 0):
            continue
        ratio = abs(v / stated)
        k = round(math.log10(ratio))
        if k != 0 and abs(ratio / 10 ** k - 1) < 0.05:
            continue                                  # unit conversion / percentage: leave it
        if _close_at_precision(v, stated, sig):
            continue
        if abs(v - stated) / abs(stated) > 0.5:
            continue                                  # grossly different: probably a misparse
        fixes.append((rhs.strip(), v, stated))
    out = answer
    for rhs, v, stated in fixes:
        new = _fmt_like(v, rhs)
        out = out.replace(rhs, new)
        # rounded repetitions of the wrong value elsewhere in the answer (e.g. "about 611,400")
        for nm in set(re.findall(r"\d[\d,]*(?:\.\d+)?", out)):
            val = float(nm.replace(",", ""))
            if val == 0 or nm == new:
                continue
            for nd in range(-6, 4):
                if len(nm.replace(",", "").replace(".", "").lstrip("0")) < 2:
                    break
                if abs(round(stated, nd) - val) < 1e-9 and abs(round(v, nd) - val) > 1e-9:
                    rep = f"{round(v, nd):,.{max(0, nd)}f}" if "," in nm else f"{round(v, nd):.{max(0, nd)}f}"
                    out = re.sub(r"(?<![\d.,])" + re.escape(nm) + r"(?![\d])", rep, out)
                    break
        if log:
            log(f"[arith] corrected {rhs} -> {new}")
    return out


_SEP = "\n␞␞␞\n"


def check_with_analysis(answer, analysis, log=None):
    """Re-evaluate the calculations written in the analysis as well: when the answer only reports
    the (wrong) result of a calculation done in the analysis, the corrected value (and its rounded
    repetitions) replaces it in the answer. The analysis itself is not returned."""
    if not answer or not analysis or ("=" not in analysis and "≈" not in analysis):
        return answer
    try:
        combined = check_and_fix(analysis + _SEP + answer, log=log)
    except Exception:  # noqa
        return answer
    if combined.count(_SEP) != 1:
        return answer
    return combined.split(_SEP, 1)[1]


# v8: "result first, formula after" statements, e.g. "a volume of approximately 637,000 m3, calculated as
# length x width x height: 137 m x 111 m x 40.5 m" or "about 2.1 % (2.015 / 97.5)". The forward check above
# needs an '=' sign and never sees them. Only products and quotients are re-evaluated here (no + or -, so
# ranges such as 500-600 degC can never be read as a subtraction), the stated number must be followed
# within the same clause by a cue ('calculated as', 'obtained from', '(' ...) and the computed value must be
# within 25 % of the stated one; everything else is left untouched.
_MULOP = r"(?:×|\\times|\\cdot|·|\*|÷|/|(?<=[\s\d])x(?=\s))"
_UNIT = r"(?:[ \t]*(?:[A-Za-zµμΩ°%]+(?![A-Za-zµμΩ°%])[³²]?(?:\^?-?\d(?![\d.,]))?|\\,|\\text\{[^{}]{0,20}\}|\$)){0,3}"
_PLAIN = r"\d[\d,]*(?:\.\d+)?"
_EXPR = r"\(?[ \t]?" + _PLAIN + _UNIT + r"[ \t]?\)?(?:[ \t]?" + _MULOP + r"[ \t]?\(?[ \t]?" + _PLAIN + _UNIT + r"[ \t]?\)?){1,6}"
_CUE = (r"(?:(?:calculated|computed|obtained|derived|estimated|determined|given)\s+(?:as|by|from|using|via|with)"
        r"|(?:from|by|as)\s+(?:the\s+)?(?:product|ratio|quotient)\s+(?:of|between))")
_REV = re.compile(
    r"(?<![\d.,])(" + _PLAIN + r")"                      # stated result
    r"((?:[^\d\n.;!?()]|\.(?=\d)){0,40}?)"                 # its unit / words (same clause, no other number)
    r"(?:\(\s*|,?\s*" + _CUE + r"\b[^\d\n;!?]{0,60}?)"    # cue: '(' or 'calculated as ...'
    r"(" + _EXPR + r")")


def check_reversed(answer, log=None):
    if not answer or not re.search(r"×|\\times|·|\*|/|÷|\bx\b", answer):
        return answer
    fixes = []
    for m in _REV.finditer(answer):
        rhs, expr = m.group(1), m.group(3)
        while expr.count(")") > expr.count("(") and expr.rstrip().endswith(")"):
            expr = expr.rstrip()[:-1]
        while expr.count("(") > expr.count(")") and expr.lstrip().startswith("("):
            expr = expr.lstrip()[1:]
        after_rhs, after_expr = answer[m.end(1):m.end(1) + 12], answer[m.end(3):m.end(3) + 6]
        if re.match(r"\s*(?:×|x|\*|\\times)\s*10\s*\^", after_rhs) or re.search(r"10\s*$", expr) and re.match(r"\s*\^", after_expr):
            continue                                   # scientific notation: not handled here
        if re.match(r"\s*(?:[-+−–^]|\*\*|\\pm|±)", after_expr):
            continue                                   # the formula goes on with + - or a power: partial match
        pct = re.match(r"\s*(?:%|\\%|percent\b)", m.group(2) or "")
        v = _eval(_to_py(expr.translate(_SUP)))
        if v is not None and pct:
            v = v * 100.0
        stated, sig, _ = _parse_num(rhs)
        if v is None or stated is None or v <= 0 or stated <= 0 or sig < 2:
            continue
        if re.fullmatch(r"\s*\(?\s*" + re.escape(rhs) + r"\b.*", expr, flags=re.S):
            continue                                   # the number is the first factor itself
        ratio = v / stated
        if abs(ratio - 1) > 0.25:
            continue                                   # not plausibly the result of this expression
        if _close_at_precision(v, stated, sig):
            continue
        fixes.append((rhs, v, stated))
    out = answer
    for rhs, v, stated in fixes:
        new = _fmt_like(v, rhs)
        out = re.sub(r"(?<![\d.,])" + re.escape(rhs) + r"(?![\d])", new, out)
        for nm in set(re.findall(r"\d[\d,]*(?:\.\d+)?", out)):
            val = float(nm.replace(",", ""))
            if val == 0 or nm == new:
                continue
            for nd in range(-6, 4):
                if len(nm.replace(",", "").replace(".", "").lstrip("0")) < 2:
                    break
                if abs(round(stated, nd) - val) < 1e-9 and abs(round(v, nd) - val) > 1e-9:
                    rep = f"{round(v, nd):,.{max(0, nd)}f}" if "," in nm else f"{round(v, nd):.{max(0, nd)}f}"
                    out = re.sub(r"(?<![\d.,])" + re.escape(nm) + r"(?![\d])", rep, out)
                    break
        if log:
            log(f"[arith] corrected {rhs} -> {new} (result stated before its formula)")
    return out
