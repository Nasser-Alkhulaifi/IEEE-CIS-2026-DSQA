#!/usr/bin/env python3
"""Add near-duplicate distractor papers (fixed arXiv ids: same method families as the gold papers)
to corpus_huge/, then try the topical arXiv API queries again over https."""
import os, sys, time
import requests
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # local_eval/
OUT = os.path.join(HERE, "corpus_huge")
UA = "dsqa-local-eval/1.0 (research evaluation)"
IDS = """2006.10029 2003.04297 2006.09882 2103.03230 2104.14294 2011.10566 1911.05722 2002.05709
2401.09417 2401.10166 2401.13660 2403.19887 2212.14052 2302.10866 2305.13048 2307.08621 2405.21060
2012.13995 1803.01498 1912.13445 2012.10333 2006.09365 2207.09209 2109.05872 1703.02757 1802.07927
2003.07833 2103.16173 1712.00981 2303.13024
1712.08443 1909.09369 2108.00783 2104.07411 1905.07697 2010.10596
1705.07874 2106.03253 2202.06861 1602.04938
2104.09864 2006.15595 2012.07436 2211.14730 2106.13008 2205.13504
2502.18965 2506.06913 2305.05065 2403.18480
2108.07258 2303.12712 2003.03384 2311.02462
2402.04494 2209.02122""".split()
os.makedirs(OUT, exist_ok=True)
n_new = 0
for aid in IDS:
    dst = os.path.join(OUT, f"zz_{aid}.pdf")
    if os.path.exists(dst) and os.path.getsize(dst) > 1000:
        continue
    time.sleep(3)
    try:
        r = requests.get(f"https://arxiv.org/pdf/{aid}", headers={"User-Agent": UA}, timeout=120)
        if r.status_code == 200 and r.content[:5] == b"%PDF-" and len(r.content) < 25_000_000:
            open(dst, "wb").write(r.content); n_new += 1
            print(f"+ {aid} {len(r.content)//1024} KB", flush=True)
        else:
            print(f"- {aid} HTTP {r.status_code}", flush=True)
    except Exception as e:  # noqa
        print(f"- {aid} {type(e).__name__}", flush=True)
print("fixed ids added:", n_new, flush=True)
# topical queries again, over https and slower
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import fetch_distractors as fd
    import fetch_distractors2 as fd2  # noqa: F401  (sets QUERIES/OUT)
    fd.OUT = OUT
    fd.SRC = os.path.join(HERE, "corpus_rep")
    orig_get = requests.get
    def get(url, *a, **k):
        url = url.replace("http://export.arxiv.org", "https://export.arxiv.org")
        time.sleep(2)
        return orig_get(url, *a, **k)
    fd.requests.get = get
    fd.PER_QUERY = 6
    try:
        fd.main()
    except SystemExit:
        pass
except Exception as e:  # noqa
    print("api fetch failed:", type(e).__name__, e)
print("corpus_huge PDFs:", len([f for f in os.listdir(OUT) if f.endswith(".pdf")]))
