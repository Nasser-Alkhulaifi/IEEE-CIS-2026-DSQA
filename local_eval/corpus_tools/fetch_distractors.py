#!/usr/bin/env python3
"""Build corpus_big/: the 58-document proxy corpus plus topical distractor papers from arXiv.

The hidden evaluation corpus is larger than our proxy and contains many documents on the
same topics, so retrieval and document locking face much more competition there.  This
script queries the public arXiv API for papers close to the topics of the questions
(fusion/accelerator/lithium technology and the AI topics), skips papers already in the
corpus, and downloads the PDFs as zz_<arxiv id>.pdf.  Nothing is executed from them.
"""
import os
import re
import shutil
import sys
import time
import xml.etree.ElementTree as ET

import requests

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # local_eval/
SRC = os.path.join(HERE, "corpus")
OUT = os.path.join(HERE, "corpus_big")
PER_QUERY = int(os.environ.get("PER_QUERY", "6"))
UA = "dsqa-local-eval/1.0 (research evaluation; contact via arXiv API etiquette)"
QUERIES = [
    # DONES-like: accelerator / target / lithium / neutronics / fusion materials
    'all:IFMIF', 'abs:"neutron source" AND abs:lithium AND abs:deuteron', 'abs:"liquid lithium"',
    'abs:"beam diagnostics" AND abs:linac', 'abs:"beam loss monitor"', 'abs:"fusion materials" AND abs:irradiation',
    'abs:tritium AND abs:lithium', 'abs:"radiation shielding" AND abs:MCNP', 'abs:"activation" AND abs:"fusion" AND abs:neutron',
    'abs:"remote handling" AND abs:fusion', 'abs:"heat exchanger" AND abs:"thermal-hydraulic"', 'abs:"deuteron" AND abs:"cross section" AND abs:"7Be"',
    # AI papers
    'abs:"fuzzy cognitive maps"', 'abs:"counterfactual explanations"', 'abs:byzantine AND abs:"federated learning"',
    'abs:"contrastive learning" AND abs:"self-supervised"', 'abs:"state space models" AND abs:sequence',
    'abs:"generative retrieval" AND abs:recommendation', 'abs:"text-to-image" AND abs:bias AND abs:fairness',
    'abs:chess AND abs:transformer', 'abs:"Bayesian" AND abs:"statistical tests" AND abs:"comparison of classifiers"',
    'abs:"general purpose AI"', 'abs:"zero-shot learning" AND abs:generative', 'abs:"Banach space" AND abs:"numerical index"',
]


def norm(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()[:60]


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(SRC):
        if f.lower().endswith(".pdf") and not os.path.exists(os.path.join(OUT, f)):
            shutil.copy2(os.path.join(SRC, f), os.path.join(OUT, f))
    # titles already present (from the parse cache if available) to avoid duplicating gold papers
    have = set()
    try:
        import pickle
        for p in os.listdir(os.path.join(HERE, "cache")):
            for d in pickle.load(open(os.path.join(HERE, "cache", p), "rb")):
                have.add(norm(d.get("title") or ""))
    except Exception as e:  # noqa
        print("no parse cache:", e)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    seen_ids, n_new = set(), 0
    for q in QUERIES:
        try:
            r = requests.get("http://export.arxiv.org/api/query",
                             params={"search_query": q, "start": 0, "max_results": PER_QUERY + 4,
                                     "sortBy": "relevance"}, headers={"User-Agent": UA}, timeout=60)
            root = ET.fromstring(r.content)
        except Exception as e:  # noqa
            print(f"query failed {q!r}: {e}", flush=True)
            time.sleep(3)
            continue
        got = 0
        for e in root.findall("a:entry", ns):
            if got >= PER_QUERY:
                break
            aid = e.find("a:id", ns).text.rsplit("/abs/", 1)[-1]
            aid = re.sub(r"v\d+$", "", aid)
            title = " ".join((e.find("a:title", ns).text or "").split())
            if aid in seen_ids or norm(title) in have:
                continue
            seen_ids.add(aid)
            dst = os.path.join(OUT, "zz_" + aid.replace("/", "_") + ".pdf")
            if os.path.exists(dst) and os.path.getsize(dst) > 1000:
                got += 1
                continue
            time.sleep(3)
            try:
                p = requests.get(f"https://arxiv.org/pdf/{aid}", headers={"User-Agent": UA}, timeout=120)
                if p.status_code == 200 and p.content[:5] == b"%PDF-" and len(p.content) < 25_000_000:
                    open(dst, "wb").write(p.content)
                    got += 1
                    n_new += 1
                    print(f"  + {aid:18s} {len(p.content) // 1024:6d} KB  {title[:80]}", flush=True)
                else:
                    print(f"  - {aid} HTTP {p.status_code}", flush=True)
            except Exception as ex:  # noqa
                print(f"  - {aid} {type(ex).__name__}", flush=True)
        print(f"[{got}/{PER_QUERY}] {q}", flush=True)
        time.sleep(3)
    n = len([f for f in os.listdir(OUT) if f.lower().endswith('.pdf')])
    print(f"corpus_big: {n} PDFs ({n_new} new distractors)")
    sys.exit(0 if n_new >= 20 else 1)


if __name__ == "__main__":
    main()
