#!/usr/bin/env python3
"""Choquet-fusion ablation (paper Fig. 2), analysed under the rule pre-registered in
results/prereg_choquet_ablation.json before the run.

Input (default): results/choquet_ablation_candidates.json, the recorded criteria of every reranked candidate
(passage text removed, gold flags precomputed). With --raw, a fresh output of local_eval/choquet_ablation.py is
read instead and gold passages are identified with results/ablation_gold_definitions.json:
  organiser questions : regular expressions written from the organiser reference answers (+ document constraint);
  own random-passage  : (document, start page) pairs cited in the independent reference audit.

usage: python analysis/ablation.py [--raw local_eval/results/choquet_ablation.json] [--out ablation_summary.json]
"""
import argparse
import json
import math
import os
import re
import sys
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "solution"))
from dsqa_index import _MU, choquet  # noqa: E402  (the fusion exactly as submitted)

PHI = (0.642, 0.127, 0.232)   # Shapley values of _MU (analysis/fuzzy_measure.py)
AGG = {
    "CQ": lambda v: choquet(v, _MU),
    "WAM": lambda v: sum(p * x for p, x in zip(PHI, v)) / sum(PHI),
    "LLM": lambda v: v[0],
    "HYB": lambda v: v[1],
    "MEAN": lambda v: sum(v) / 3.0,
}
LABEL = {"CQ": "Choquet (submitted)", "WAM": "weighted mean, Shapley weights", "LLM": "LLM relevance only",
         "HYB": "hybrid score only", "MEAN": "unweighted mean"}


def load(args):
    if not args.raw:
        data = json.load(open(os.path.join(ROOT, "results", "choquet_ablation_candidates.json")))["questions"]
        return [{"id": q["id"], "set": q["set"], "anchored": q.get("anchored"),
                 "cands": [{"crit": c[3], "gold": bool(c[4])} for c in q.get("candidates", [])]} for q in data]
    gold = json.load(open(os.path.join(ROOT, "results", "ablation_gold_definitions.json")))
    out = []
    for q in json.load(open(args.raw)).values():
        qid, s = str(q["id"]), q["set"]
        cands = []
        for c in q.get("cands") or []:
            name = c["doc"].rsplit(".", 1)[0]
            if s == "sample_qa.json":
                pats = gold["organiser_regex"].get(qid)
                doc = gold["organiser_doc"].get(qid)
                ok = bool(pats) and (not doc or re.search(doc, name)) and \
                    any(all(re.search(p, c["text"].lower()) for p in grp) for grp in pats)
            else:
                ok = [name, int(c["page"])] in gold["own_benchmark_pages"].get(qid, [])
            cands.append({"crit": c["crit"], "gold": bool(ok)})
        out.append({"id": q["id"], "set": s, "anchored": q.get("anchored"), "cands": cands})
    return out


def sign_two_sided(w, l):
    n = w + l
    return min(1.0, 2 * sum(comb(n, i) for i in range(0, min(w, l) + 1)) / 2 ** n) if n else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    qs = load(args)
    fused = [q for q in qs if q["cands"]]
    usable = [q for q in fused if any(c["gold"] for c in q["cands"])]
    n = len(usable)
    ranks = {a: [] for a in AGG}
    for q in usable:
        for a, f in AGG.items():
            sc = [f(c["crit"]) for c in q["cands"]]
            order = sorted(range(len(sc)), key=lambda k: (-sc[k], k))   # ties keep the pipeline's candidate order
            pos = {k: i + 1 for i, k in enumerate(order)}
            ranks[a].append(min(pos[k] for k, c in enumerate(q["cands"]) if c["gold"]))
    print(f"{len(qs)} questions: {sum(1 for q in qs if q['anchored'])} anchored (no fusion), {len(fused)} fused, "
          f"{n} with a gold passage among the candidates\n")
    summ = {"n_questions": len(qs), "n_fused": len(fused), "n_evaluated": n, "aggregators": {}, "paired_vs_CQ": {},
            "ranks": ranks}
    for a, rk in ranks.items():
        h1, h5, h10 = (sum(r <= k for r in rk) for k in (1, 5, 10))
        mrr = sum(1 / r for r in rk) / n
        summ["aggregators"][a] = {"hits@1": h1, "hits@5": h5, "hits@10": h10, "mrr": round(mrr, 3)}
        print(f"{LABEL[a]:32s} hits@1 {h1:3d}  hits@5 {h5:3d}  hits@10 {h10:3d}  MRR {mrr:.3f}")
    print()
    for a in AGG:
        if a == "CQ":
            continue
        w = sum(x < y for x, y in zip(ranks["CQ"], ranks[a]))
        l = sum(x > y for x, y in zip(ranks["CQ"], ranks[a]))
        summ["paired_vs_CQ"][a] = {"CQ_better": w, "CQ_worse": l, "tie": n - w - l}
        print(f"Choquet vs {LABEL[a]:32s} gold ranked higher {w:2d}, lower {l:2d}, same {n - w - l:2d} "
              f"(two-sided sign test p = {sign_two_sided(w, l):.3f})")
    A = summ["aggregators"]
    d = A["CQ"]["hits@5"] - A["WAM"]["hits@5"]
    pw = summ["paired_vs_CQ"]["WAM"]
    if d >= 2 and pw["CQ_better"] > pw["CQ_worse"]:
        verdict = "Choquet better than its additive counterpart"
    elif d <= -2:
        verdict = "negative result: additive counterpart better"
    else:
        verdict = "equivalent to its additive counterpart (interpretability, no accuracy claim)"
    fusion = A["CQ"]["hits@5"] >= max(A["LLM"]["hits@5"], A["HYB"]["hits@5"]) + 2
    print(f"\npre-registered verdict: {verdict}; fusion beats single signals by >= 2 hits@5: {fusion}")
    if args.out:
        json.dump(summ, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
