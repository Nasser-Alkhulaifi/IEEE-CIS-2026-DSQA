#!/usr/bin/env python3
"""Recompute the spotlight results (paper Table II and Section V) from results/paired_outcomes.csv.

Each row is one question graded blind for two systems that saw identical evidence:
  base = the submitted system without the gated spotlight (C2), full = the submitted system.
Counts, exact one-sided sign tests on discordant pairs, Wilson 95% intervals, the domain split and the
oracle / error-independence figures are printed. Standard library only.

usage: python analysis/paper_numbers.py
"""
import csv
import math
import os
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROWS = list(csv.DictReader(open(os.path.join(ROOT, "results", "paired_outcomes.csv"))))
for r in ROWS:
    for k in ("explanatory", "base_correct", "full_correct"):
        r[k] = int(r[k])

HELD_EXPL = {"f1exp", "f2exp", "f3exp", "hexp", "rexp"}


def sign_test_one_sided(wins, losses):
    n = wins + losses
    return sum(comb(n, k) for k in range(wins, n + 1)) / 2 ** n if n else float("nan")


def wilson(k, n, z=1.959963984540054):
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def summary(name, rows):
    n = len(rows)
    b = sum(r["base_correct"] for r in rows)
    f = sum(r["full_correct"] for r in rows)
    w = sum(r["full_correct"] > r["base_correct"] for r in rows)
    l = sum(r["full_correct"] < r["base_correct"] for r in rows)
    lo, hi = wilson(f, n)
    p = sign_test_one_sided(w, l)
    ptxt = f"{p:.3f}" if w + l and w > l else "  -  "
    print(f"{name:34s} n={n:3d}  base={b:3d}  full={f:3d}  W/L={w}/{l}  p={ptxt}  full 95% CI {100 * lo:.1f}-{100 * hi:.1f}%")
    return n, b, f


def main():
    print("Table II (paired effect of the gated spotlight on identical evidence)")
    org = [r for r in ROWS if r["set"] == "organiser25"]
    summary("Organiser samples (in-sample)", org)
    summary("  explanatory", [r for r in org if r["explanatory"]])
    held = [r for r in ROWS if r["set"] in HELD_EXPL]
    summary("Held-out explanatory", held)
    summary("  organiser-style", [r for r in held if r["style"] == "organiser-style"])
    summary("  random-passage", [r for r in held if r["style"] == "random-passage"])
    summary("Held-out factual (gate closed)", [r for r in ROWS if r["set"] == "factual60"])

    print("\nDomain-balanced accuracy on the organiser samples")
    for sys_ in ("base_correct", "full_correct"):
        acc = []
        for dom in ("DONES", "AI Papers"):
            rows = [r for r in org if r["domain"] == dom]
            acc.append(sum(r[sys_] for r in rows) / len(rows))
        print(f"  {sys_.split('_')[0]:4s}: {100 * sum(acc) / 2:.1f}%  (DONES {100 * acc[0]:.0f}%, AI {100 * acc[1]:.0f}%)")

    print("\nHeld-out explanatory questions by domain")
    for dom in ("DONES", "AI Papers"):
        summary(f"  {dom}", [r for r in held if r["domain"] == dom])

    print("\nAll explanatory questions (organiser + held-out)")
    expl = [r for r in org if r["explanatory"]] + held
    summary("  all explanatory", expl)
    both = sum(r["base_correct"] and r["full_correct"] for r in expl)
    neither = sum(not r["base_correct"] and not r["full_correct"] for r in expl)
    print(f"  oracle (either reading right): {len(expl) - neither} of {len(expl)}; both right {both}, both wrong {neither}")
    rnd = [r for r in held if r["style"] == "random-passage"]
    print("  random-passage error independence: both right {}, only base {}, only full {}, both wrong {}".format(
        sum(r["base_correct"] and r["full_correct"] for r in rnd),
        sum(r["base_correct"] and not r["full_correct"] for r in rnd),
        sum(r["full_correct"] and not r["base_correct"] for r in rnd),
        sum(not r["base_correct"] and not r["full_correct"] for r in rnd)))


if __name__ == "__main__":
    main()
