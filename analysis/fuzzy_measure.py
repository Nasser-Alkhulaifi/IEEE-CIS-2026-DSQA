#!/usr/bin/env python3
"""Indices of the fuzzy measure used by the Choquet evidence fusion (paper Table I).

The measure is read from the submitted code (solution/dsqa_index.py, _MU). Criteria: 0 = LLM relevance P(Yes),
1 = hybrid lexical-dense score, 2 = document prior. Prints the Shapley value of each criterion, the pairwise
interaction index (Grabisch, Fuzzy Sets Syst. 92, 1997) and the Mobius representation.

usage: python analysis/fuzzy_measure.py
"""
import os
import sys
from itertools import chain, combinations
from math import factorial as fact

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "solution"))
from dsqa_index import _MU as MU  # noqa: E402

NAMES = ["LLM relevance", "hybrid score", "document prior"]
N = (0, 1, 2)


def mu(s):
    return MU[frozenset(s)]


def subsets(s):
    s = list(s)
    return chain.from_iterable(combinations(s, r) for r in range(len(s) + 1))


def shapley(i):
    n = len(N)
    others = [j for j in N if j != i]
    return sum(fact(n - len(t) - 1) * fact(len(t)) / fact(n) * (mu(set(t) | {i}) - mu(t)) for t in subsets(others))


def interaction(i, j):
    n = len(N)
    rest = [k for k in N if k not in (i, j)]
    return sum(fact(n - len(t) - 2) * fact(len(t)) / fact(n - 1)
               * (mu(set(t) | {i, j}) - mu(set(t) | {i}) - mu(set(t) | {j}) + mu(t)) for t in subsets(rest))


def mobius(a):
    return sum((-1) ** (len(a) - len(b)) * mu(b) for b in subsets(a))


def main():
    print("fuzzy measure mu(S):")
    for s in subsets(N):
        if s:
            print(f"  {{{', '.join(NAMES[i] for i in s)}}}: {mu(s):.2f}")
    print("Shapley values:")
    for i in N:
        print(f"  {NAMES[i]:15s} {shapley(i):.3f}")
    print("interaction indices:")
    for i, j in combinations(N, 2):
        print(f"  {NAMES[i]} x {NAMES[j]}: {interaction(i, j):+.3f}")
    print("Mobius masses:")
    for s in subsets(N):
        if s:
            print(f"  {s}: {mobius(s):+.3f}")


if __name__ == "__main__":
    main()
