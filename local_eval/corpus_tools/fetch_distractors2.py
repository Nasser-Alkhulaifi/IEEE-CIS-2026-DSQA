#!/usr/bin/env python3
"""corpus_huge/: corpus_rep + ~200 more arXiv papers chosen to be *near-duplicates* of the gold
documents (same method names, same sub-topics), to test document identification and retrieval
robustness when the corpus is larger and full of close distractors (as the hidden corpus may be)."""
import os, sys
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # local_eval/
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_distractors as fd
fd.SRC = os.path.join(HERE, "corpus_rep")
fd.OUT = os.path.join(HERE, "corpus_huge")
fd.PER_QUERY = int(os.environ.get("PER_QUERY", "10"))
fd.QUERIES = [
    'abs:SimCLR', 'abs:BYOL OR abs:"momentum contrast"', 'abs:Mamba AND abs:"state space"', 'abs:"selective state space"',
    'abs:Krum AND abs:Byzantine', 'abs:"Byzantine-robust" AND abs:aggregation', 'abs:"counterfactual explanations" AND abs:immutable',
    'abs:"local explanations" AND abs:metrics AND abs:LIME', 'abs:"positional encoding" AND abs:"time series" AND abs:transformer',
    'abs:"generative retrieval" AND abs:"semantic ID"', 'abs:"e-commerce search" AND abs:generative', 'abs:"zero-shot learning" AND abs:diffusion',
    'abs:"general-purpose" AND abs:"artificial intelligence" AND abs:definition', 'abs:"fuzzy cognitive maps" AND abs:convergence',
    'abs:"numerical index" AND abs:"Banach space"', 'abs:"text-to-image" AND abs:gender AND abs:bias',
    'abs:chess AND abs:transformer AND abs:search',
    'abs:IFMIF-DONES OR abs:"IFMIF DONES"', 'abs:"IFMIF/EVEDA" OR abs:LIPAc', 'abs:"lithium target" AND abs:deuteron',
    'abs:"beam dump" AND abs:deuteron', 'abs:"high flux test module" OR abs:"irradiation module"', 'abs:"liquid lithium" AND abs:loop',
    'abs:"beam instrumentation" AND abs:"proton linac"',
]
if __name__ == "__main__":
    fd.main()
