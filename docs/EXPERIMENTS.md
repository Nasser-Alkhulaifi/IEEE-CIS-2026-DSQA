# Evaluation protocol, decisions and results

This file summarises how every change to the solution was evaluated and decided. [`solution/METHODS.md`](../solution/METHODS.md) holds the component-level description and the full development log, version by version.

## Protocol

**Question sets.** The organisers' 25 sample questions (10 DONES, 15 AI; [starter kit](https://github.com/jucls/IEEE-CIS-DSQA-Starter-Kit)) are built like the hidden benchmark. We analysed failures on them, so they are in-sample for every change after the first. We therefore wrote 139 questions of our own ([`benchmark/`](../benchmark/)):

| Set | Questions | DONES / AI | How it was written |
|---|---|---|---|
| `fresh_qa.json` | 44 | 26 / 18 | from passages drawn at random with a fixed seed, never used by an earlier question |
| `fresh2_qa.json` | 41 | 20 / 21 | same procedure, written before any system output on it |
| `fresh3_qa.json` | 16 | 7 / 9 | same procedure |
| `hard_qa.json` | 18 | 8 / 10 | multi-step questions in the style of the organiser samples |
| `rep_qa.json` | 20 | 9 / 11 | questions in the style of the organiser samples |

Question types follow the organisers' labels (factual, causal, comparative, procedural, predictive), and the sets include calculation and false-premise questions. Before grading, every reference of the three random-passage sets was checked against its source text by an independent auditor (`benchmark/reference_audit.json`).

**Corpus.** We used 176 public PDFs collected from the organisers' list of source websites, with topical distractors (`local_eval/corpus_rep_manifest.txt`). For the anchoring tests we also used a 278-document corpus with near-duplicate papers (`local_eval/corpus_tools/`).

**Grading.** Each answer was graded blind against a criterion written before any answer existed (`benchmark/criteria/`). System labels were shuffled per question, and every verdict was strictly binary.

**Isolation.** To compare two answer prompts, we re-ran only the answer step on the identical stored evidence (`local_eval/rerun_answer_step.py`). A prompt change is therefore never confounded with retrieval.

**Decision rules.** For every change, the rule for adopting it was written to a log before its outputs were read. A typical rule was "net gain of at least two questions with at most one loss". We report exact sign tests on discordant pairs and Wilson 95% intervals.

**Hardware.** Locally the model ran in 4-bit NF4 quantisation on two 16 GB GPUs, with generation time caps scaled; `local_eval/harness.py` applies the same accommodations to every system compared.

## Calibration: why held-out questions were necessary

Version v5 added answer-writing features designed from organiser failures. It beat its predecessor v2 on the organiser samples (16 vs 14 of 25) but lost on the public leaderboard (63.81 vs 68.10). Our random-passage questions ranked the two as the leaderboard did: key facts appeared in 37 vs 35 of 44 answers, for v2. Strict blind grading of v2 on the organiser samples gave 66%, close to its public 68.10. After this, organiser samples were only ever used together with held-out sets.

## Version history (public leaderboard, half of the hidden benchmark)

| Version | Main change | Public score |
|---|---|---|
| first version (2 Dec) | lexical (BM25) retrieval | 61.43 |
| v2 | hybrid BM25 + dense retrieval, query expansion, evidence-first ("quote") answers | 68.10 |
| v3–v5 | title anchoring, capped two-stage answers, premise and quantity forms | v5: 63.81 |
| v6 | back to v2's answer writing; kept only mechanisms with verifiable effects (anchoring, whole-paper reading, arithmetic check incl. the analysis) | not submitted |
| v8 | arithmetic check for results stated before their formula | not submitted |
| **v10 (submitted)** | question-gated key-statement spotlight | **67.62** |

Public accuracies are multiples of 1/210, which implies 35 and 15 questions per domain. One answer in the smaller domain therefore moves the score by 3.33 points.

## Results of the submitted mechanisms

Recompute them with `python analysis/paper_numbers.py`, `python analysis/fuzzy_measure.py` and `python analysis/ablation.py`.

**Spotlight (C2)**, base = v8 (no spotlight), full = v10, on identical evidence:

| Question set | n | Base | Full | W/L | one-sided p |
|---|---|---|---|---|---|
| Organiser samples (in-sample for the gate) | 25 | 14 | 16 | 2/0 | 0.25 |
| Held-out explanatory | 69 | 55 | 59 | 9/5 | 0.21 |
| organiser-style sets | 28 | 20 | 24 | 4/0 | 0.06 |
| random-passage sets | 41 | 35 | 35 | 5/5 | – |
| Held-out factual (gate closed, identical answers) | 60 | 50 | 50 | 0/0 | – |

**Choquet fusion (C1).** This was tested after submission, on the retrieval stage only. The rule ([`results/prereg_choquet_ablation.json`](../results/prereg_choquet_ablation.json)) was written before the run. On the 70 questions with a gold passage among the candidates, the Choquet integral and the weighted mean with the same Shapley weights ranked a gold passage in the top five for 66 questions each, and placed the first gold passage differently for only 2. By the rule they are equivalent, so we claim interpretability, not accuracy, for the non-additive form. Fusion moved the first gold passage up more often than down compared with the model's judgement alone (15 vs 6) and with the hybrid score alone (18 vs 7). It missed the pre-registered margin of two more top-five hits.

**Arithmetic verifier (C3).** Replayed over 1,047 distinct archived answers, the reversed-formula check matched 35 statements and changed two, both correctly. No correct value was changed.

## Rejected variants

Each variant below failed the rule registered before its outputs were read.

| Variant | Result | Failure mechanism |
|---|---|---|
| Spotlight on every question | 15 vs 14 of 25 (loses S15; a first version also lost S7) | false premise accepted; wrong rounding |
| Spotlight for fact questions with premise, condition and table checks | organiser factual 9 → 6 of 13 | highlighted candidates override the checks |
| Key statements chosen by the model's own sentence-level P(Yes) | net −2, no win | on-topic sentences anchor wrong mechanisms |
| Question placed both before and after the evidence | organiser 1–16: 10 → 9 | no gain; one calculation slip |
| Two answers, the model selects (chain-of-thought / log-probability) | chain-of-thought: position bias; log-probability: right on 5 of 10 disagreements | chance-level selection |
| Two answers, model-free evidence-precision selector | right on 5 of 16 disagreements (always spotlight: 11) | worse than no selection |
| Merging the two answers | 9 of 16 disagreements (spotlight alone: 11) | keeps wrong values; imports contradictions |

Earlier rejections (v3–v5) are listed in `solution/METHODS.md`. They include a single-call answer-first format, reading only the most likely document, a conflict rule preferring the most relevant document, and repeating the best passages before the question.

The two answers with and without the spotlight fail on nearly disjoint questions. On the 41 random-passage questions, both were right on 30, one only on 5 and 5, and both were wrong on 1. A per-question oracle would reach 71 of 81 explanatory questions instead of 66, but none of the selectors above could exploit this.
