# Finding and Reading the Right Evidence: Choquet Fusion and Question-Gated Evidence Spotlighting

**Nasser Alkhulaifi**, Lab for Uncertainty in Data and Decision Making and Computational Optimisation and Learning (COL) Lab, School of Computer Science, University of Nottingham ([Nasser.Alkhulaifi@nottingham.ac.uk](mailto:Nasser.Alkhulaifi@nottingham.ac.uk))

This repository contains our solution to the [IEEE CIS 2026 Technical Challenge on Domain-Specific Question Answering with LLMs](https://cis.taskforce.ieee.org/gpais/tc-domain-qa-llms/). It also holds the local benchmark and the evaluation records behind our technical-innovation paper.

The challenge fixes the language model (OLMo-3.1-32B-Instruct), the hardware (one H100) and the time budget (one hour, indexing included). Questions cover two domains, the IFMIF-DONES neutron source and the AI research literature, and are answered from a document corpus that can be queried only at evaluation time. The code in [`solution/`](solution/) is **byte-identical** to the archive we submitted (`dsqa_submission_v10_final.zip`, SHA-256 `e068214f27260a7094cdf40e560911cb4376cc4e3d43cc2cc4d273a764d06708`). Only the 218 MB weight file of the bundled embedding model is downloaded separately.

## Method in brief

Once retrieval placed the deciding passage in the context, our remaining errors were judgement errors over the evidence. We address them with three inspectable mechanisms on top of a standard hybrid retrieval pipeline (BM25, dense retrieval with `Snowflake/snowflake-arctic-embed-m-v1.5`, hypothetical-document query expansion, and title anchoring for questions that name their paper):

| | Mechanism | Where |
|---|---|---|
| C1 | **Choquet evidence fusion.** A discrete Choquet integral combines the model's own relevance probability P(Yes), a hybrid lexical-dense score and a document prior, under a fuzzy measure with reported Shapley and interaction indices. | `dsqa_index.py` (`_MU`, `choquet`), `dsqa_pipeline.py` (`retrieve`) |
| C2 | **Question-gated key-statement spotlight.** For explanatory questions only, the six evidence sentences closest to the question are repeated just before it. Nothing is removed from the evidence; all other questions take an unchanged path. | `dsqa_spot.py`, `dsqa_pipeline.py` (`generate_answer`) |
| C3 | **Deterministic arithmetic verification.** Every calculation written in the answer and its analysis is re-evaluated, including results stated before their formula, with no extra model call. | `dsqa_arith.py` |

[`solution/METHODS.md`](solution/METHODS.md) describes every component and the development history, version by version. [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) gives the evaluation protocol, the pre-registered decision rules and all results, including the variants we rejected.

## Main results

| Evaluation | Result |
|---|---|
| Public leaderboard (half of the hidden benchmark) | 67.62 (domain-balanced accuracy) |
| Organiser sample questions, without vs with the spotlight | 14 vs 16 of 25 (2 wins, 0 losses; in-sample for the gate) |
| 69 held-out explanatory questions, without vs with the spotlight | 55 vs 59 (9 wins, 5 losses; organiser-style sets 4 wins, 0 losses) |
| Choquet fusion vs the weighted mean with the same Shapley weights, 70 questions | gold passage in the top 5 for 66 vs 66 (equivalent ranking quality; see the paper) |
| Arithmetic verifier replayed on 1,047 archived answers | 2 corrections, both right; no correct value changed |

## Repository layout

```
solution/              the submitted code, byte-identical to the submitted archive
  main.py              entry point: answer(question, corpus_dir, model_id) -> str
  dsqa_*.py            parsing, indices, LLM wrapper, pipeline, prompts, spotlight, arithmetic check
  embed_model/         configuration and tokenizer of the bundled embedding model (weights: see below)
  CHECKSUMS.sha256     SHA-256 of every file in the submitted archive
scripts/
  fetch_embed_model.py downloads the embedding model weights and checks them against the submitted file
  build_submission.py  rebuilds the submission zip and verifies it file by file
local_eval/            running the solution on local GPUs (4-bit), answer-step re-runs, Choquet ablation, corpus
benchmark/             our 139 questions with references, grading criteria and the reference audit
results/               blind grades, graded answers, Choquet ablation data, pre-registration
analysis/              recomputes the numbers reported in the paper (CPU only)
tests/                 unit tests (CPU only)
docs/EXPERIMENTS.md    protocol, decision rules, version history and all results
```

## Reproducing the submitted solution

**1. Environment** (Python 3.10–3.12; versions pinned to the challenge's evaluation environment):

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu126   # CUDA build for your driver
pip install -r requirements.txt
```

**2. Embedding model weights.** These are downloaded from Hugging Face and saved in fp16 exactly as for the submission:

```bash
python scripts/fetch_embed_model.py
```

**3. Submission archive.** Rebuild it and check every file against the submitted one:

```bash
python scripts/build_submission.py --out dsqa_submission.zip
python -m pytest -q tests          # integrity, fuzzy measure, arithmetic check, gate
```

**4. Run.** The solution follows the challenge contract: one call per question, with the corpus folder and model id. The first call parses the corpus while the model loads, and later calls reuse the index.

```python
import sys; sys.path.insert(0, "solution")
from main import answer
print(answer("Why does ZeroDiff train a second representation generator?",
             "/path/to/corpus_pdfs", "allenai/Olmo-3.1-32B-Instruct"))
```

The model needs about 64 GB of GPU memory in bf16 (one H100, as in the evaluation). Generation is greedy. FlashAttention-2 is used when installed, with an automatic fallback to SDPA.

## Local evaluation and the paper's experiments

[`local_eval/README.md`](local_eval/README.md) explains how we ran the solution on two 16 GB GPUs. The model was loaded in 4-bit NF4 through `harness.py`, identically for every system compared. That README also covers the 176-document corpus we used (rebuilt from public URLs with `corpus_rep_manifest.txt`), the answer-step re-runs on identical evidence, and the Choquet ablation. Answers from a 4-bit local run are not identical to bf16 answers on an H100.

The paper's numbers can be recomputed without a GPU from the committed records:

```bash
python analysis/paper_numbers.py   # spotlight: Table II, domain split, oracle and error independence
python analysis/fuzzy_measure.py   # Table I: fuzzy measure, Shapley values, interaction indices
python analysis/ablation.py        # Choquet ablation and its pre-registered verdict (Fig. 2)
python analysis/figures.py         # redraws the ablation figure (needs matplotlib)
```

## Data and third-party components

- **Evaluation corpus and hidden questions.** These are not released by the organisers. The 25 organiser sample questions are in the official [starter kit](https://github.com/jucls/IEEE-CIS-DSQA-Starter-Kit) (`sample/sample_qa.json`, MIT licence); our records refer to them by id.
- **Local corpus.** The local corpus consists of public papers and reports that we do not redistribute. `local_eval/corpus_rep_manifest.txt` lists their sources.
- **Models.** [`allenai/Olmo-3.1-32B-Instruct`](https://huggingface.co/allenai/Olmo-3.1-32B-Instruct) is the challenge model and is not included. [`Snowflake/snowflake-arctic-embed-m-v1.5`](https://huggingface.co/Snowflake/snowflake-arctic-embed-m-v1.5) is bundled with the submission; see its model card for the licence.
- **Grading protocol.** The blind grading protocol and results are described in `docs/EXPERIMENTS.md`.

## Licence

The code, benchmark and records in this repository are released under the [MIT licence](LICENSE). The licences of the third-party models and of the corpus documents are those of their owners.
