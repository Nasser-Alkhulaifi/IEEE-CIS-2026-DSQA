# Results

| File | Content |
|---|---|
| `paired_outcomes.csv` | one row per question and comparison: set, style, domain, gate (explanatory), blind verdict for the system without the spotlight (`base_correct`) and for the submitted system (`full_correct`), on identical evidence |
| `graded_answers.jsonl` | the exact answers that were graded, with their criterion and verdict (organiser questions are given by id only; their text is in the starter kit) |
| `prereg_choquet_ablation.json` | the decision rule for the Choquet ablation, written before the run (it refers to the gold sources by their original file names) |
| `choquet_ablation_candidates.json` | recorded criteria of every reranked candidate in the Choquet ablation, without passage text, with gold flags |
| `ablation_gold_definitions.json` | how gold passages were identified: regular expressions written from the organiser references, and document pages from the reference audit |

Set names: `organiser25` = organiser samples; `f1exp`, `f2exp`, `f3exp` = explanatory questions of the three random-passage sets; `hexp`, `rexp` = explanatory questions of the hard and rep sets; `factual60` = non-explanatory questions of the random-passage sets (the gate keeps them on the unchanged path, so both systems give identical answers).

All verdicts are strict binary judgements by blind LLM-agent graders with shuffled system labels (see `../docs/EXPERIMENTS.md`). `python ../analysis/paper_numbers.py` and `python ../analysis/ablation.py` reproduce the reported numbers from these files.
