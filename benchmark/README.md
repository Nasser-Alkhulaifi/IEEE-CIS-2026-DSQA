# Local benchmark

These are the 139 questions we wrote to test changes out of sample; the organisers' 25 samples are in the [starter kit](https://github.com/jucls/IEEE-CIS-DSQA-Starter-Kit). [`../docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md) describes how the sets were written and used.

| File | Questions | Source of the questions |
|---|---|---|
| `fresh_qa.json`, `fresh2_qa.json`, `fresh3_qa.json` | 44 + 41 + 16 | passages drawn at random with a fixed seed from the local corpus |
| `hard_qa.json`, `rep_qa.json` | 18 + 20 | written in the style of the organiser samples |

Each question file uses the format of the organisers' `sample_qa.json`: `id`, `domain` (`DONES` or `AI Papers`), `question_type`, `question` and the reference `answer`.

`criteria/<set>_criteria.json` maps each question id to the grading criterion. Criteria were written before any system answer existed and state what an answer must contain to be judged correct.

`reference_audit.json` records an independent check of the 101 random-passage references against the source documents: the status, the evidence (document and page) and, where needed, a proposed fix. Of the 101 references, 93 were confirmed, 4 were marked ambiguous and 4 needed a criteria fix. The cited document pages also define the gold passages of the Choquet ablation.

The questions refer to public documents listed in `../local_eval/corpus_rep_manifest.txt`.
