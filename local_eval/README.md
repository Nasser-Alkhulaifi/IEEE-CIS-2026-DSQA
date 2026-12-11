# Local evaluation

These scripts are how we ran and compared versions of the solution on our own GPUs. Every number in `results/` and in the paper comes from these tools. Run them from this folder, after the setup in the main README and `pip install -r ../requirements-local-eval.txt`.

## 1. Corpus and questions

The official corpus is not released. We rebuilt a 176-document local corpus from public sources:

```bash
python fetch_corpus.py --list corpus_rep_manifest.txt --out corpus_rep
```

arXiv serves the latest version of each paper, so a few files may differ from the copies we used. `corpus_urls.txt` is the smaller first corpus (source papers of the organiser samples and named distractors). `corpus_tools/` holds the scripts that selected topical and near-duplicate arXiv distractors through the arXiv API (corpora `corpus_big/` and `corpus_huge/`).

The organiser sample questions are not redistributed here. Copy `sample/sample_qa.json` from the [starter kit](https://github.com/jucls/IEEE-CIS-DSQA-Starter-Kit) into this folder. Our own questions are in `../benchmark/`.

## 2. End-to-end runs

`harness.py` runs `answer()` of a submission folder over a question file and stores, per question, the answer, the retrieved context and retrieval diagnostics. On GPUs smaller than an H100 it loads the 32B model in 4-bit NF4 (bitsandbytes). It disables the run-level time governor and scales the generation time caps (`DSQA_TIME_SCALE`, default 8), identically for every system compared.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false DSQA_PREFILL_CHUNK=512
python harness.py --system dsqa --sub ../solution --corpus corpus_rep --qa sample_qa.json \
    --out results/sample_v10.json
python harness.py --system dsqa --sub ../solution --corpus corpus_rep --qa ../benchmark/fresh_qa.json \
    --out results/fresh_v10.json
```

Settings we used: two 16 GB GPUs, `DSQA_GPU_MEM=11GiB` per GPU (default), CPU offload up to 48 GiB. To run without quantisation on a large GPU, set `DSQA_NO_QUANT=1`. Runs are resumable: questions already answered in `--out` are skipped.

## 3. Answer-step re-runs on identical evidence

To compare two answer prompts without retrieval noise, re-run only the answer step on the contexts stored by a harness run. Configuration switches of the pipeline (`dsqa_pipeline.DEFAULT_CFG`) are passed as JSON. For example, the system without the spotlight (the "base" of the paper's Table II):

```bash
python rerun_answer_step.py --from results/fresh_v10.json --out results/fresh_base.json --cfg '{"spotlight": false}'
```

## 4. Choquet ablation (paper Fig. 2)

This runs the retrieval stage only, with the submitted code unchanged. For every candidate passage it records the three criteria the Choquet integral receives:

```bash
python choquet_ablation.py --sub ../solution --corpus corpus_rep --qa sample_qa.json \
    --qa ../benchmark/fresh_qa.json --qa ../benchmark/fresh2_qa.json --qa ../benchmark/fresh3_qa.json \
    --out results/choquet_ablation.json
python ../analysis/ablation.py --raw results/choquet_ablation.json
```

Our run took 57 minutes for 126 questions on two 16 GB GPUs. Its output, without passage text, is `../results/choquet_ablation_candidates.json`.
