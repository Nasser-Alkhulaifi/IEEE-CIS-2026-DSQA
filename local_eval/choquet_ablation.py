#!/usr/bin/env python3
"""Choquet-fusion ablation for the Phase 2 paper (retrieval stage only, no answers generated).

For every question that is not anchored to a named paper, the v10 retrieval stage is run exactly as
Pipeline.answer() runs it at level 0 (LLM query expansion, first stage, LLM P(Yes) judgements). A recorder
wrapped around dsqa_pipeline.choquet stores, for every candidate passage, the three criteria the Choquet
integral receives (LLM relevance, normalised hybrid lexical-dense score, document prior) together with the
passage's document, page and text. Aggregators are compared offline from this file.

The submission code is imported unchanged; only the recorder and a capture of the candidate list are added.

usage: python choquet_ablation.py --sub ../solution --corpus corpus_rep --qa sample_qa.json \
           --qa ../benchmark/fresh_qa.json --qa ../benchmark/fresh2_qa.json --qa ../benchmark/fresh3_qa.json \
           --out results/choquet_ablation.json
then: python ../analysis/ablation.py --raw results/choquet_ablation.json
"""
import argparse
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import harness  # noqa: E402  (local-hardware accommodations shared with every earlier run)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--qa", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    args = ap.parse_args()

    harness.patch_transformers()
    sub = os.path.abspath(args.sub)
    harness.patch_dsqa(sub, float(os.environ.get("DSQA_TIME_SCALE", "8")),
                       int(os.environ.get("DSQA_BATCH_TOKENS", "4096")))
    import dsqa_pipeline

    rec = []
    orig_choquet = dsqa_pipeline.choquet

    def recording_choquet(values, *a, **k):
        rec.append([float(v) for v in values])
        return orig_choquet(values, *a, **k)

    dsqa_pipeline.choquet = recording_choquet
    cap = {}
    P = dsqa_pipeline.Pipeline
    FS = P.first_stage

    def first_stage(self, *a, **k):
        r = FS(self, *a, **k)
        cap["cand"] = [int(c) for c in r[0]]
        return r

    P.first_stage = first_stage

    mod = harness.load_module(os.path.join(sub, "main.py"), "dsqa_submission_main")
    st = mod._get_state(os.path.abspath(args.corpus), args.model)
    pipe, C = st["pipe"], st["corpus"]
    print(f"[abl] corpus {C.n_docs} docs, {len(C.chunks)} chunks; cfg {pipe.cfg}", flush=True)

    out = {}
    if os.path.exists(args.out):
        try:
            out = json.load(open(args.out))
        except Exception:
            out = {}
    t_run = time.time()
    for qa_path in args.qa:
        for x in json.load(open(qa_path)):
            key = str(x["id"])
            if key in out:
                continue
            t0 = time.time()
            r = {"id": x["id"], "domain": x["domain"], "question": x["question"],
                 "set": os.path.basename(qa_path)}
            try:
                d, why = C.anchor_doc(x["question"], None)
                if d is not None and C.doc_words[d] * 1.45 <= pipe.cfg["whole_doc_budget"]:
                    r["anchored"] = C.docs[d]["name"]
                    r["anchor_rule"] = str(why)
                else:
                    rec.clear()
                    cap.clear()
                    scored, info, prior, rel_map = pipe.retrieve(x["question"], 0)
                    cand = cap.get("cand", [])
                    r["n_cand"] = len(cand)
                    r["n_rec"] = len(rec)
                    if len(rec) == len(cand) and cand:
                        r["cands"] = [{"doc": C.docs[C.chunks[ci]["doc"]]["name"], "idx": int(C.chunks[ci]["idx"]),
                                       "page": int(C.chunks[ci]["page"]), "text": C.chunks[ci]["text"],
                                       "crit": rec[k]} for k, ci in enumerate(cand)]
                    else:
                        r["warning"] = "no LLM judgements recorded (rerank skipped or failed)"
                    r["expansion"] = harness.CAPTURE.get("expansion")
            except Exception:
                r["error"] = traceback.format_exc()[-2000:]
            r["seconds"] = round(time.time() - t0, 1)
            out[key] = r
            tmp = args.out + ".tmp"
            json.dump(out, open(tmp, "w"), ensure_ascii=False)
            os.replace(tmp, args.out)
            print(f"[abl] Q{key} {r['seconds']:6.1f}s anchored={r.get('anchored')} n_cand={r.get('n_cand')} "
                  f"n_rec={r.get('n_rec')} err={'error' in r}", flush=True)
    print(f"[abl] done: {len(out)} questions, {time.time() - t_run:.0f}s", flush=True)


if __name__ == "__main__":
    main()
