#!/usr/bin/env python3
"""Re-run ONLY the answer step of the pipeline on the exact evidence of an earlier end-to-end run.

Retrieval is held fixed: the contexts stored by harness.py are fed to Pipeline.generate_answer with the same
LLM call, answer parsing and arithmetic checks as the full pipeline. This is how every answer-prompt change
(e.g. the spotlight, C2) was compared with the previous system on identical evidence.

usage: python rerun_answer_step.py --from results/answers_base.json --out results/answers_new.json \
           [--sub ../solution] [--cfg '{"spotlight": false}'] [--ids 1,2]
"""
import argparse
import json
import os
import sys
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", default=os.path.join(HERE, "..", "solution"))
    ap.add_argument("--from", dest="src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--cfg", default="{}")
    ap.add_argument("--embed", default=os.path.join(HERE, "..", "solution", "embed_model"))
    ap.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    args = ap.parse_args()

    import harness
    harness.patch_transformers()
    sub = os.path.abspath(args.sub)
    harness.patch_dsqa(sub, float(os.environ.get("DSQA_TIME_SCALE", "8")),
                       int(os.environ.get("DSQA_BATCH_TOKENS", "4096")))
    import dsqa_pipeline as P
    from dsqa_llm import OlmoLLM
    from dsqa_arith import check_and_fix, check_with_analysis
    try:
        from dsqa_arith import check_reversed
    except Exception:  # noqa
        check_reversed = None

    emb = None
    try:
        from sentence_transformers import SentenceTransformer
        st = SentenceTransformer(args.embed, device="cuda")
        st.half()
        pf = os.path.join(args.embed, "dsqa_prefix.json")
        pre = json.load(open(pf)) if os.path.exists(pf) else {}
        emb = SimpleNamespace(model=st, qprefix=pre.get("query", "Represent this sentence for searching relevant passages: "),
                              dprefix=pre.get("passage", ""))
        print(f"[gen] embedder loaded from {args.embed}", flush=True)
    except Exception as e:  # noqa
        print(f"[gen] embedder unavailable: {type(e).__name__}: {e}", flush=True)

    src = json.load(open(args.src))
    ids = [i.strip() for i in args.ids.split(",") if i.strip()] or sorted(src, key=int)
    llm = OlmoLLM(args.model, log=print)
    pipe = object.__new__(P.Pipeline)
    pipe.cfg = P.load_cfg(json.loads(args.cfg))
    pipe.llm, pipe.log, pipe.dense = llm, print, emb
    print(f"[gen] cfg: {pipe.cfg}", flush=True)
    out = json.load(open(args.out)) if os.path.exists(args.out) else {}
    for q in ids:
        if q in out or q not in src or not src[q].get("context"):
            continue
        r = src[q]
        t0 = time.time()
        try:
            ans = P.Pipeline.generate_answer(pipe, r["question"], r["context"], 0)
            if ans:
                ans = check_and_fix(ans, log=print)
                ans = check_with_analysis(ans, getattr(pipe, "_last_analysis", ""), log=print)
                if check_reversed:
                    ans = check_reversed(ans, log=print)
        except Exception as e:  # noqa
            ans = ""
            print(f"[gen] Q{q} failed: {type(e).__name__}: {e}", flush=True)
        out[q] = {k: r.get(k) for k in ("question", "reference", "domain", "type", "lock", "context_tokens", "context_docs")}
        out[q].update({"answer": ans, "base_answer": r.get("answer"), "spot": getattr(pipe, "_last_spot", ""),
                       "analysis": getattr(pipe, "_last_analysis", ""), "seconds": round(time.time() - t0, 1)})
        json.dump(out, open(args.out + ".tmp", "w"), indent=1)
        os.replace(args.out + ".tmp", args.out)
        print(f"[gen] Q{q:<4} {out[q]['seconds']:6.1f}s same={ans == r.get('answer')} -> {ans[:150]!r}", flush=True)
    print(f"[gen] done: {len(out)} answers", flush=True)


if __name__ == "__main__":
    main()
