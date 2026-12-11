#!/usr/bin/env python3
"""Run a submission's answer() over the organiser sample questions on a local GPU box.

The challenge model needs ~64 GB in bf16; on smaller GPUs it is loaded 4-bit (NF4)
through bitsandbytes by patching AutoModelForCausalLM.from_pretrained, identically for
every system evaluated, so systems are compared under the same conditions.
For the DSQA submission the per-question time governor is disabled and generation
time caps are scaled (slow local GPUs), so that the local run exercises the same
pipeline that runs on the H100.

usage: harness.py --system dsqa|baseline --sub DIR --corpus DIR --out FILE
"""
import argparse
import importlib.util
import json
import os
import re
import sys
import time
import traceback

CAPTURE = {}


def patch_transformers():
    import torch
    import transformers
    from transformers import BitsAndBytesConfig

    compute = os.environ.get("DSQA_COMPUTE", "fp16")
    cdt = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[compute]
    wdt = torch.float16 if compute != "bf16" else torch.bfloat16
    n = torch.cuda.device_count()
    gpu_mem = os.environ.get("DSQA_GPU_MEM", "11GiB")
    orig = transformers.AutoModelForCausalLM.from_pretrained
    if os.environ.get("DSQA_NO_QUANT") == "1":
        print("[harness] no quantisation (model loaded as requested by the submission)", flush=True)
        return

    def patched(model_id, *args, **kw):
        kw.pop("torch_dtype", None)
        kw["dtype"] = wdt
        kw["device_map"] = "auto"
        mm = {i: gpu_mem for i in range(n)}
        mm["cpu"] = os.environ.get("DSQA_CPU_MEM", "48GiB")
        kw["max_memory"] = mm
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=cdt,
            bnb_4bit_use_double_quant=True)
        print(f"[harness] loading {model_id} 4-bit NF4, compute={compute}, attn={kw.get('attn_implementation')}, "
              f"max_memory={mm}", flush=True)
        return orig(model_id, *args, **kw)

    transformers.AutoModelForCausalLM.from_pretrained = patched


def patch_dsqa(sub_dir, time_scale, batch_tokens):
    sys.path.insert(0, sub_dir)
    import dsqa_llm
    import dsqa_pipeline

    dsqa_pipeline.PER_Q_BUDGET = 1e9
    dsqa_pipeline.HARD_DEADLINE = 1e12
    G = dsqa_llm.OlmoLLM.generate

    def gen(self, prompt, max_new_tokens=512, max_time=None):
        t0 = time.time()
        out = G(self, prompt, max_new_tokens=max_new_tokens,
                max_time=(max_time * time_scale if max_time else None))
        CAPTURE.setdefault("gens", []).append({"prompt_chars": len(prompt), "seconds": round(time.time() - t0, 1),
                                               "output": out})
        return out

    dsqa_llm.OlmoLLM.generate = gen
    Y = dsqa_llm.OlmoLLM.yes_probs

    def yp(self, prompts, max_batch_tokens=12000, max_batch=16):
        return Y(self, prompts, max_batch_tokens=min(max_batch_tokens, batch_tokens), max_batch=min(max_batch, 8))

    dsqa_llm.OlmoLLM.yes_probs = yp
    P = dsqa_pipeline.Pipeline
    GA, CL, EX = P.generate_answer, P.choose_lock, P.expand

    def ga(self, question, context, level):
        CAPTURE["context_docs"] = re.findall(r"^### (.*)$", context, re.M)
        CAPTURE["context"] = context
        try:
            CAPTURE["context_tokens"] = self.llm.count_tokens(context)
        except Exception:
            pass
        out = GA(self, question, context, level)
        return out

    def cl(self, *a, **k):
        r = CL(self, *a, **k)
        CAPTURE["lock"] = self.C.docs[r]["name"] if r is not None else None
        return r

    def ex(self, q):
        r = EX(self, q)
        CAPTURE["expansion"] = r
        return r

    RT = P.retrieve

    def rt(self, question, level, **kw):
        t0 = time.time()
        res = RT(self, question, level, **kw)
        if kw.get("reuse_expansion"):
            CAPTURE["refusal_retry"] = True
        scored, info, prior, rel_map = res
        try:
            CAPTURE["retrieval_seconds"] = round(time.time() - t0, 1)
            CAPTURE["ranked"] = [[self.C.docs[self.C.chunks[ci]["doc"]]["name"], int(self.C.chunks[ci]["idx"]),
                                  int(self.C.chunks[ci]["page"]), round(float(sc), 4),
                                  (None if not rel_map or rel_map.get(ci) is None else round(float(rel_map[ci]), 4))]
                                 for ci, sc in scored[:60]]
            CAPTURE["info"] = {k: v for k, v in info.items() if k != "names"}
            CAPTURE["names"] = [n for n, _, _ in info.get("names", [])]
        except Exception as e:  # noqa
            CAPTURE["capture_error"] = str(e)
        return res

    P.generate_answer, P.choose_lock, P.expand, P.retrieve = ga, cl, ex, rt


def patch_generate_chunked(chunk):
    """Local-hardware accommodation for systems that call model.generate directly
    (the official baseline): without FlashAttention (Turing GPUs) SDPA materialises
    heads x L x L scores, so long prompts are prefilled in chunks into a KV cache."""
    import torch
    from transformers import DynamicCache
    from transformers.generation.utils import GenerationMixin

    orig = GenerationMixin.generate

    def gen(self, *args, **kw):
        ids = kw.get("input_ids")
        if ids is None and args and hasattr(args[0], "shape"):
            ids = args[0]
            kw["input_ids"] = ids
            args = args[1:]
        if ids is not None and kw.get("past_key_values") is None and ids.shape[0] == 1 and ids.shape[-1] > chunk:
            cache = DynamicCache(config=self.config)
            L = int(ids.shape[-1])
            with torch.inference_mode():
                for s in range(0, L - 1, chunk):
                    e = min(s + chunk, L - 1)
                    self(input_ids=ids[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
            kw["past_key_values"] = cache
            CAPTURE["context_tokens"] = L
        return orig(self, *args, **kw)

    GenerationMixin.generate = gen


def patch_baseline(base_mod):
    orig = base_mod._build_index

    def wrapped(corpus_dir):
        res = orig(corpus_dir)
        try:
            import gc

            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass
        return res

    base_mod._build_index = wrapped


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, choices=["dsqa", "baseline"])
    ap.add_argument("--sub", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--qa", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_qa.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="allenai/Olmo-3.1-32B-Instruct")
    ap.add_argument("--ids", default="")
    ap.add_argument("--time-scale", type=float, default=float(os.environ.get("DSQA_TIME_SCALE", "8")))
    ap.add_argument("--batch-tokens", type=int, default=int(os.environ.get("DSQA_BATCH_TOKENS", "4096")))
    args = ap.parse_args()

    patch_transformers()
    sub = os.path.abspath(args.sub)
    if args.system == "dsqa":
        patch_dsqa(sub, args.time_scale, args.batch_tokens)
        if os.environ.get("DSQA_CHUNK_WRAP") == "1":
            # code without its own chunked prefill (the submitted v0): same local accommodation
            # as for the baseline, so that long prompts do not exhaust the Turing GPUs
            patch_generate_chunked(int(os.environ.get("DSQA_PREFILL_CHUNK", "512")))
        mod = load_module(os.path.join(sub, "main.py"), "dsqa_submission_main")
    else:
        sys.path.insert(0, sub)
        patch_generate_chunked(int(os.environ.get("DSQA_PREFILL_CHUNK", "512")))
        mod = load_module(os.path.join(sub, "main.py"), "baseline_submission_main")
        patch_baseline(mod)

    qa = json.load(open(args.qa))
    if args.ids:
        keep = {int(x) for x in args.ids.split(",")}
        qa = [x for x in qa if x["id"] in keep]
    results = {}
    if os.path.exists(args.out):
        try:
            results = json.load(open(args.out))
        except Exception:
            results = {}
    t_run = time.time()
    for x in qa:
        key = str(x["id"])
        if key in results and (results[key].get("answer") or "").strip():
            continue
        CAPTURE.clear()
        t0 = time.time()
        err = None
        try:
            ans = mod.answer(x["question"], os.path.abspath(args.corpus), args.model)
        except Exception:
            ans = None
            err = traceback.format_exc()[-3000:]
        dt = time.time() - t0
        rec = {"id": x["id"], "domain": x["domain"], "type": x["question_type"], "question": x["question"],
               "answer": ans if isinstance(ans, str) else None, "reference": x["answer"], "seconds": round(dt, 1),
               "error": err, "is_str": isinstance(ans, str)}
        rec.update({k: v for k, v in CAPTURE.items()})
        results[key] = rec
        tmp = args.out + ".tmp"
        json.dump(results, open(tmp, "w"), indent=1, ensure_ascii=False)
        os.replace(tmp, args.out)
        a1 = (ans or "").replace("\n", " ")[:160]
        print(f"[harness] {args.system} Q{x['id']:>2} {dt:7.1f}s  lock={CAPTURE.get('lock')}  "
              f"ctx={CAPTURE.get('context_tokens')}  -> {a1}", flush=True)
        if not (ans or "").strip():
            print(f"[harness] WARNING: empty answer for Q{x['id']} (error={err is not None})", flush=True)
    print(f"[harness] {args.system} done: {len(results)} answers, {time.time() - t_run:.0f}s", flush=True)


if __name__ == "__main__":
    main()
