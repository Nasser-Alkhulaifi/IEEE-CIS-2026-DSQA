"""Thin wrapper around the challenge model (Olmo-3.1-32B-Instruct) for
  * free-form generation (greedy, time-capped), and
  * pointwise relevance judgements (P(Yes) from a single forward pass).

The pipeline only uses the interface below, so it can be tested with a mock:
  build_prompt(system, user, prefix="") -> str
  count_tokens(text) -> int
  generate(prompt, max_new_tokens, max_time=None) -> str
  yes_probs(prompts) -> list[float]
"""

import gc
import os
import time


class OlmoLLM:
    def __init__(self, model_id, log=print):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.log = log
        t0 = time.time()
        self.tok = AutoTokenizer.from_pretrained(model_id)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        self.model = None
        self.yes_ids, self.no_ids = [], []
        last_err = None
        for attn in ("flash_attention_2", "sdpa", None):
            try:
                kw = dict(dtype=torch.bfloat16, device_map="cuda")
                if attn is not None:
                    kw["attn_implementation"] = attn
                self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
                self.attn = attn
                self.model.eval()
                self.device = next(self.model.parameters()).device
                self._selftest()
                break
            except Exception as e:  # noqa
                last_err = e
                self.log(f"[llm] load/self-test with attn={attn} failed: {type(e).__name__}: {str(e)[:300]}")
                self.model = None
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        if self.model is None:
            raise last_err
        self.eos_ids = []
        for t in ("<|endoftext|>", "<|im_end|>"):
            try:
                i = self.tok.convert_tokens_to_ids(t)
                if isinstance(i, int) and i >= 0 and i != self.tok.unk_token_id:
                    self.eos_ids.append(i)
            except Exception:
                pass
        if self.tok.eos_token_id is not None and self.tok.eos_token_id not in self.eos_ids:
            self.eos_ids.append(self.tok.eos_token_id)
        self.yes_ids = self._single_token_ids(["Yes", "yes", " Yes", "YES"])
        self.no_ids = self._single_token_ids(["No", "no", " No", "NO"])
        self.prefill_chunk = int(os.environ.get("DSQA_PREFILL_CHUNK", "1024"))
        # Prompt-lookup decoding (Saxena 2023; transformers assisted generation without a draft
        # model): candidate continuations are copied from n-gram matches in the prompt and verified
        # in one forward pass. With greedy decoding the output is the same as plain decoding, only
        # faster when the answer reuses wording/numbers of the evidence. 0 disables it.
        self.pld = int(os.environ.get("DSQA_PLD", "0"))   # v6: off by default (never validated on the target GPU)
        self.force_chunked = False
        self.tok_per_s = 25.0   # running estimate of decode speed
        self.prefill_tok_per_s = 6000.0
        if self.pld > 0:
            self._pld_selftest()
        self.load_time = time.time() - t0
        self.log(f"[llm] loaded in {self.load_time:.1f}s attn={self.attn} eos={self.eos_ids} "
                 f"yes={self.yes_ids} no={self.no_ids}")

    def _pld_selftest(self):
        """Prompt-lookup decoding is kept only if it reproduces plain greedy decoding exactly on
        this hardware/software stack (it is used on the unchunked prefill path only)."""
        text = ("The IFMIF-DONES facility uses a 40 MeV, 125 mA deuteron beam impinging on a liquid lithium "
                "target 25 mm thick that flows at 15 m/s; the beam footprint is 200 mm x 50 mm. ") * 6
        prompt = self.build_prompt("You are a precise technical assistant.",
                                   text + "\nList the numerical parameters given above with their units, "
                                          "one per line, then explain in one sentence what the facility is for.")
        saved, ok, why = self.pld, False, ""
        try:
            self.pld = 0
            a = self.generate(prompt, max_new_tokens=64)
            self.pld = saved
            t = time.time()
            b = self.generate(prompt, max_new_tokens=64)
            ok = (a == b) and len(a.strip()) > 0 and self.pld > 0   # pld is reset to 0 on a PLD failure
            why = f"same={a == b} {time.time() - t:.2f}s"
        except Exception as e:  # noqa
            why = f"{type(e).__name__}: {str(e)[:160]}"
            self.free()
        self.pld = saved if ok else 0
        self.log(f"[llm] prompt-lookup decoding {'ON' if ok else 'OFF'} ({why})")

    @staticmethod
    def degenerate(text):
        """Looping/garbled output (very low compressibility ratio)."""
        import zlib
        t = (text or "").strip()
        if len(t) < 300:
            return False
        return len(zlib.compress(t.encode("utf-8", "ignore"))) / len(t.encode("utf-8", "ignore")) < 0.12

    def _selftest(self):
        """Tiny padded batch forward + short generation: catches attention
        kernels that load but cannot run on this GPU."""
        torch = self.torch
        enc = [self.tok("Hello world, this is a test.", add_special_tokens=False)["input_ids"],
               self.tok("Hi", add_special_tokens=False)["input_ids"]]
        L = max(len(e) for e in enc)
        pad = self.tok.pad_token_id
        ids = torch.full((2, L), pad, dtype=torch.long)
        mask = torch.zeros((2, L), dtype=torch.long)
        for r, e in enumerate(enc):
            ids[r, L - len(e):] = torch.tensor(e, dtype=torch.long)
            mask[r, L - len(e):] = 1
        ids, mask = ids.to(self.device), mask.to(self.device)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False, logits_to_keep=1)
            if not torch.isfinite(out.logits.float()).all():
                raise RuntimeError("non-finite logits in self-test")
            g = self.model.generate(input_ids=ids[:1], attention_mask=mask[:1], max_new_tokens=3, do_sample=False,
                                    use_cache=True, pad_token_id=pad)
        if g.shape[-1] < ids.shape[-1] + 1:
            raise RuntimeError("generation self-test produced no tokens")
        del out, g, ids, mask, pos

    # ------------------------------------------------------------------
    def _single_token_ids(self, words):
        ids = []
        for w in words:
            try:
                enc = self.tok.encode(w, add_special_tokens=False)
            except Exception:
                continue
            if len(enc) == 1 and enc[0] not in ids:
                ids.append(enc[0])
        return ids

    def build_prompt(self, system, user, prefix=""):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            if not isinstance(text, str):
                raise TypeError("chat template did not return str")
        except Exception:
            text = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n"
                    f"<|im_start|>assistant\n")
        return text + prefix

    def count_tokens(self, text):
        try:
            return len(self.tok(text, add_special_tokens=False)["input_ids"])
        except Exception:
            return max(1, len(text) // 3)

    # ------------------------------------------------------------------
    def generate(self, prompt, max_new_tokens=512, max_time=None):
        torch = self.torch
        enc = self.tok(prompt, return_tensors="pt", add_special_tokens=False)
        input_ids = enc["input_ids"].to(self.device)
        attn = enc["attention_mask"].to(self.device)
        kw = dict(max_new_tokens=int(max_new_tokens), do_sample=False, use_cache=True,
                  pad_token_id=self.tok.pad_token_id)
        if self.eos_ids:
            kw["eos_token_id"] = list(self.eos_ids)
        if max_time:
            kw["max_time"] = float(max_time)
        L = int(input_ids.shape[-1])
        # Without FlashAttention, SDPA may fall back to a kernel that materialises
        # the full (heads x L x L) score matrix; processing the prompt in chunks
        # bounds that memory. With FlashAttention the plain path is used, and an
        # OOM there is retried once with chunking before giving up.
        chunked = L > self.prefill_chunk and (self.attn != "flash_attention_2" or self.force_chunked)
        use_pld = self.pld > 0 and not chunked   # assisted decoding with a pre-filled cache is unsafe
        if use_pld:
            kw["prompt_lookup_num_tokens"] = self.pld
        t0 = time.time()
        try:
            try:
                out = self._generate(input_ids, attn, kw, chunked)
            except Exception as e:  # noqa
                if "prompt_lookup_num_tokens" not in kw or self.is_oom(e):
                    raise
                # assisted generation unsupported in this setting: plain greedy decoding from now on
                self.log(f"[llm] prompt-lookup decoding failed ({type(e).__name__}: {str(e)[:200]}); disabled")
                self.pld = 0
                kw.pop("prompt_lookup_num_tokens", None)
                self.free()
                out = self._generate(input_ids, attn, kw, chunked)
        except Exception as e:  # noqa
            if chunked or L <= self.prefill_chunk or not self.is_oom(e):
                raise
            self.log(f"[llm] OOM in plain prefill of {L} tokens, switching to chunked prefill")
            self.free()
            self.force_chunked = True
            kw.pop("prompt_lookup_num_tokens", None)   # never combined with a pre-filled cache
            use_pld = False
            out = self._generate(input_ids, attn, kw, True)
        if use_pld:
            txt = self.tok.decode(out[0][input_ids.shape[-1]:], skip_special_tokens=True)
            if self.degenerate(txt):
                self.log("[llm] degenerate output with prompt-lookup decoding: disabled, regenerating")
                self.pld = 0
                kw.pop("prompt_lookup_num_tokens", None)
                del out
                out = self._generate(input_ids, attn, kw, chunked)
        dt = time.time() - t0
        new = out[0][input_ids.shape[-1]:]
        n_new = int(new.shape[-1])
        # why generation stopped: "eos" (model finished), "length" (token cap) or "time"
        try:
            last = int(new[-1]) if n_new else -1
            self.last_stop = ("eos" if (last in set(self.eos_ids or []) or last == self.tok.eos_token_id)
                              else "length" if n_new >= int(max_new_tokens) else "time")
        except Exception:
            self.last_stop = None
        if n_new >= 16 and dt > 0:
            # subtract an estimate of prefill time to track pure decode speed
            pre = input_ids.shape[-1] / self.prefill_tok_per_s
            rate = n_new / max(0.05, dt - pre)
            self.tok_per_s = 0.7 * self.tok_per_s + 0.3 * min(200.0, rate)
        text = self.tok.decode(new, skip_special_tokens=True)
        del out, input_ids, attn
        return text

    def _generate(self, input_ids, attn, kw, chunked):
        torch = self.torch
        with torch.inference_mode():
            if chunked:
                from transformers import DynamicCache

                try:
                    cache = DynamicCache(config=self.model.config)
                except TypeError:
                    cache = DynamicCache()
                L = int(input_ids.shape[-1])
                C = self.prefill_chunk
                for s in range(0, L - 1, C):
                    e = min(s + C, L - 1)
                    self.model(input_ids=input_ids[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
                kw = dict(kw, past_key_values=cache)
            return self.model.generate(input_ids=input_ids, attention_mask=attn, **kw)

    # ------------------------------------------------------------------
    def yes_probs(self, prompts, max_batch_tokens=12000, max_batch=16):
        """P(Yes) for each prompt (each prompt must end right where the model
        should answer Yes/No)."""
        torch = self.torch
        if not prompts:
            return []
        if not self.yes_ids or not self.no_ids:
            raise RuntimeError("no yes/no token ids")
        encs = [self.tok(p, add_special_tokens=False)["input_ids"] for p in prompts]
        order = sorted(range(len(encs)), key=lambda i: len(encs[i]))
        res = [0.5] * len(encs)
        pad = self.tok.pad_token_id
        i = 0
        t0 = time.time()
        ntok = 0
        while i < len(order):
            batch = [order[i]]
            L = len(encs[order[i]])
            j = i + 1
            while j < len(order) and len(batch) < max_batch:
                L2 = max(L, len(encs[order[j]]))
                if L2 * (len(batch) + 1) > max_batch_tokens:
                    break
                batch.append(order[j])
                L = L2
                j += 1
            ids = torch.full((len(batch), L), pad, dtype=torch.long)
            mask = torch.zeros((len(batch), L), dtype=torch.long)
            for r, k in enumerate(batch):
                e = encs[k]
                ids[r, L - len(e):] = torch.tensor(e, dtype=torch.long)
                mask[r, L - len(e):] = 1
            ntok += int(mask.sum())
            ids = ids.to(self.device)
            mask = mask.to(self.device)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False,
                                 logits_to_keep=1)
                logits = out.logits[:, -1, :].float()
                ly = torch.logsumexp(logits[:, self.yes_ids], dim=-1)
                ln = torch.logsumexp(logits[:, self.no_ids], dim=-1)
                p = torch.sigmoid(ly - ln).tolist()
            for r, k in enumerate(batch):
                res[k] = float(p[r])
            del out, logits, ids, mask, pos
            i = j
        dt = time.time() - t0
        if dt > 0 and ntok > 2000:
            self.prefill_tok_per_s = 0.7 * self.prefill_tok_per_s + 0.3 * (ntok / dt)
        return res

    def free(self):
        try:
            gc.collect()
            self.torch.cuda.empty_cache()
        except Exception:
            pass

    def is_oom(self, e):
        name = type(e).__name__
        return "OutOfMemory" in name or "out of memory" in str(e).lower()
