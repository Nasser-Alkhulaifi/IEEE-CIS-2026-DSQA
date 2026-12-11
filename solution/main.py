"""
IEEE-CIS Technical Challenge on Domain-Specific Question Answering with LLMs.

answer(question, corpus_dir, model_id) -> str

Pipeline (details in METHODS.md):
  1. Parse every PDF in corpus_dir with PyMuPDF in parallel worker processes
     while the 32B model loads on the GPU; clean running headers/footers and
     reference lists; chunk into ~190-word passages.
  2. Lexical indices (BM25 over passages, title/abstract and whole documents)
     + paper-name / fuzzy-title matching -> document prior.
  3. Per question: LLM query expansion, LLM pointwise relevance judgements,
     Choquet-integral fusion of the evidence, document locking, evidence
     assembly with neighbour expansion, analysis-then-answer generation.
Everything is wrapped in fallbacks so that a string is always returned.
"""

import glob
import os
import sys
import time

_T0 = time.time()
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_STATE = {}


def _log(msg):
    try:
        print(f"[{time.time() - _T0:7.1f}s] {msg}", flush=True)
    except Exception:
        pass


def _n_workers():
    try:
        n = len(os.sched_getaffinity(0))
    except Exception:
        n = os.cpu_count() or 4
    return max(1, min(30, n - 2))


def _list_pdfs(corpus_dir):
    paths = []
    for pat in ("*.pdf", "*.PDF", "**/*.pdf", "**/*.PDF"):
        paths.extend(glob.glob(os.path.join(corpus_dir, pat), recursive=True))
    seen, out = set(), []
    for p in sorted(paths):
        rp = os.path.realpath(p)
        if rp not in seen and os.path.isfile(rp):
            seen.add(rp)
            out.append(p)
    return out


def _start_parsing(paths):
    """Fork worker processes and submit all PDFs. Returns (executor, futures)."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    import dsqa_pdf  # noqa: F401  (import before forking)
    try:
        import pymupdf  # noqa: F401
    except Exception:
        try:
            import fitz  # noqa: F401
        except Exception:
            pass
    ctx = mp.get_context("fork")
    ex = ProcessPoolExecutor(max_workers=_n_workers(), mp_context=ctx)
    # big files first so that the tail of the schedule is short
    order = sorted(paths, key=lambda p: -os.path.getsize(p) if os.path.exists(p) else 0)
    futs = {ex.submit(dsqa_pdf.process_pdf, p): p for p in order}
    return ex, futs


def _collect(ex, futs, deadline):
    from concurrent.futures import wait

    import dsqa_pdf

    done, not_done = wait(list(futs), timeout=max(1.0, deadline - time.time()))
    results = []
    for f in done:
        try:
            results.append(f.result())
        except Exception as e:  # noqa
            _log(f"[parse] worker error on {futs[f]}: {e}")
    if not_done:
        _log(f"[parse] {len(not_done)} PDFs not parsed before the deadline")
    try:
        procs = list((getattr(ex, "_processes", None) or {}).values())
    except Exception:
        procs = []
    try:
        ex.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    if not_done:  # kill stragglers so that they cannot block interpreter exit
        for p in procs:
            try:
                if p.is_alive():
                    p.terminate()
            except Exception:
                pass
    # files whose worker crashed: retry in-process (cheap fallback)
    got = {r.get("path") for r in results}
    for f, p in futs.items():
        if f in done and p not in got and time.time() < deadline:
            try:
                results.append(dsqa_pdf.process_pdf(p))
            except Exception:
                pass
    results.sort(key=lambda r: r.get("path", ""))
    return results


def _parse_serial(paths, deadline):
    import dsqa_pdf

    out = []
    for p in paths:
        if time.time() > deadline:
            break
        out.append(dsqa_pdf.process_pdf(p))
    return out


def _init(corpus_dir, model_id):
    from dsqa_index import Corpus
    from dsqa_pipeline import Pipeline

    t0 = time.time()
    try:
        paths = _list_pdfs(corpus_dir) if corpus_dir and os.path.isdir(corpus_dir) else []
    except Exception as e:  # noqa
        _log(f"[init] cannot list corpus: {e}")
        paths = []
    _log(f"[init] {len(paths)} PDFs in corpus, {_n_workers()} parser workers")
    ex = futs = None
    if paths:
        try:
            ex, futs = _start_parsing(paths)
        except Exception as e:  # noqa
            _log(f"[init] parallel parsing unavailable: {e}")
    from dsqa_llm import OlmoLLM

    try:
        llm = OlmoLLM(model_id, log=_log)  # a failure here is handled by the caller
    except Exception:
        if ex is not None:
            try:
                procs = list((getattr(ex, "_processes", None) or {}).values())
                ex.shutdown(wait=False, cancel_futures=True)
                for p in procs:
                    if p.is_alive():
                        p.terminate()
            except Exception:
                pass
        raise
    _STATE["_llm"] = llm
    corpus = None
    try:
        parse_deadline = t0 + 1200  # never spend more than 20 min on parsing
        if futs is not None:
            parsed = _collect(ex, futs, parse_deadline)
        else:
            parsed = _parse_serial(paths, parse_deadline)
        n_err = sum(1 for r in parsed if r.get("error"))
        _log(f"[init] parsed {len(parsed)} docs ({n_err} errors) in {time.time() - t0:.1f}s")
        corpus = Corpus(parsed)
        del parsed
        _log(f"[init] corpus: {corpus.n_docs} docs, {len(corpus.chunks)} chunks, built in {corpus.build_time:.1f}s")
    except Exception as e:  # noqa
        _log(f"[init] corpus construction failed, answering without retrieval: {type(e).__name__}: {e}")
        corpus = Corpus([])
    from dsqa_pipeline import load_cfg

    cfg = load_cfg()
    dense = None
    model_dir = os.environ.get("DSQA_EMBED_DIR") or os.path.join(_HERE, "embed_model")
    if cfg.get("dense") and corpus.n_docs and os.path.isdir(model_dir):
        try:
            from dsqa_dense import DenseIndex

            dense = DenseIndex(model_dir, corpus, log=_log)
        except Exception as e:  # noqa
            _log(f"[init] dense index unavailable, lexical retrieval only: {type(e).__name__}: {e}")
            dense = None
    _log(f"[init] config: {cfg} dense={'yes' if dense is not None else 'no'}")
    return {"llm": llm, "corpus": corpus,
            "pipe": Pipeline(corpus, llm, log=_log, t_start=_T0, dense=dense, cfg=cfg)}


def _get_state(corpus_dir, model_id):
    key = (corpus_dir, model_id)
    st = _STATE.get(key)
    if st is None:
        if _STATE.get("_init_failed"):
            raise RuntimeError("initialisation previously failed")
        try:
            st = _init(corpus_dir, model_id)
        except Exception:
            _STATE["_init_failed"] = True
            raise
        _STATE[key] = st
    return st


def answer(question: str, corpus_dir: str, model_id: str) -> str:
    question = question if isinstance(question, str) else str(question)
    try:
        st = _get_state(corpus_dir, model_id)
    except Exception as e:  # noqa
        _log(f"[answer] init failed: {type(e).__name__}: {e}")
        return _emergency_answer(question, model_id)
    try:
        ans = st["pipe"].answer(question)
        if isinstance(ans, str) and ans.strip():
            return ans.strip()
    except Exception as e:  # noqa
        _log(f"[answer] pipeline error: {type(e).__name__}: {e}")
        try:
            st["llm"].free()
        except Exception:
            pass
    try:
        ans = st["pipe"].zero_shot(question)
        if isinstance(ans, str) and ans.strip():
            return ans.strip()
    except Exception as e:  # noqa
        _log(f"[answer] zero-shot fallback error: {type(e).__name__}: {e}")
    return "Unable to determine the answer with certainty."


def _emergency_answer(question, model_id):
    """Initialisation failed: answer with the model alone if it is loaded (or
    can be loaded once)."""
    try:
        llm = _STATE.get("_llm")
        if llm is None and not _STATE.get("_emergency_failed"):
            try:
                from dsqa_llm import OlmoLLM

                llm = OlmoLLM(model_id, log=_log)
                _STATE["_llm"] = llm
            except Exception:
                _STATE["_emergency_failed"] = True
                raise
        if llm is None:
            return "Unable to determine the answer with certainty."
        from dsqa_prompts import ANSWER_SYSTEM, FALLBACK_USER

        prompt = llm.build_prompt(ANSWER_SYSTEM, FALLBACK_USER.format(question=question))
        out = llm.generate(prompt, max_new_tokens=500, max_time=40).strip()
        if out:
            return out
    except Exception as e:  # noqa
        _log(f"[answer] emergency path failed: {type(e).__name__}: {e}")
    return "Unable to determine the answer with certainty."
