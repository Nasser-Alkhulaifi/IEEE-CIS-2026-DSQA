"""Dense passage retrieval with a small bundled sentence-embedding model.

The model directory (``embed_model/`` next to main.py) is a sentence-transformers
export; ``dsqa_prefix.json`` in it may define the query / passage prefixes.
Everything is optional: any failure leaves the pipeline on lexical retrieval.
"""

import json
import os
import time

import numpy as np

DEFAULT_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class DenseIndex:
    def __init__(self, model_dir, corpus, log=print, batch_size=128, max_len=512, device=None):
        import torch
        from sentence_transformers import SentenceTransformer

        t0 = time.time()
        self.log = log
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = SentenceTransformer(model_dir, device=dev)
        if dev.startswith("cuda"):
            self.model.half()
        self.model.max_seq_length = max_len
        self.qprefix, self.dprefix = DEFAULT_QUERY_PREFIX, ""
        pf = os.path.join(model_dir, "dsqa_prefix.json")
        if os.path.exists(pf):
            try:
                cfg = json.load(open(pf))
                self.qprefix = cfg.get("query", self.qprefix)
                self.dprefix = cfg.get("passage", self.dprefix)
            except Exception:
                pass
        n = len(corpus.chunks)
        self.valid = ~corpus.is_ref
        idx = [i for i in range(n) if self.valid[i]]
        texts = []
        for i in idx:
            c = corpus.chunks[i]
            title = corpus.docs[c["doc"]]["title"].split(" | ")[0][:160]
            texts.append(f"{self.dprefix}{title}\n{c['text']}")
        dim_fn = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        emb = np.zeros((n, int(dim_fn())), dtype=np.float32)
        if texts:
            e = self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True, convert_to_numpy=True,
                                  show_progress_bar=False)
            emb[idx] = e.astype(np.float32)
        self.emb = emb
        self.build_time = time.time() - t0
        log(f"[dense] encoded {len(texts)} passages in {self.build_time:.1f}s on {dev}")

    def score(self, query):
        q = self.model.encode([self.qprefix + query], normalize_embeddings=True, convert_to_numpy=True)[0]
        s = self.emb @ q.astype(np.float32)
        s[~self.valid] = 0.0
        return s

    @staticmethod
    def normalize(s):
        """Map cosine scores to [0, 1] relative to the corpus distribution
        (median -> 0, max -> 1), so they can be mixed with normalised BM25."""
        if s.size == 0:
            return s
        v = s[s != 0]
        if v.size == 0:
            return np.zeros_like(s)
        med = float(np.median(v))
        mx = float(v.max())
        if mx <= med:
            return np.zeros_like(s)
        return np.clip((s - med) / (mx - med), 0.0, 1.0).astype(np.float32)
