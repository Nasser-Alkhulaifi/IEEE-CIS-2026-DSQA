#!/usr/bin/env python3
"""Download the dense-retrieval model bundled with the submission and place its weights in solution/embed_model/.

The submission bundles Snowflake/snowflake-arctic-embed-m-v1.5 (109M parameters, Apache-2.0) because the
evaluation machine has no internet access. All small files of that folder (configs, tokenizer, query prefix)
are committed exactly as submitted; only model.safetensors (218 MB, above GitHub's file limit) is fetched here.
We produced it with sentence-transformers 6.0.1 / transformers 5.17.0 / torch 2.8.0:

    SentenceTransformer("Snowflake/snowflake-arctic-embed-m-v1.5").half().save(...)

This script repeats that step and checks the result against the SHA-256 of the submitted file. With other library
versions the file can differ at byte level (serialisation metadata) while holding the same fp16 weights.

usage: python scripts/fetch_embed_model.py [--revision <hf commit>] [--force]
"""
import argparse
import hashlib
import os
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEST = os.path.join(ROOT, "solution", "embed_model")
MODEL_ID = "Snowflake/snowflake-arctic-embed-m-v1.5"


def expected_sha():
    for line in open(os.path.join(ROOT, "solution", "CHECKSUMS.sha256")):
        digest, name = line.split()
        if name == "embed_model/model.safetensors":
            return digest
    sys.exit("CHECKSUMS.sha256 has no entry for the embedding model")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--revision", default=None, help="Hugging Face commit to download (default: main)")
    ap.add_argument("--force", action="store_true", help="replace an existing model.safetensors")
    args = ap.parse_args()
    target = os.path.join(DEST, "model.safetensors")
    want = expected_sha()
    if os.path.exists(target) and not args.force:
        got = sha256(target)
        print(f"{target} already present; sha256 {'matches the submission' if got == want else 'DIFFERS: ' + got}")
        return
    from sentence_transformers import SentenceTransformer

    with tempfile.TemporaryDirectory() as tmp:
        model = SentenceTransformer(MODEL_ID, device="cpu", revision=args.revision)
        model.half()
        model.save(tmp)
        shutil.copyfile(os.path.join(tmp, "model.safetensors"), target)
    got = sha256(target)
    if got == want:
        print(f"OK: {target} is byte-identical to the submitted file ({want[:16]}...)")
    else:
        print(f"WARNING: {target} differs at byte level from the submitted file\n  expected {want}\n  got      {got}\n"
              "  Pin the library versions in requirements.txt (sentence-transformers 6.0.1, transformers 5.17.0, "
              "torch 2.8.0) to reproduce the file exactly.")


if __name__ == "__main__":
    main()
