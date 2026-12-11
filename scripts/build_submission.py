#!/usr/bin/env python3
"""Rebuild the CodaBench submission zip from solution/ and verify it file by file against the submitted one.

The submitted archive (dsqa_submission_v10_final.zip, SHA-256 e068214f...6708) contained the ten Python modules and
METHODS.md at the zip root plus the embed_model/ folder. solution/CHECKSUMS.sha256 lists the SHA-256 of every file
in it. A rebuilt zip cannot have the same archive hash (zip headers store timestamps), so the check is per file.

usage: python scripts/build_submission.py [--out dsqa_submission.zip]
       (run scripts/fetch_embed_model.py first)
"""
import argparse
import hashlib
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOL = os.path.join(ROOT, "solution")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "dsqa_submission.zip"))
    args = ap.parse_args()
    expected = {}
    for line in open(os.path.join(SOL, "CHECKSUMS.sha256")):
        digest, name = line.split()
        expected[name] = digest
    missing = [n for n in expected if not os.path.exists(os.path.join(SOL, n))]
    if missing:
        sys.exit(f"missing files: {missing}\n(model.safetensors: run scripts/fetch_embed_model.py)")
    mismatched = [n for n in expected if sha256(os.path.join(SOL, n)) != expected[n]]
    if os.path.exists(args.out):
        sys.exit(f"refusing to overwrite {args.out}")
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for name in sorted(expected):
            stored = zipfile.ZIP_STORED if name.endswith(".safetensors") else zipfile.ZIP_DEFLATED
            z.write(os.path.join(SOL, name), name, compress_type=stored)
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB, {len(expected)} files)")
    if mismatched:
        print("WARNING: these files differ from the submitted ones:", ", ".join(mismatched))
        sys.exit(1)
    print("every file is byte-identical to the submitted archive")


if __name__ == "__main__":
    main()
