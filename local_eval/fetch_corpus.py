#!/usr/bin/env python3
"""Download a local evaluation corpus (PDFs only) from a manifest of '<file name> <url>' lines.

    python fetch_corpus.py                                              # corpus_urls.txt -> corpus/
    python fetch_corpus.py --list corpus_rep_manifest.txt --out corpus_rep   # the 176-document corpus we used

The official evaluation corpus is not released; these manifests list the public documents we used instead.
Files that already exist are skipped, so the script can be re-run to resume.
"""
import argparse
import json
import os
import sys
import time

import requests

HERE = os.path.dirname(os.path.abspath(__file__))
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
      "Chrome/124.0 Safari/537.36")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=os.path.join(HERE, "corpus_urls.txt"))
    ap.add_argument("--out", default=os.path.join(HERE, "corpus"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    report = {}
    lines = [l.split() for l in open(args.list) if l.strip() and not l.startswith("#")]
    for name, url in lines:
        dst = os.path.join(args.out, name)
        if os.path.exists(dst) and os.path.getsize(dst) > 1000:
            report[name] = "cached"
            continue
        for _ in range(3):
            try:
                r = requests.get(url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"}, timeout=90,
                                 allow_redirects=True)
                if r.status_code == 200 and r.content[:5] == b"%PDF-":
                    with open(dst, "wb") as f:
                        f.write(r.content)
                    report[name] = f"ok {len(r.content) // 1024} KB"
                    break
                report[name] = f"not a PDF (HTTP {r.status_code}, {r.headers.get('content-type')})"
            except Exception as e:  # noqa
                report[name] = f"error {type(e).__name__}: {e}"
            time.sleep(3 if "arxiv" in url else 1)
        print(f"{name:34s} {report[name]}", flush=True)
        time.sleep(1.0 if "arxiv" in url else 0.2)   # arXiv asks for at most one request every few seconds
    rep = os.path.join(HERE, "logs", f"corpus_report_{os.path.basename(os.path.normpath(args.out))}.json")
    json.dump(report, open(rep, "w"), indent=1)
    n_ok = sum(1 for v in report.values() if v.startswith(("ok", "cached")))
    print(f"{n_ok}/{len(lines)} PDFs available in {args.out} (report: {rep})")
    sys.exit(0 if n_ok == len(lines) else 1)


if __name__ == "__main__":
    main()
