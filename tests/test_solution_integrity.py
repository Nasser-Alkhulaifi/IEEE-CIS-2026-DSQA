"""The committed solution/ is byte-identical to the submitted archive (model weights checked only if present)."""
import hashlib
import os

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOL = os.path.join(ROOT, "solution")
ENTRIES = [line.split() for line in open(os.path.join(SOL, "CHECKSUMS.sha256"))]


@pytest.mark.parametrize("digest,name", ENTRIES, ids=[n for _, n in ENTRIES])
def test_file_matches_submission(digest, name):
    path = os.path.join(SOL, name)
    if name.endswith("model.safetensors") and not os.path.exists(path):
        pytest.skip("weights not downloaded (scripts/fetch_embed_model.py)")
    with open(path, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == digest
