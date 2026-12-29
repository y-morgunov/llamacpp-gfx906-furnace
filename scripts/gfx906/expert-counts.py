#!/usr/bin/env python3
# expert-counts.py <imatrix.gguf> > counts.txt: how often each expert was used, a line per layer, for LLAMA_MOE_TIER_COUNTS
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf

if len(sys.argv) != 2:
    sys.exit("usage: expert-counts.py <imatrix.gguf>")
rows = {}
for t in gguf.GGUFReader(sys.argv[1]).tensors:
    m = re.fullmatch(r"blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\.counts", t.name)
    if m:
        rows.setdefault(int(m[1]), t.data.reshape(-1))
if not rows:
    sys.exit("no counts of experts in this file")
for il in sorted(rows):
    print(il, *(f"{x:.0f}" for x in rows[il]))
