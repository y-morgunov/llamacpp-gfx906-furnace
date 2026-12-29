#!/usr/bin/env python3
# DFlash2 drafter of Qwen4-35B-A3B from safetensors to GGUF. Metadata and tensor types come from another DFlash2 GGUF for the same model
import json
import mmap
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import numpy as np
import gguf

if len(sys.argv) != 4:
    sys.exit("usage: dflash2-from-safetensors.py <template.gguf> <model.safetensors> <out.gguf>")
template, src, dst = sys.argv[1:]

TOP = {
    "selector_hidden.weight": "candidate_selector.hidden_projection.weight",
    "selector_predecessor.weight": "candidate_selector.predecessor_codebook",
    "selector_successor.weight": "candidate_selector.successor_codebook",
    "fc.weight": "fc.weight",
    "enc.output_norm.weight": "hidden_norm.weight",
    "output_norm.weight": "norm.weight",
}
LAYER = {
    "attn_conv_base": "attention_conv.base_kernel",
    "attn_conv_proj.weight": "attention_conv.kernel_projection.weight",
    "ffn_conv_base": "mlp_conv.base_kernel",
    "ffn_conv_proj.weight": "mlp_conv.kernel_projection.weight",
    "attn_norm.weight": "input_layernorm.weight",
    "ffn_norm.weight": "post_attention_layernorm.weight",
    "ffn_down.weight": "mlp.down_proj.weight",
    "ffn_gate.weight": "mlp.gate_proj.weight",
    "ffn_up.weight": "mlp.up_proj.weight",
    "attn_k.weight": "self_attn.k_proj.weight",
    "attn_q.weight": "self_attn.q_proj.weight",
    "attn_v.weight": "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_k_norm.weight": "self_attn.k_norm.weight",
    "attn_q_norm.weight": "self_attn.q_norm.weight",
}

f = open(src, "rb")
n_head = struct.unpack("<Q", f.read(8))[0]
head = json.loads(f.read(n_head))
data = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
names = [k for k in head if k != "__metadata__"]


def find(g):
    if g.startswith("blk."):
        _, il, rest = g.split(".", 2)
        name = f"layers.{il}.{LAYER[rest]}"
    else:
        name = TOP[g]
    c = [k for k in names if k == name or k.endswith("." + name)]
    if len(c) != 1:
        sys.exit(f"{g}: {len(c)} tensors match {name}")
    return c[0]


def load(name):
    h = head[name]
    if h["dtype"] != "BF16":
        sys.exit(f"{name}: BF16 expected, not {h['dtype']}")
    a, b = h["data_offsets"]
    return (np.frombuffer(data, np.uint16, (b - a)//2, 8 + n_head + a).astype(np.uint32) << 16).view(np.float32).reshape(h["shape"])


r = gguf.GGUFReader(template)
w = gguf.GGUFWriter(dst, r.get_field("general.architecture").contents())
for x in r.fields.values():
    if x.name in ("general.architecture", "general.alignment") or x.name.startswith("GGUF."):
        continue
    t = x.types[0]
    w.add_key_value(x.name, x.contents(), t, sub_type=x.types[-1] if t == gguf.GGUFValueType.ARRAY else None)
used = set()
for t in r.tensors:
    name = find(t.name)
    used.add(name)
    x = load(name).reshape(gguf.quants.dequantize(t.data, t.tensor_type).shape)
    f32 = t.tensor_type == gguf.GGMLQuantizationType.F32
    w.add_tensor(t.name, x.astype(np.float32) if f32 else gguf.quants.quantize(x, t.tensor_type), raw_dtype=t.tensor_type)
if set(names) != used:
    print("not used:", sorted(set(names) - used))
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
