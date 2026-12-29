#!/usr/bin/env python3
# MTP head of Qwen3.8-Flash-Next for LLAMA_MTP: experts in Q4_K and Q5_1, output matrix only for the tokens that may be guessed
import argparse
import ctypes
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "gguf-py"))
import numpy as np
from gguf import GGMLQuantizationType as Q, GGUFReader, GGUFValueType as VT, GGUFWriter
from gguf.quants import dequantize

p = argparse.ArgumentParser()
p.add_argument("src", help="mtp-Qwen3.8-Flash-Next-Q8_0.gguf")
p.add_argument("dst")
p.add_argument("--first", type=int, default=56000, help="the first N tokens of the vocabulary can be guessed")
p.add_argument("--also", help="regular expression for other tokens, in the byte alphabet of the vocabulary; [ÐÑ]: Cyrillic")
p.add_argument("--special", type=int, default=248040, help="tokens from this one on can be guessed too")
p.add_argument("--lib", default=str(ROOT / "build/bin/libggml-base.so"))
p.add_argument("--threads", type=int, default=16)
a = p.parse_args()

L = ctypes.CDLL(a.lib)
L.ggml_quantize_chunk.restype = ctypes.c_size_t
L.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int64]*3 + [ctypes.c_void_p]
L.ggml_quantize_init.argtypes = [ctypes.c_int]
L.ggml_row_size.restype = ctypes.c_size_t
L.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]

r = GGUFReader(a.src)
w = GGUFWriter(a.dst, "qwen4exp")
tokens = []
for k, f in r.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture":
        continue
    v = f.contents()
    if k == "tokenizer.ggml.tokens":
        tokens = v
    if k == "qwen4exp.attention.compress_ratios":
        v[48] = 4  # the file has 0 for the MTP block
    if f.types[0] == VT.ARRAY:
        w.add_key_value(k, v, VT.ARRAY, f.types[-1])
    else:
        w.add_key_value(k, v, f.types[0])
also = re.compile(a.also) if a.also else None
ids = [i for i, t in enumerate(tokens) if i < a.first or i >= a.special or (also and also.search(t))]
ids = ids[:len(ids)//64*64]
w.add_key_value("qwen4exp.mtp.output_ids", ids, VT.ARRAY, VT.INT32)
print(len(ids), "of", len(tokens), "tokens can be guessed")


def quantize(t, q):
    ne = [int(x) for x in t.shape]
    L.ggml_quantize_init(int(q))
    out = np.empty((ne[2], ne[1], L.ggml_row_size(int(q), ne[0])), dtype=np.uint8)
    data = t.data.reshape(ne[2], ne[1], -1)

    def one(e):
        f = np.ascontiguousarray(dequantize(data[e], t.tensor_type), dtype=np.float32)
        L.ggml_quantize_chunk(int(q), f.ctypes.data, out[e].ctypes.data, 0, ne[1], ne[0], None)

    with ThreadPoolExecutor(a.threads) as pool:
        list(pool.map(one, range(ne[2])))
    return out


for t in r.tensors:
    n = t.name
    if re.search("ffn_(gate|up)_exps", n):
        w.add_tensor(n, quantize(t, Q.Q4_K), raw_dtype=Q.Q4_K)
    elif "ffn_down_exps" in n:
        w.add_tensor(n, quantize(t, Q.Q5_1), raw_dtype=Q.Q5_1)
    elif n == "output.weight":
        w.add_tensor(n, np.ascontiguousarray(t.data[np.array(ids)]), raw_dtype=t.tensor_type)
    elif "inject" in n:
        w.add_tensor(n, dequantize(t.data, t.tensor_type).astype(np.float32))
    elif t.tensor_type == Q.BF16:
        w.add_tensor(n, dequantize(t.data, t.tensor_type).astype(np.float16))
    else:
        w.add_tensor(n, t.data, raw_dtype=t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
