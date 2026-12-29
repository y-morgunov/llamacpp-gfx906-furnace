#!/usr/bin/env python3
# gguf-drop-tensors.py <in.gguf> <out.gguf> <tensor>...: a copy without these tensors
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf

if len(sys.argv) < 4:
    sys.exit("usage: gguf-drop-tensors.py <in.gguf> <out.gguf> <tensor>...")
r = gguf.GGUFReader(sys.argv[1])
drop = set(sys.argv[3:])
missing = drop - {t.name for t in r.tensors}
if missing:
    sys.exit(f"no such tensors: {sorted(missing)}")
w = gguf.GGUFWriter(sys.argv[2], r.get_field("general.architecture").contents())
for f in r.fields.values():
    if f.name.startswith("GGUF.") or f.name == "general.architecture":
        continue
    t = f.types[0]
    w.add_key_value(f.name, f.contents(), t, f.types[-1] if t == gguf.GGUFValueType.ARRAY else None)
keep = [t for t in r.tensors if t.name not in drop]
for t in keep:
    w.add_tensor_info(t.name, t.data.shape, t.data.dtype, t.data.nbytes, t.tensor_type)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_ti_data_to_file()
for t in keep:
    w.write_tensor_data(t.data)
w.close()
print(len(r.tensors), "->", len(keep), "tensors")
