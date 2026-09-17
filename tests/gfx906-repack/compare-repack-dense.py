import struct, sys
import numpy as np

NAMES = {8: 'Q8_0', 11: 'Q3_K', 12: 'Q4_K', 13: 'Q5_K', 14: 'Q6_K'}

def read(path):
    cases = []
    with open(path, 'rb') as f:
        while head := f.read(20):
            t, k, m, n, cnt = struct.unpack('5i', head)
            v = np.frombuffer(f.read(cnt*4), dtype=np.float32)
            assert len(v) == cnt, path
            cases.append(((t, k, m, n), v))
    return cases

def compare(ref_path, got_path, tol):
    ref, got = read(ref_path), read(got_path)
    assert len(ref) == len(got), (ref_path, got_path, len(ref), len(got))
    worst_nmse, worst_cfg, worst_abs, exact, failed = 0.0, None, 0.0, 0, []
    for (hr, a), (hg, b) in zip(ref, got):
        assert hr == hg, (hr, hg)
        assert np.isfinite(b).all(), (got_path, hr, 'non-finite')
        d = a.astype(np.float64) - b.astype(np.float64)
        nmse = float(d.dot(d) / max(float(a.astype(np.float64).dot(a.astype(np.float64))), 1e-30))
        worst_abs = max(worst_abs, float(np.abs(d).max()))
        if nmse > worst_nmse:
            worst_nmse, worst_cfg = nmse, hr
        if nmse > tol:
            failed.append((hr, nmse))
        exact += int(np.array_equal(a, b))
    label = f'{ref_path} vs {got_path}'
    cfg = worst_cfg and f'{NAMES.get(worst_cfg[0], worst_cfg[0])} k={worst_cfg[1]} m={worst_cfg[2]} n={worst_cfg[3]}'
    print(f'{label}: {len(ref)-len(failed)}/{len(ref)} passed (tol NMSE<={tol:g}), '
          f'worst NMSE={worst_nmse:.6g} at [{cfg}], max |diff|={worst_abs:.6g}, bit-identical={exact}')
    for h, e in failed[:20]:
        print(f'  FAIL {NAMES.get(h[0], h[0])} k={h[1]} m={h[2]} n={h[3]}: NMSE={e:.6g}')
    return len(failed)

if __name__ == '__main__':
    tol = float(sys.argv[1])
    bad = 0
    for i in range(2, len(sys.argv), 2):
        bad += compare(sys.argv[i], sys.argv[i+1], tol)
    sys.exit(1 if bad else 0)
