"""fp32 numerics sweep of ttnn unary ops on ttsim (Wormhole), against float64 golden references.

Usage: python sweep.py OUT.jsonl [op1 op2 ...]
Each output line: one op's verdict (flagged points, worst samples, contiguous bad ranges).
"""
import json, math, os, sys, time, traceback

import numpy as np
import torch
import ttnn

FP32_TINY = 1.1754944e-38
RTOL, ATOL = 0.02, 1e-5


def grid():
    v = [0.0, -0.0, 0.5, -0.5, 1e-45, -1e-45, 3.0e38, -3.0e38]
    for s in (1.0, -1.0):
        v += list(s * np.logspace(-38, 38, 3000))
    v += list(np.linspace(-20, 20, 8001))
    v += list(np.linspace(-100, 100, 2001))
    for k in range(-20, 21):
        for d in (1e-6, 1e-4, 1e-2, 0.25):
            v += [k - d, k + d]
    x = np.array(v, dtype=np.float32)
    x = x[np.isfinite(x)]
    x = np.unique(x)
    sp = np.array([np.inf, -np.inf, np.nan, 3.4028235e38, -3.4028235e38, 1.4e-45, -1.4e-45], np.float32)
    x = np.concatenate([x, sp])
    pad = (-len(x)) % 1024
    return np.concatenate([x, np.full(pad, 1.0, np.float32)]), len(x)


def run_device(op, x, dev):
    t = ttnn.from_torch(torch.from_numpy(x.reshape(-1, 32)), dtype=ttnn.float32,
                        layout=ttnn.TILE_LAYOUT, device=dev)
    out = op(t)
    if isinstance(out, (list, tuple)):
        out = out[0]
    return ttnn.to_torch(out).reshape(-1).to(torch.float64).numpy()


def run_golden(op, x):
    g = ttnn.get_golden_function(op)
    xt = torch.from_numpy(x.astype(np.float64))
    try:
        r = g(xt)
    except TypeError:
        r = g(xt, device=None)
    if isinstance(r, (list, tuple)):
        r = r[0]
    return r.reshape(-1).to(torch.float64).numpy()


def ranges(xs):
    xs = np.sort(xs)
    out, lo, prev = [], xs[0], xs[0]
    for v in xs[1:]:
        if v > prev * (1.5 if prev > 0 else 0.5) + 0.5:  # gap
            out.append([float(lo), float(prev)])
            lo = v
        prev = v
    out.append([float(lo), float(prev)])
    return out[:12]


def judge(x, y, ref, n):
    x, y, ref = x[:n].astype(np.float64), y[:n], ref[:n]
    ok_ref = np.isfinite(ref) & ((np.abs(ref) >= FP32_TINY) | (ref == 0)) & (np.abs(ref) < 3.4e38)
    nonfinite = ok_ref & ~np.isfinite(y)
    err = np.abs(y - ref)
    gross = ok_ref & np.isfinite(y) & (err > ATOL + RTOL * np.abs(ref))
    bad = nonfinite | gross
    rel = np.where(ok_ref & np.isfinite(y), err / np.maximum(np.abs(ref), FP32_TINY), np.inf)
    idx = np.where(bad)[0]
    worst = idx[np.argsort(-np.where(np.isfinite(rel[idx]), rel[idx], 1e300))][:8] if len(idx) else []
    inf_mis = np.isinf(ref) & ~(y == ref)
    nan_exp = np.isnan(ref) & ~np.isnan(y)
    spec = np.where(inf_mis | nan_exp)[0][:10]
    return {
        "n_inf_mismatch": int(inf_mis.sum()), "n_nan_expected": int(nan_exp.sum()),
        "special": [{"x": float(x[i]), "y": float(y[i]), "ref": float(ref[i])} for i in spec],
        "n": int(n), "n_ref_ok": int(ok_ref.sum()), "n_bad": int(bad.sum()),
        "n_nonfinite": int(nonfinite.sum()), "n_gross": int(gross.sum()),
        "max_rel_ok": float(np.nanmax(np.where(ok_ref & ~bad, rel, 0))) if ok_ref.any() else None,
        "worst": [{"x": float(x[i]), "y": float(y[i]), "ref": float(ref[i])} for i in worst],
        "bad_pos_ranges": ranges(x[idx][x[idx] > 0]) if (x[idx] > 0).any() else [],
        "bad_neg_ranges": ranges(-x[idx][x[idx] < 0]) if (x[idx] < 0).any() else [],
    }


def main():
    out_path = sys.argv[1]
    ops = sys.argv[2:]
    x, n = grid()
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["op"] for l in open(out_path) if l.strip()}
    dev = ttnn.open_device(device_id=0)
    try:
        for name in ops:
            if name in done:
                continue
            rec = {"op": name}
            t0 = time.time()
            try:
                op = getattr(ttnn, name)
                ref = run_golden(op, x)
                y = run_device(op, x, dev)
                rec.update(judge(x, y, ref, n))
            except Exception as e:  # noqa: BLE001
                rec["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            rec["secs"] = round(time.time() - t0, 1)
            with open(out_path, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(name, "error" if "error" in rec else "done", rec["secs"], flush=True)  # counts stay in the encrypted artifact
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
