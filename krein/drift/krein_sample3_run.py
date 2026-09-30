#!/usr/bin/env python3
"""krein_sample3_run.py -- chunked, resumable execution of drift_satz1_apply.py --sample3 (Main, R107).

Why: the corrected script evaluates the cubic SAMPLE mean over the 32 permutations (Corollary 3.3 in full)
and runs ~15 min per world in one go, saving only at the end; the sprint container allows 300 s per call
and no process survives a call boundary. This runner changes NO arithmetic:
  * it executes the UNMODIFIED preamble of drift_satz1_apply.py (all lines before the main loop: data,
    orthonormal polynomials at dps 120, leverages, permutations, forms/cubic_form with SAMPLE3 = True);
  * Main's loop calls forms(K_{e-1}), forms(K_e) and forms(K1_{e-1}) at every e, i.e. every Gram-family
    form twice; here forms(K_n, wbar) (n = 0..CUT-1) and forms(K1_n, wl) (n = 0..CUT-2) are computed ONCE
    and stored (memoization). K_n and K1_n are built by the same rank-one updates in the same order as
    Main's loop, hence bitwise identical matrices;
  * 'assemble' fills D1, E1, D2, D2s, D3, D3s with Main's loop-body expressions and then executes the
    UNMODIFIED tail of drift_satz1_apply.py (the three print lines and np.savez -> <world>_satz1.npz).
Usage:  python3 krein_sample3_run.py <world.npz> chunk      (repeat until 'complete'; time budget per call)
        python3 krein_sample3_run.py <world.npz> assemble
        python3 krein_sample3_run.py <world.npz> spot <e>   (recomputes Main's loop body at e directly: check)
"""
import sys, os, time
import numpy as np

T_START = time.time(); BUDGET = float(os.environ.get("S3_BUDGET", "255"))
world, mode = sys.argv[1], sys.argv[2]
extra = sys.argv[3:]
SRC = open("drift_satz1_apply.py").read()
LOOP_HEAD = "K0=np.outer(P[0],P[0]); f0=forms(K0,wbar)"
TAIL_HEAD = "m=Dmeas[1:]; c=lambda D:"
pre = SRC[:SRC.index(LOOP_HEAD)]
loop_first_line = SRC[SRC.index(LOOP_HEAD):].split("\n", 1)[0]
tail = SRC[SRC.index(TAIL_HEAD):]
sys.argv = ["drift_satz1_apply.py", world, "--sample3"]
ns = {"__name__": "drift_satz1_apply_preamble"}
exec(compile(pre, "drift_satz1_apply.py[preamble]", "exec"), ns)
assert ns["SAMPLE3"] is True
P, Q, wbar, wl, forms, CUT = ns["P"], ns["Q"], ns["wbar"], ns["wl"], ns["forms"], ns["CUT"]
STATE = world.replace(".npz", "_s3state.npz")

def kernels_upto(n):
    """K_n and K1_n by Main's rank-one updates (same order, same float operations)."""
    K = np.outer(P[0], P[0]); K1 = np.outer(Q[0], Q[0])
    for i in range(1, n + 1):
        K = K + np.outer(P[i], P[i]); K1 = K1 + np.outer(Q[i], Q[i])
    return K, K1

if mode == "chunk":
    if os.path.exists(STATE):
        S = np.load(STATE); F0, F1, d0, d1 = S["F0"], S["F1"], S["d0"], S["d1"]
    else:
        F0 = np.full((CUT, 6), np.nan); F1 = np.full((CUT - 1, 6), np.nan)
        d0 = np.zeros(CUT, bool); d1 = np.zeros(CUT - 1, bool)
    n0 = int(np.argmin(d0)) if not d0.all() else CUT
    if n0 < CUT:
        K, K1 = kernels_upto(n0)
        n = n0
        while n < CUT:
            if not d0[n]:
                F0[n] = forms(K, wbar); d0[n] = True
            if n < CUT - 1 and not d1[n]:
                F1[n] = forms(K1, wl); d1[n] = True
            n += 1
            if time.time() - T_START > BUDGET:
                break
            if n < CUT:
                K = K + np.outer(P[n], P[n]); K1 = K1 + np.outer(Q[n], Q[n])
        np.savez(STATE, F0=F0, F1=F1, d0=d0, d1=d1)
    print(f"{world}: done {int(d0.sum())}/{CUT} Gram, {int(d1.sum())}/{CUT-1} shifted "
          f"-> {'complete' if d0.all() and d1.all() else 'continue'}   [{time.time()-T_START:.0f}s]", flush=True)

elif mode == "assemble":
    S = np.load(STATE); F0, F1, d0, d1 = S["F0"], S["F1"], S["d0"], S["d1"]
    assert d0.all() and d1.all(), "state incomplete"
    exec(compile(loop_first_line, "drift_satz1_apply.py[loop-init]", "exec"), ns)   # K0, f0 = forms(K0,wbar), zero arrays
    assert np.array_equal(ns["f0"], F0[0]) or np.allclose(ns["f0"], F0[0], rtol=0, atol=0), "f0 mismatch"
    L0, L1, dl, Ds = ns["L0"], ns["L1"], ns["dl"], ns["Ds"]
    for e in range(1, CUT):
        F = ns["f0"] - F0[e - 1] - F0[e] + 2 * F1[e - 1]
        ge = L0[0] - L0[e - 1] - L0[e] + 2 * L1[e - 1]
        ns["D1"][e] = ge @ dl; ns["E1"][e] = ge @ Ds.mean(0)
        ns["D2"][e] = 0.5 * (F[0] - F[1]); ns["D2s"][e] = 0.5 * (F[0] - F[2])
        ns["D3"][e] = (F[3] - F[4]) / 6; ns["D3s"][e] = (F[3] - F[5]) / 6
    exec(compile(tail, "drift_satz1_apply.py[tail]", "exec"), ns)            # Main's prints + np.savez
    print(f"  [assembled from {STATE}; {time.time()-T_START:.0f}s]")

elif mode == "spot":
    # Main's loop body evaluated directly at one e (kernels by Main's updates), compared with the state
    e = int(extra[0]); S = np.load(STATE); F0, F1 = S["F0"], S["F1"]
    Kem1, K1 = kernels_upto(e - 1); Ke = Kem1 + np.outer(P[e], P[e])
    direct = [forms(Kem1, wbar), forms(Ke, wbar), forms(K1, wl)]
    stored = [F0[e - 1], F0[e], F1[e - 1]]
    dev = max(float(np.max(np.abs(a - b))) for a, b in zip(direct, stored))
    print(f"spot e={e}: max |direct - stored| over the three forms (6 entries each) = {dev:.3e}")
