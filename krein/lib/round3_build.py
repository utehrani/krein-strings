#!/usr/bin/env python3
"""Runde 3 build: Ketten mit de-Branges-Gewichten w_i ~ 1/|zeta'(rho_i)|^2.
Ensembles je N:
  zw          : echte Knoten-Gewicht-Paarung (Arithmetik intakt)
  permG_s{k}  : globale Gewichts-Permutation (zerstoert Trend + Arithmetik)
  permB_s{k}  : Block-Permutation, Blockgroesse 25 (erhaelt glatten Trend,
                zerstoert nur lokale Knoten<->Gewicht-Kopplung)
  gueW_s{k}   : GUE-Knoten (gleiche glatte Dichte) + permutierte Gewichte
"""
import json, sys, time
import numpy as np
from mpmath import mp, mpf
from chain_lab import rkpw, make_ensemble, counts_to_nodes, get_zeros

def block_permute(rng, n, bs=25):
    idx = np.arange(n)
    for s in range(0, n, bs):
        seg = idx[s : s + bs].copy()
        rng.shuffle(seg)
        idx[s : s + bs] = seg
    return idx

def build(N, dps=60, nperm=8, ngue=4):
    mp.dps = dps
    zp = [mpf(v) for v in json.load(open("zprime_cache.json"))[:N]]
    wraw = [1 / (v * v) for v in zp]
    tot = mp.fsum(wraw)
    w = [v / tot for v in wraw]

    gam = get_zeros(N)
    lo, hi = gam[0], gam[-1]
    ctr, half = (hi + lo) / 2, (hi - lo) / 2
    x = [(g - ctr) / half for g in gam]

    out = {"_meta": {"N": N, "dps": dps, "weights": "1/|zeta'|^2", "block": 25}}
    t0 = time.time()

    def add(key, nodes, weights):
        al, be = rkpw(nodes, weights)
        out[key] = {"alpha": [mp.nstr(v, 30) for v in al],
                    "b": [mp.nstr(mp.sqrt(v), 30) for v in be[1:]]}
        print(f"  {key} [{time.time()-t0:.0f}s]", flush=True)

    add("zw", x, w)
    for s in range(nperm):
        rng = np.random.default_rng(500 + s)
        p = rng.permutation(N)
        add(f"permG_s{s}", x, [w[i] for i in p])
    for s in range(nperm):
        rng = np.random.default_rng(700 + s)
        p = block_permute(rng, N, 25)
        add(f"permB_s{s}", x, [w[i] for i in p])
    for s in range(ngue):
        counts = make_ensemble("gue", N, seed=50 + s)
        _, xg = counts_to_nodes(counts)
        rng = np.random.default_rng(900 + s)
        p = rng.permutation(N)
        add(f"gueW_s{s}", xg, [w[i] for i in p])

    json.dump(out, open(f"chains_zw_N{N}.json", "w"))
    print(f"chains_zw_N{N}.json written")

if __name__ == "__main__":
    for N in [int(a) for a in sys.argv[1:]]:
        build(N)
