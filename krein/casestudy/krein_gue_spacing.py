#!/usr/bin/env python3
"""krein_gue_spacing.py -- spacing variance and lag-1 autocovariance of the empirical GUE control
worlds against the random-matrix reference values used in the BLS calibration (robustness note).

Worlds: the 32 GUE control worlds of the class tests (Dumitriu--Edelman beta = 2, M = 3000, seeds
3000+sd, sd = 0..31), unfolded with the analytic semicircle counting function ("semi", the primary
unfolding of the preregistered class test); 550 consecutive levels per world (N + 2K = 550), hence
549 unfolded spacings, exactly as in the empirical BLS calibration (549 spacings per window).
The construction is imported verbatim from w4prep_worlds.py / w4prep_bls.py; nothing is redefined.

Reference: C_rm(0) = Var(s) = Sigma^2(1) - 1/6 and C_rm(1) = (Sigma^2(2) - 2 Sigma^2(1) + 1/6)/2 from the
exact GUE number variance (BLS (2.6)/(2.7)), computed by w4prep_bls.C_rm_exact.
Usage: python3 krein_gue_spacing.py
"""
import json, numpy as np
from w4prep_worlds import gue_gext
from w4prep_lib import nbar_f
import w4prep_bls as bls

NSD = 32
var_s, cov1, var_s_map, cov1_map = [], [], [], []
for sd in range(NSD):
    gext, counts, _ = gue_gext(sd, "semi")
    s = np.diff(counts)                              # unfolded spacings (549)
    s_map = bls.unfolded_spacings(gext)              # via the gamma-space mapping and nbar (identical up to Newton tolerance)
    c = bls.autocov(s, 1); cm = bls.autocov(s_map, 1)
    var_s.append(c[0]); cov1.append(c[1]); var_s_map.append(cm[0]); cov1_map.append(cm[1])
var_s, cov1 = np.array(var_s), np.array(cov1)
ref0, ref1 = bls.C_rm_exact(0), bls.C_rm_exact(1)
print(f"GUE control worlds (32, semicircle unfolding, 549 spacings each):")
print(f"  Var(s): mean {var_s.mean():.4f}  std {var_s.std(ddof=1):.4f}  [min {var_s.min():.4f}, max {var_s.max():.4f}]   RMT reference {ref0:.4f}")
print(f"  C(1)  : mean {cov1.mean():.4f}  std {cov1.std(ddof=1):.4f}  [min {cov1.min():.4f}, max {cov1.max():.4f}]   RMT reference {ref1:.4f}")
print(f"  mapping check: max |Var(s) - Var(s)_map| = {np.abs(var_s - np.array(var_s_map)).max():.2e}, "
      f"max |C(1) - C(1)_map| = {np.abs(cov1 - np.array(cov1_map)).max():.2e}")
json.dump(dict(var_s=[float(v) for v in var_s], cov1=[float(v) for v in cov1],
               var_s_mean=float(var_s.mean()), var_s_std=float(var_s.std(ddof=1)),
               cov1_mean=float(cov1.mean()), cov1_std=float(cov1.std(ddof=1)),
               rmt_var_s=float(ref0), rmt_cov1=float(ref1), unfolding="semi", n_spacings=549),
          open("krein_gue_spacing.json", "w"), indent=1)
