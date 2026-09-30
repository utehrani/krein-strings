#!/usr/bin/env python3
"""krein_refs.py -- reference values of the case study on the two windows, from the sealed caches.

Windows (paper naming): I = zeros #26-#525, II = #501-#1000, III = #1001-#1500, IV = #1531-#2030
(N = 500, K = BS = 25, cut = 425). The full reference set (A1, A2, A4, P6) is computed on III and IV;
the direct-channel test (C11) on all four windows.
Inputs: zeros_cache_2055.json (sha256 511a7c14...), zprime_cache_2030.json (sha256 75d957e8...),
        w4_prediction_curves.json (sha256 37ea571f...; READ, never regenerated).
Definitions are taken verbatim from w4prep_lib.py (eta_hat_from, eta_from_zprime, eta_prim_from,
within_block_autocorr) and theta_ref_R17.py (theta statistic); nothing is redefined here.

Outputs (console + krein_refs.json):
  A1 corr(eta, eta_hat)          eta = bc(log w), w = 1/|zeta'|^2 ; eta_hat = -2 bc(sum_{0<|d|<=K} log|g_j - g_{j+d}|)
  A2 corr(eta, eta_prim)         eta_prim = -2 bc(sum_{p^k <= 200} cos(gamma log p^k)/(k p^{k/2}))
  A4 theta statistic             corr(bc logit theta, bc dlog w), theta_ref_R17.theta_stats
  P6 on window IV                rho(k) of eta_hat within blocks, k = 1..10; distances to the frozen
                                 prediction curves rho_prim / rho_gue; Var(eta_hat)
  Direct channel (all windows)   dR2 = R2(eta ~ eta_hat + eta_prim) - R2(eta ~ eta_hat), rank of the actual
                                 prime frequencies among 200 fake sets (same amplitudes, log-frequencies
                                 uniform in [log 2, log 200], seeds 9000+s) -- VERBATIM from w4_refs.py
                                 (scheme "s9000" of the preregistration); rank = (#fakes with dR2 >= real)+1 / 201
Usage: python3 krein_refs.py
"""
import json, hashlib, numpy as np
from w4prep_lib import (BS, K, N, blockcenter, eta_hat_from, eta_from_zprime, eta_prim_from,
                        prime_terms, within_block_autocorr, ols, ols_multi)
from theta_ref_R17 import theta_stats

def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()

ZC, ZP, CURVES = "zeros_cache_2055.json", "zprime_cache_2030.json", "w4_prediction_curves.json"
zc = json.load(open(ZC)); zp = json.load(open(ZP)); curves = json.load(open(CURVES))
print(f"inputs: {ZC} {sha(ZC)[:16]}  {ZP} {sha(ZP)[:16]}  {CURVES} {sha(CURVES)[:16]}")
WIN = {"I": 25, "II": 500, "III": 1000, "IV": 1530}   # 0-based start index of the window core
terms = prime_terms(200); assert len(terms) == 60
NFAKE = 200

def fake_sets(scheme="s9000"):
    """200 Fake-Termlisten: Amplituden der echten 60 Terme, Frequenzen U(log 2, log 200).  [w4_refs.py, verbatim]"""
    lo, hi = np.log(2), np.log(200)
    amps = [amp for _, amp in terms]
    out = []
    base = int(scheme[1:])
    for s in range(NFAKE):
        rng = np.random.default_rng(base + s)
        out.append(list(zip(rng.uniform(lo, hi, size=len(terms)), amps)))
    return out

def direct_channel(eta, eh, ep, g):
    """dR2 of the partial regression and the rank of the actual frequencies among the 200 fakes  [w4_refs.py]."""
    b1, a1, r1, R2_1 = ols(eta, eh)
    beta, R2_full = ols_multi(eta, [eh, ep])
    dR2 = R2_full - R2_1
    fd = []
    for ft in fake_sets("s9000"):
        epf = eta_prim_from(g, ft)
        fd.append(ols_multi(eta, [eh, epf])[1] - R2_1)
    fd = np.array(fd)
    n_ge = int((fd >= dR2).sum())
    return dict(dR2=float(dR2), R2_gap=float(R2_1), R2_full=float(R2_full), fakes_ge_real=n_ge,
                rank=f"{n_ge + 1}/{NFAKE + 1}", fake_dR2_max=float(fd.max()), fake_dR2_median=float(np.median(fd)))

out = {}
for name, i0 in WIN.items():
    gext = np.array([float(v) for v in zc[i0 - K:i0 + N + K]])
    g = gext[K:K + N]
    zpw = np.array([float(v) for v in zp[i0:i0 + N]])
    eta = eta_from_zprime(zpw)
    eh = eta_hat_from(gext)
    ep = eta_prim_from(g, terms)
    c_had = np.corrcoef(eta, eh)[0, 1]
    slope = np.polyfit(eh, eta, 1)[0]
    c_ghk = np.corrcoef(eta, ep)[0, 1]
    c_ghk_hat = np.corrcoef(eh, ep)[0, 1]
    dc = direct_channel(eta, eh, ep, g)
    out[name] = dict(window=f"#{i0+1}-#{i0+N}", read_max=int(i0 + N + K),
                     hadamard_corr=float(c_had), hadamard_slope=float(slope),
                     ghk_corr_eta_etaprim=float(c_ghk), ghk_corr_etahat_etaprim=float(c_ghk_hat),
                     sigma_eta_hat=float(eh.std()), var_eta_hat=float(eh.var()), direct_channel=dc)
    print(f"window {name} ({out[name]['window']}, highest ordinate read #{out[name]['read_max']}): "
          f"corr(eta,eta_hat) {c_had:.5f} slope {slope:.4f} | corr(eta,eta_prim) {c_ghk:.5f} "
          f"[corr(eta_hat,eta_prim) {c_ghk_hat:.4f}] | Var(eta_hat) {eh.var():.4f}")
    print(f"  direct channel: dR2 = {dc['dR2']:.3e}  fakes with dR2 >= real: {dc['fakes_ge_real']}/{NFAKE}  "
          f"rank {dc['rank']}  (max fake {dc['fake_dR2_max']:.2e}, median {dc['fake_dR2_median']:.2e})")
    if name in ("III", "IV"):
        th = theta_stats(zc, zp, i0, N)
        out[name]["theta_corr"] = th["corr_logit_theta_dlogw"]
        print(f"  theta (theta_ref_R17): {th['corr_logit_theta_dlogw']:+.4f}")
    if name == "IV":
        rho = np.array([within_block_autocorr(eh, k) for k in range(1, 11)])
        rp = np.array(curves["rho_prim"][1:11]); rg = np.array(curves["rho_gue"][1:11])
        d_prim = float(np.linalg.norm(rho - rp)); d_gue = float(np.linalg.norm(rho - rg))
        out[name].update(rho_k=[float(v) for v in rho], d_prim_rho=d_prim, d_gue_rho=d_gue,
                         rho_prim=[float(v) for v in rp], rho_gue=[float(v) for v in rg])
        print(f"  P6 (IV): rho(1..10) = " + " ".join(f"{v:+.3f}" for v in rho))
        print(f"  P6a: d_prim_rho = {d_prim:.4f}   d_gue_rho = {d_gue:.4f}   (register: 0.3653 / 1.4547)")
        print(f"  P6b: Var(eta_hat) = {eh.var():.4f}  (register: 1.103; threshold 1.96; prediction 0.939 / RMT 4.09)")
json.dump(out, open("krein_refs.json", "w"), indent=1)
print("register: hadamard 0.996 / 0.99805 (III/IV); ghk 0.917 / 0.92583; theta -0.77 / -0.7667; "
      "direct channel dR2 0.602 / 2.1e-3 / 1.95e-4 / 1.3e-6 (I-IV), rank 1/201 (II, III), 120/201 (IV)")
