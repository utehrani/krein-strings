#!/usr/bin/env python3
"""Sprint W4 -- P1 (Hadamard), P2 (GHK-Bruecke + Fake-Rang), P4 (theta).

IDENTISCHER CODE fuer Waechter W3 (W2/W3 konsumiert; Loader w4prep_lib, HARD_MAX 1525) und die Messung
(W4; Loader w4_lib, HARD_MAX 2055). Alle Feldfunktionen woertlich aus w4prep_lib (Referenz W4-PREP),
theta woertlich theta_ref_R17.theta_stats (Referenz Main R74).

Definitionen (PREREG_W4 v1.0 par.2/par.3):
  eta      = bc(log w), w = 1/|zeta'|^2                       (w4prep_lib.eta_from_zprime)
  eta_hat  = -2 bc(sum_{0<|k-j|<=25} log|g_j - g_k|)           (w4prep_lib.eta_hat_from)
  eta_prim = -2 bc(sum_{p^k<=200} cos(g k log p)/(k p^{k/2})), 60 Terme (w4prep_lib.eta_prim_from)
  P1: corr(eta, eta_hat), Steigung eta ~ eta_hat
  P2: corr(eta, eta_prim), Steigung eta ~ eta_prim; Rang: dR2 der Partialregression eta ~ eta_hat + eta_prim
      gegen 200 Fake-Saetze (gleiche Amplituden, log-Frequenzen U[log 2, log 200])
  P4: corr(bc logit theta, bc dlog w), theta aus J^(1)-Eigenwerten (RKPW dps 50), ganzes Fenster

Fake-Schemata:
  orig7    : EIN Generator default_rng(7), 200 Saetze nacheinander (Lesart 'Original-Seed 7', R11)
  legacy7  : np.random.RandomState(7), 200 Saetze nacheinander (alternative Lesart, nur Waechter)
  s5000    : default_rng(5000+s) je Satz (W4-PREP F-b, nur Waechter)
  s9000    : default_rng(9000+s) je Satz, s = 0..199 (PREREG W4: 'Seeds 9000+s')

Aufruf:  python3 w4_refs.py W2          -> w4_refs_W2.json         (Waechter W3; zusaetzlich W3-Fenster als Info)
         python3 w4_refs.py W4 P1P2     -> w4_refs_W4_P1P2.json    (Schritt 3, F1: P1, P2)
         python3 w4_refs.py W4 P4       -> w4_refs_W4_P4.json      (Schritt 4, F2: P4)
"""
import json, sys, time
import numpy as np

WIN = sys.argv[1]
assert WIN in ("W2", "W4")
PARTS = sys.argv[2] if len(sys.argv) > 2 else "ALL"
assert PARTS in ("ALL", "P1P2", "P4")
if WIN == "W2":
    import w4prep_lib as L                    # HARD_MAX 1525 -- W4 bleibt zu
    ZC_MAX, ZP_MAX = L.HARD_MAX_ZERO, L.HARD_MAX_ZPRIME
    FAKE_SCHEMES = ("orig7", "legacy7", "s5000", "s9000")
    WINS = ("W2", "W3")
else:
    import w4_lib as L                        # HARD_MAX 2055
    ZC_MAX, ZP_MAX = L.HARD_MAX_ZERO, L.HARD_MAX_ZPRIME
    FAKE_SCHEMES = ("s9000",)
    WINS = ("W4",)
from w4prep_lib import (eta_from_zprime, eta_hat_from, eta_prim_from, prime_terms, ols, ols_multi, BS, K, N)
from theta_ref_R17 import theta_stats

NFAKE = 200
R = dict(window=WIN, loader=L.__name__, hard_max_zero=ZC_MAX, hard_max_zprime=ZP_MAX)
terms = prime_terms(200)
assert len(terms) == 60


def fake_sets(scheme):
    """200 Fake-Termlisten: Amplituden der echten 60 Terme, Frequenzen U(log 2, log 200)."""
    lo, hi = np.log(2), np.log(200)
    amps = [amp for _, amp in terms]
    out = []
    if scheme == "orig7":
        rng = np.random.default_rng(7)
        for _ in range(NFAKE):
            out.append(list(zip(rng.uniform(lo, hi, size=len(terms)), amps)))
    elif scheme == "legacy7":
        rs = np.random.RandomState(7)
        for _ in range(NFAKE):
            out.append(list(zip(rs.uniform(lo, hi, size=len(terms)), amps)))
    else:
        base = int(scheme[1:])
        for s in range(NFAKE):
            rng = np.random.default_rng(base + s)
            out.append(list(zip(rng.uniform(lo, hi, size=len(terms)), amps)))
    return out


t0 = time.time()
for win in WINS:
    if PARTS == "P4":
        res = {}
    gext, g, zp, span = L.window_ext(win)
    eta = eta_from_zprime(zp)
    eh = eta_hat_from(gext)
    ep = eta_prim_from(g, terms)
    b1, a1, r1, R2_1 = ols(eta, eh)                   # P1
    b2, a2, r2, R2_2 = ols(eta, ep)                   # P2 eta ~ eta_prim
    b3, a3, r3, R2_3 = ols(eh, ep)                    # eta_hat ~ eta_prim (Nebenwert, README R11 '0.915')
    beta, R2_full = ols_multi(eta, [eh, ep])
    dR2 = R2_full - R2_1
    res = dict(span=list(span), P1=dict(corr=r1, slope=b1, R2=R2_1),
               P2=dict(corr_eta_prim=r2, slope_eta_prim=b2, corr_etahat_prim=r3, slope_etahat_prim=b3,
                       R2_gap=R2_1, R2_full=R2_full, dR2=dR2, beta_prim_partial=float(beta[2])),
               sigma_eta=float(eta.std()), sigma_eta_hat=float(eh.std()), var_eta_hat=float(np.mean(eh ** 2)))
    print(f"[{win}] gelesen #{span[0]}-#{span[1]}")
    print(f"  P1 Hadamard: corr(eta, eta_hat) = {r1:.5f}  Steigung eta~eta_hat = {b1:.4f}  R2 = {R2_1:.4f}"
          f"  | sigma(eta) {eta.std():.4f} sigma(eta_hat) {eh.std():.4f}")
    print(f"  P2 GHK: corr(eta, eta_prim) = {r2:.5f}  Steigung = {b2:.4f} | corr(eta_hat, eta_prim) = {r3:.5f} "
          f"Steigung {b3:.4f} | dR2 = {dR2:.3e}  beta_prim(partiell) = {beta[2]:+.4f}")
    ranks = {}
    for sch in (FAKE_SCHEMES if PARTS != "P4" else ()):
        fd, fc = [], []
        for ft in fake_sets(sch):
            epf = eta_prim_from(g, ft)
            fd.append(ols_multi(eta, [eh, epf])[1] - R2_1)
            fc.append(np.corrcoef(eta, epf)[0, 1])
        fd, fc = np.array(fd), np.array(fc)
        ranks[sch] = dict(dR2_fakes_ge_real=int((fd >= dR2).sum()), rank_p_dR2=f"{int((fd >= dR2).sum()) + 1}/{NFAKE + 1}",
                          corr_fakes_ge_real=int((fc >= r2).sum()), fake_dR2_max=float(fd.max()), fake_dR2_median=float(np.median(fd)),
                          fake_corr_max=float(fc.max()), fake_corr_absmax=float(np.abs(fc).max()))
        print(f"    Fakes {sch:8s}: #Fakes mit dR2 >= echt: {ranks[sch]['dR2_fakes_ge_real']}/{NFAKE} (Rang-p {ranks[sch]['rank_p_dR2']}; "
              f"max Fake-dR2 {fd.max():.2e}, Median {np.median(fd):.2e}, echt {dR2:.2e}) | corr: {ranks[sch]['corr_fakes_ge_real']}/{NFAKE} "
              f"(max {fc.max():+.3f}, |max| {np.abs(fc).max():.3f})")
    res["P2"]["fake_rank"] = ranks
    if PARTS == "P1P2":
        R[win] = res; print(f"  [{time.time()-t0:.1f}s]"); continue
    # P4 theta -- woertlich theta_ref_R17 (Strings fuer Ordinaten; |zeta'| als float)
    lo, hi = L.WINDOWS[win]
    zc_list = L.load_zeros_str(1, hi)
    zp_list = list(L.load_zprime(1, hi))
    th = theta_stats(zc_list, zp_list, lo - 1, N)
    assert th["max_index_read_1based"] <= ZC_MAX and th["max_index_read_1based"] <= ZP_MAX
    res["P4"] = th
    print(f"  P4 theta (theta_ref_R17): corr(bc logit theta, bc dlog w) = {th['corr_logit_theta_dlogw']:+.4f}  std theta = {th['std_theta']:.4f}"
          f"  | hoechster gelesener Index #{th['max_index_read_1based']}")
    R[win] = res
    print(f"  [{time.time()-t0:.1f}s]")

if hasattr(L, "guard_report"):
    print("  Guard: " + L.guard_report())
OUTJ = f"w4_refs_{WIN}.json" if PARTS == "ALL" else f"w4_refs_{WIN}_{PARTS}.json"
json.dump(R, open(OUTJ, "w"), indent=1)
print(f"{OUTJ} geschrieben")
