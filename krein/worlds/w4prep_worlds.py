#!/usr/bin/env python3
"""Sprint W4-PREP -- Weltenbau (Saitenprofile, beide Gauges, dps 80).

Aufgabe C (identische Entfaltung, PREREG par.4 / Nachlese N6a) und Aufgabe A3 (Blindvorhersage).
Design wie r10c_run.py (Startprompt R10C par.3, Konventionen K1-K9), ergaenzt um den Entfaltungs-
schalter fuer die GUE-Welten UND fuer die zeta-Welt:

  unfold = poly9  : R10C-Original -- polyfit Grad 9 ueber 750 Eigenwerte (symmetrischer Pad 100),
                    zeta: rohe Ordinaten                                     (NICHT identisch)
  unfold = semi   : Variante (i) -- analytische Dichte beidseitig: GUE Halbkreis-Zaehlfunktion
                    (R = 2 sqrt(2M)), zeta: N(T) = rohe Ordinaten             (identisch)
  unfold = poly9a : Variante (ii) -- polyfit Grad 9 ueber 750 Niveaus beidseitig, Pad 200 unten /
                    0 oben (bei zeta erzwungen: #1526+ ist versiegelt), zeta wird entfaltet und ueber
                    nbar_inv zurueckgefaltet                                  (identisch)

Alle GUE-Welten: Dumitriu-Edelman beta=2, M=3000, Seeds 3000+sd (dieselben Matrizen wie R10C, nur die
Entfaltung wechselt). Abbildung auf die W2-Dichte: nbar_inv(counts + 1000), dps 40 (K4).
Gewichte: w = exp(eta_hat)/sum, eta_hat = -2 bc(K-Nachbar-Logabstandssumme); Varianzabgleich (matched):
eta_hat_GUE * sigma(eta_hat_zeta[unfold])/sigma(eta_hat_GUE).
Blindvorhersage (README R8/R9): w_pred = wg(gamma) * exp(eta_hat), wg = (log(gamma/2pi))^-2 (Theorie-Trend,
keine angepassten Parameter); w_meas = 1/|zeta'|^2. Beide durch dieselbe permB-Pipeline (32 Seeds 700+s).

WAECHTER W1: kein Index > 1525 (asserts in w4prep_lib; hier zusaetzlich beim Fensterzugriff).

Aufrufe
  python3 w4prep_worlds.py zeta etahat            # zeta-Welt roh (= Variante (i)-Seite, = R10C)
  python3 w4prep_worlds.py zeta poly9a            # zeta-Welt poly-9-entfaltet (Variante (ii))
  python3 w4prep_worlds.py zprime                 # W2-Anker-Nachbau 1/|zeta'|^2 (drift_z 14.62)
  python3 w4prep_worlds.py gue semi   0 1 ...     # Variante (i)
  python3 w4prep_worlds.py gue poly9a 0 1 ...     # Variante (ii)
  python3 w4prep_worlds.py gue poly9  0 1 ...     # R10C-Replikation (Kontrolle)
  python3 w4prep_worlds.py blind W3|W2|W1s        # Blindvorhersage: meas + pred
"""
import json, os, sys, time, warnings
import numpy as np
from scipy.linalg import eigh_tridiagonal
from mpmath import mp, mpf
from chain_lab import nbar_inv
from w4prep_lib import (BS, K, N, CUT, NPERM, HARD_MAX_ZERO, W4_FIRST, load_zeros, window_ext,
                        eta_hat_from, blockcenter, blockmean, world_profiles, zstat, drift_profile,
                        nbar_f, rhobar_f)

OUT = "worlds"
I0 = 1000                     # 0-basiert: Index 1000 = Nullstelle #1001 (W2)
M_GUE = 3000
PAD_SYM = 100                 # R10C
PAD_LO_A, PAD_HI_A = 200, 0   # poly9a: identisch beidseitig; oben 0 wegen Versiegelung (#1526+)


def save_world(name, **kw):
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, name + ".npz"), **kw)


def report(tag, eta, w, tm0, can0, Btm, Bcan, summ):
    z_tm, d_tm, loo_tm, k_tm = zstat(tm0, Btm)
    z_cn, d_cn, loo_cn, k_cn = zstat(can0, Bcan)
    Dtm = drift_profile(tm0, Btm); Dcn = drift_profile(can0, Bcan)
    pr = 1.0 / (w ** 2).sum()
    print(f"{tag}: sigma(eta)={np.std(eta):.6f} PR={pr:.1f} | z_tm={z_tm:.4f} ({k_tm}/{NPERM}) "
          f"z_can={z_cn:.4f} ({k_cn}/{NPERM}) |dz|={abs(z_tm-z_cn):.2e} | "
          f"D_tm(cut)={Dtm[-1]:+.4f} D_L(cut)={Dcn[-1]:+.4f} delta={Dtm[-1]-Dcn[-1]:+.4f} "
          f"| sum m = {summ:.12f}", flush=True)
    return dict(z=float(z_tm), z_can=float(z_cn), over=k_tm, d=float(d_tm), D_tm_cut=float(Dtm[-1]),
                D_L_cut=float(Dcn[-1]), sigma_eta=float(np.std(eta)), PR=float(pr))


# ---------------------------------------------------------------- Entfaltungen
def counts_to_gext(counts):
    """nbar_inv(c + 1000) sequentiell mit Warmstart, dps 40 (K4). Liefert float-Ordinaten."""
    mp.dps = 40
    gl, prev = [], None
    for c in counts:
        prev = nbar_inv(mpf(float(c + 1000)), T0=prev)
        gl.append(float(prev))
    gext = np.array(gl)
    assert np.all(np.diff(gext) > 0), "Entfaltung nicht monoton"
    return gext


def gue_eigs(sd):
    rng = np.random.default_rng(3000 + sd)
    d = rng.normal(size=M_GUE) * np.sqrt(2.0)
    e = np.sqrt(rng.chisquare(2 * np.arange(M_GUE - 1, 0, -1)))
    return eigh_tridiagonal(d, e, eigvals_only=True)


def semicircle_count(x, M=M_GUE):
    R = 2.0 * np.sqrt(2.0 * M)                       # Radius fuer d~N(0,2), e~chi_{2(M-k)} (numerisch verifiziert)
    x = np.clip(np.asarray(x, float), -R, R)
    return M * (0.5 + x * np.sqrt(R * R - x * x) / (np.pi * R * R) + np.arcsin(x / R) / np.pi)


def gue_gext(sd, unfold):
    """Erweiterte Ordinaten (N+2K) einer GUE-Welt in gamma-Raum mit W2-Dichte."""
    ev = gue_eigs(sd)
    i0 = (M_GUE - (N + 2 * K)) // 2                  # 1225
    seg = ev[i0:i0 + N + 2 * K]
    wmsg = []
    if unfold == "poly9":
        win = ev[i0 - PAD_SYM:i0 + N + 2 * K + PAD_SYM]
        ranks = np.arange(i0 - PAD_SYM, i0 + N + 2 * K + PAD_SYM)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            coef = np.polyfit(win, ranks, 9)
        wmsg = [str(w.message)[:80] for w in wl]
        unf = np.polyval(coef, seg)
    elif unfold == "poly9a":
        win = ev[i0 - PAD_LO_A:i0 + N + 2 * K + PAD_HI_A]
        ranks = np.arange(i0 - PAD_LO_A, i0 + N + 2 * K + PAD_HI_A)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            coef = np.polyfit(win, ranks, 9)
        wmsg = [str(w.message)[:80] for w in wl]
        unf = np.polyval(coef, seg)
    elif unfold == "semi":
        unf = semicircle_count(seg)
    else:
        raise ValueError(unfold)
    counts = unf - unf[0] + 0.5 - K                  # mittlere N auf c ~ [1/2, N-1/2] wie W2 (gue_fair)
    return counts_to_gext(counts), counts, wmsg


def zeta_gext(unfold):
    """zeta-Seite W2: roh (semi/poly9) oder poly-9-entfaltet + zurueckgefaltet (poly9a)."""
    lo, hi = I0 + 1 - K, I0 + N + K                  # #976 .. #1525
    assert hi <= HARD_MAX_ZERO and hi < W4_FIRST
    if unfold in ("semi", "poly9", "raw"):
        gext = load_zeros(lo, hi)
        return gext, None, []
    if unfold == "poly9a":
        flo, fhi = lo - PAD_LO_A, hi + PAD_HI_A      # #776 .. #1525
        assert fhi <= HARD_MAX_ZERO
        win = load_zeros(flo, fhi)
        ranks = np.arange(flo, fhi + 1) - 1.0        # 0-basierter Rang wie bei GUE (i0 = Index-1)
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            coef = np.polyfit(win, ranks, 9)
        wmsg = [str(w.message)[:80] for w in wl]
        seg = load_zeros(lo, hi)
        unf = np.polyval(coef, seg)
        counts = unf - unf[0] + 0.5 - K
        return counts_to_gext(counts), counts, wmsg
    raise ValueError(unfold)


# ---------------------------------------------------------------- Laeufe
def run_zeta(unfold):
    name = "zeta_etahat" if unfold in ("semi", "raw") else f"zeta_{unfold}"
    if os.path.exists(os.path.join(OUT, name + ".npz")):
        print(f"  {name}: vorhanden, uebersprungen", flush=True); return
    gext, counts, wmsg = zeta_gext(unfold)
    g = gext[K:K + N]
    eta = eta_hat_from(gext)
    w = np.exp(eta); w /= w.sum()
    print(f"[{name}] W2 #{I0+1}-#{I0+N}, Puffer bis #{I0+N+K} (< #{W4_FIRST}); polyfit-Warnungen={wmsg}", flush=True)
    tm0, can0, Btm, Bcan, summ = world_profiles(g, w, log=name)
    save_world(name, gext=gext, eta=eta, w=w, tm=tm0, can=can0, Btm=Btm, Bcan=Bcan, summ=summ,
               counts=np.array([]) if counts is None else counts, unfold=unfold)
    report(name, eta, w, tm0, can0, Btm, Bcan, summ)


def run_zprime():
    if os.path.exists(os.path.join(OUT, "zeta_zprime.npz")):
        print("  zeta_zprime: vorhanden, uebersprungen", flush=True); return
    gext, g, zp, span = window_ext("W2")
    w = 1.0 / zp ** 2; w /= w.sum()
    eta = blockcenter(np.log(w))
    print(f"[zeta_zprime] W2 gelesen #{span[0]}-#{span[1]}", flush=True)
    tm0, can0, Btm, Bcan, summ = world_profiles(g, w, log="zeta_zprime")
    save_world("zeta_zprime", gext=gext, eta=eta, w=w, tm=tm0, can=can0, Btm=Btm, Bcan=Bcan, summ=summ)
    report("zeta_zprime", eta, w, tm0, can0, Btm, Bcan, summ)


def run_gue(unfold, sds, mode="matched"):
    gz, _, _ = zeta_gext(unfold)
    sig_z = float(np.std(eta_hat_from(gz)))          # K2: sigma der zeta-Welt DERSELBEN Entfaltung
    print(f"[gue/{unfold}/{mode}] sigma(eta_hat_zeta[{unfold}]) = {sig_z:.12f}", flush=True)
    for sd in sds:
        name = f"gue_{unfold}_{mode}_sd{sd:02d}"
        if os.path.exists(os.path.join(OUT, name + ".npz")):
            print(f"  {name}: vorhanden, uebersprungen", flush=True)
            continue
        t0 = time.time()
        gext, counts, wmsg = gue_gext(sd, unfold)
        g = gext[K:K + N]
        eta_raw = eta_hat_from(gext)
        sig_raw = float(np.std(eta_raw))
        scale = sig_z / sig_raw if mode == "matched" else 1.0
        eta = eta_raw * scale
        w = np.exp(eta); w /= w.sum()
        tm0, can0, Btm, Bcan, summ = world_profiles(g, w, log=name)
        save_world(name, gext=gext, counts=counts, eta_raw=eta_raw, eta=eta, w=w, tm=tm0, can=can0,
                   Btm=Btm, Bcan=Bcan, sig_raw=sig_raw, sig_z=sig_z, scale=scale, summ=summ,
                   seed=3000 + sd, unfold=unfold)
        print(f"  seed {3000+sd}: sigma_raw={sig_raw:.6f} scale={scale:.6f} polyfit-Warnungen={wmsg}", flush=True)
        report(name, eta, w, tm0, can0, Btm, Bcan, summ)
        print(f"  [{time.time()-t0:.0f}s]", flush=True)


def run_blind(win):
    """Blindvorhersage (R9-Setup): meas = 1/|zeta'|^2, pred = wg*exp(eta_hat), wg = (log(g/2pi))^-2."""
    gext, g, zp, span = window_ext(win)
    print(f"[blind/{win}] gelesen #{span[0]}-#{span[1]} (max #{HARD_MAX_ZERO})", flush=True)
    eta_hat = eta_hat_from(gext)
    w_meas = 1.0 / zp ** 2; w_meas /= w_meas.sum()
    wg = np.log(g / (2 * np.pi)) ** (-2.0)
    w_pred = wg * np.exp(eta_hat); w_pred /= w_pred.sum()
    res = {}
    for tag, w in (("meas", w_meas), ("pred", w_pred)):
        name = f"blind_{win}_{tag}"
        if os.path.exists(os.path.join(OUT, name + ".npz")):
            print(f"  {name}: vorhanden, uebersprungen", flush=True); continue
        tm0, can0, Btm, Bcan, summ = world_profiles(g, w, log=name)
        save_world(name, gext=gext, eta_hat=eta_hat, w=w, wg=wg, zp=zp, tm=tm0, can=can0, Btm=Btm,
                   Bcan=Bcan, summ=summ, span=np.array(span))
        res[tag] = report(name, blockcenter(np.log(w)), w, tm0, can0, Btm, Bcan, summ)
    if len(res) == 2:
        print(f"  blind {win}: D_pred/D_meas (total-mass, cut) = {res['pred']['D_tm_cut']/res['meas']['D_tm_cut']:.4f}",
              flush=True)


if __name__ == "__main__":
    a = sys.argv[1]
    if a == "zeta":
        run_zeta(sys.argv[2] if len(sys.argv) > 2 else "raw")
    elif a == "zprime":
        run_zprime()
    elif a == "gue":
        run_gue(sys.argv[2], [int(v) for v in sys.argv[3:]])
    elif a == "blind":
        run_blind(sys.argv[2])
    else:
        raise SystemExit(__doc__)
