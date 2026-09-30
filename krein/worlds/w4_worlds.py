#!/usr/bin/env python3
"""Sprint W4 -- Weltenbau (Saitenprofile, beide Gauges, dps 80), parametrisiert nach Fenster.

WOERTLICH w4prep_worlds.py (sha256 3810863147d25165) bis auf drei Parameter je Fenster:
  I0        0-basierter Kernstart          W2: 1000 (#1001)          W4: 1530 (#1531)
  SEEDBASE  GUE-Seeds SEEDBASE+sd         W2: 3000 (R10C)           W4: 8000 (PREREG par.3 P5, W6)
  Loader    Index-Guard                   W2: w4prep_lib (<= 1525)  W4: w4_lib (<= 2055)
Die Abbildung auf die Fensterdichte ist nbar_inv(counts + I0)  (W2: +1000, identisch mit R10C/gue_fair).
Mit I0 = 1000, SEEDBASE = 3000 ist jede Welt bitgleich mit w4prep_worlds/r10c_run (Code-Pfad-Probe W2).

Entfaltungen (PREREG par.3 P5, par.4):
  semi   : (i) PRIMAER  -- GUE Halbkreis-Zaehlfunktion (R = 2 sqrt(2M)); zeta: N(T) = rohe Ordinaten
  poly9a : (ii) Robustheit -- polyfit Grad 9 ueber 750 Niveaus beidseitig, Pad 200 unten / 0 oben
           (zeta: Fit #1306-#2055 bei W4; oben 0, weil #2056+ nie gelesen wird); zeta entfaltet + zurueckgefaltet
  poly9  : R10C-Original (nur GUE, nur Code-Pfad-Probe W2)
Gewichte: w = exp(eta_hat)/sum; Varianzabgleich eta_hat_GUE * sigma(eta_hat_zeta[dieselbe Entfaltung])/sigma(eta_hat_GUE).
Blindvorhersage (README R8/R9): w_pred = (log(g/2pi))^-2 exp(eta_hat); w_meas = 1/|zeta'|^2; beide durch permB 700+s.

Aufrufe
  python3 w4_worlds.py W4 zeta raw | poly9a
  python3 w4_worlds.py W4 zprime
  python3 w4_worlds.py W4 gue semi 0 1 ...      (Seeds 8000+sd)
  python3 w4_worlds.py W4 gue poly9a 0 1 ...
  python3 w4_worlds.py W4 blind
  python3 w4_worlds.py W2 gue semi 24           (Code-Pfad-Probe: W4-PREP z = 9.815)
  python3 w4_worlds.py W2 zeta poly9a           (Code-Pfad-Probe: W4-PREP z = 13.9206, D^L -0.2076)
"""
import os, sys, time, warnings
import numpy as np
from scipy.linalg import eigh_tridiagonal
from mpmath import mp, mpf
from chain_lab import nbar_inv
from w4prep_lib import (BS, K, N, CUT, NPERM, eta_hat_from, blockcenter, world_profiles, zstat, drift_profile)
from w4prep_worlds import semicircle_count, report       # woertlich (Halbkreis, Konsolenbericht)

WIN = sys.argv[1]
CFG = {"W2": dict(I0=1000, SEEDBASE=3000, OUT="worlds_w2check"),
       "W4": dict(I0=1530, SEEDBASE=8000, OUT="worlds_w4")}[WIN]
I0, SEEDBASE, OUT = CFG["I0"], CFG["SEEDBASE"], CFG["OUT"]
if WIN == "W2":
    import w4prep_lib as L
else:
    import w4_lib as L
M_GUE = 3000
PAD_SYM = 100
PAD_LO_A, PAD_HI_A = 200, 0


def save_world(name, **kw):
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, name + ".npz"), **kw)


def counts_to_gext(counts):
    """nbar_inv(c + I0) sequentiell mit Warmstart, dps 40 (K4)."""
    mp.dps = 40
    gl, prev = [], None
    for c in counts:
        prev = nbar_inv(mpf(float(c + I0)), T0=prev)
        gl.append(float(prev))
    gext = np.array(gl)
    assert np.all(np.diff(gext) > 0), "Entfaltung nicht monoton"
    return gext


def gue_eigs(sd):
    rng = np.random.default_rng(SEEDBASE + sd)
    d = rng.normal(size=M_GUE) * np.sqrt(2.0)
    e = np.sqrt(rng.chisquare(2 * np.arange(M_GUE - 1, 0, -1)))
    return eigh_tridiagonal(d, e, eigvals_only=True)


def gue_gext(sd, unfold):
    ev = gue_eigs(sd)
    i0 = (M_GUE - (N + 2 * K)) // 2                  # 1225
    seg = ev[i0:i0 + N + 2 * K]
    wmsg, fitspan = [], None
    if unfold in ("poly9", "poly9a"):
        plo, phi = (PAD_SYM, PAD_SYM) if unfold == "poly9" else (PAD_LO_A, PAD_HI_A)
        win = ev[i0 - plo:i0 + N + 2 * K + phi]
        ranks = np.arange(i0 - plo, i0 + N + 2 * K + phi)
        fitspan = (int(ranks[0]), int(ranks[-1]), len(ranks))
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            coef = np.polyfit(win, ranks, 9)
        wmsg = [str(w.message)[:80] for w in wl]
        unf = np.polyval(coef, seg)
    elif unfold == "semi":
        unf = semicircle_count(seg)
    else:
        raise ValueError(unfold)
    counts = unf - unf[0] + 0.5 - K
    return counts_to_gext(counts), counts, wmsg, fitspan


def zeta_gext(unfold):
    lo, hi = I0 + 1 - K, I0 + N + K                  # W4: #1506 .. #2055 ; W2: #976 .. #1525
    assert hi <= L.HARD_MAX_ZERO
    if unfold in ("semi", "raw"):
        return L.load_zeros(lo, hi), None, [], None
    if unfold == "poly9a":
        flo, fhi = lo - PAD_LO_A, hi + PAD_HI_A      # W4: #1306 .. #2055 ; W2: #776 .. #1525
        assert fhi <= L.HARD_MAX_ZERO
        win = L.load_zeros(flo, fhi)
        ranks = np.arange(flo, fhi + 1) - 1.0
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            coef = np.polyfit(win, ranks, 9)
        wmsg = [str(w.message)[:80] for w in wl]
        seg = L.load_zeros(lo, hi)
        unf = np.polyval(coef, seg)
        counts = unf - unf[0] + 0.5 - K
        return counts_to_gext(counts), counts, wmsg, (flo, fhi, fhi - flo + 1)
    raise ValueError(unfold)


def run_zeta(unfold):
    name = "zeta_etahat" if unfold in ("semi", "raw") else f"zeta_{unfold}"
    if os.path.exists(os.path.join(OUT, name + ".npz")):
        print(f"  {name}: vorhanden, uebersprungen", flush=True); return
    gext, counts, wmsg, fitspan = zeta_gext(unfold)
    g = gext[K:K + N]
    eta = eta_hat_from(gext)
    w = np.exp(eta); w /= w.sum()
    print(f"[{WIN}/{name}] Kern #{I0+1}-#{I0+N}, Puffer #{I0+1-K}-#{I0+N+K}; Entfaltung {unfold}"
          f"{'' if fitspan is None else f' (Fit #{fitspan[0]}-#{fitspan[1]}, {fitspan[2]} Niveaus)'}; polyfit-Warnungen={wmsg}", flush=True)
    tm0, can0, Btm, Bcan, summ = world_profiles(g, w, log=name)
    save_world(name, gext=gext, eta=eta, w=w, tm=tm0, can=can0, Btm=Btm, Bcan=Bcan, summ=summ,
               counts=np.array([]) if counts is None else counts, unfold=unfold, window=WIN)
    report(f"{WIN}/{name}", eta, w, tm0, can0, Btm, Bcan, summ)


def run_zprime():
    name = "zeta_zprime"
    if os.path.exists(os.path.join(OUT, name + ".npz")):
        print(f"  {name}: vorhanden, uebersprungen", flush=True); return
    gext, g, zp, span = L.window_ext(WIN)
    w = 1.0 / zp ** 2; w /= w.sum()
    eta = blockcenter(np.log(w))
    print(f"[{WIN}/{name}] gelesen #{span[0]}-#{span[1]}", flush=True)
    tm0, can0, Btm, Bcan, summ = world_profiles(g, w, log=name)
    save_world(name, gext=gext, eta=eta, w=w, tm=tm0, can=can0, Btm=Btm, Bcan=Bcan, summ=summ, window=WIN)
    report(f"{WIN}/{name}", eta, w, tm0, can0, Btm, Bcan, summ)


def run_gue(unfold, sds, mode="matched"):
    gz, _, _, _ = zeta_gext(unfold)
    sig_z = float(np.std(eta_hat_from(gz)))
    print(f"[{WIN}/gue/{unfold}/{mode}] sigma(eta_hat_zeta[{unfold}]) = {sig_z:.12f}; Seeds {SEEDBASE}+sd", flush=True)
    for sd in sds:
        name = f"gue_{unfold}_{mode}_sd{sd:02d}"
        if os.path.exists(os.path.join(OUT, name + ".npz")):
            print(f"  {name}: vorhanden, uebersprungen", flush=True)
            continue
        t0 = time.time()
        gext, counts, wmsg, fitspan = gue_gext(sd, unfold)
        g = gext[K:K + N]
        eta_raw = eta_hat_from(gext)
        sig_raw = float(np.std(eta_raw))
        scale = sig_z / sig_raw if mode == "matched" else 1.0
        eta = eta_raw * scale
        w = np.exp(eta); w /= w.sum()
        tm0, can0, Btm, Bcan, summ = world_profiles(g, w, log=name)
        save_world(name, gext=gext, counts=counts, eta_raw=eta_raw, eta=eta, w=w, tm=tm0, can=can0,
                   Btm=Btm, Bcan=Bcan, sig_raw=sig_raw, sig_z=sig_z, scale=scale, summ=summ,
                   seed=SEEDBASE + sd, unfold=unfold, window=WIN)
        print(f"  seed {SEEDBASE+sd}: sigma_raw={sig_raw:.6f} scale={scale:.6f} Fit={fitspan} polyfit-Warnungen={wmsg}", flush=True)
        report(f"{WIN}/{name}", eta, w, tm0, can0, Btm, Bcan, summ)
        print(f"  [{time.time()-t0:.0f}s]", flush=True)


def run_blind():
    gext, g, zp, span = L.window_ext(WIN)
    print(f"[{WIN}/blind] gelesen #{span[0]}-#{span[1]} (Grenze #{L.HARD_MAX_ZERO})", flush=True)
    eta_hat = eta_hat_from(gext)
    w_meas = 1.0 / zp ** 2; w_meas /= w_meas.sum()
    wg = np.log(g / (2 * np.pi)) ** (-2.0)
    w_pred = wg * np.exp(eta_hat); w_pred /= w_pred.sum()
    for tag, w in (("meas", w_meas), ("pred", w_pred)):
        name = f"blind_{WIN}_{tag}"
        if os.path.exists(os.path.join(OUT, name + ".npz")):
            print(f"  {name}: vorhanden, uebersprungen", flush=True); continue
        tm0, can0, Btm, Bcan, summ = world_profiles(g, w, log=name)
        save_world(name, gext=gext, eta_hat=eta_hat, w=w, wg=wg, zp=zp, tm=tm0, can=can0, Btm=Btm,
                   Bcan=Bcan, summ=summ, span=np.array(span), window=WIN)
        report(f"{WIN}/{name}", blockcenter(np.log(w)), w, tm0, can0, Btm, Bcan, summ)


if __name__ == "__main__":
    a = sys.argv[2]
    if a == "zeta":
        run_zeta(sys.argv[3] if len(sys.argv) > 3 else "raw")
    elif a == "zprime":
        run_zprime()
    elif a == "gue":
        run_gue(sys.argv[3], [int(v) for v in sys.argv[4:]])
    elif a == "blind":
        run_blind()
    else:
        raise SystemExit(__doc__)
    if hasattr(L, "guard_report"):
        print("  Guard: " + L.guard_report(), flush=True)
