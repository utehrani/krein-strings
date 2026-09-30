#!/usr/bin/env python3
"""Sprint R10C -- Weltenbau und Saitenprofile (Messphase).

Vorregistriertes Design: Sprint_R10C_Startprompt.md par.3 (unveraendert).
Auslegungs-Konventionen K1-K9: R10C_Konventionen_vor_Datenkontakt.md (vor Datenkontakt).

Welten
  zeta   : Ordinaten #976-#1525 (W2 = #1001-#1500 + K=25 Puffer), eta_hat-Gewichte
  zprime : dieselben Knoten, Gewichte 1/|zeta'|^2 (nur Waechter W2 / Diagnose K9a)
  gue    : Seeds 3000+sd, Dumitriu-Edelman beta=2, M=3000, Entfaltung + Abbildung auf die
           W2-Dichte exakt wie gue_fair.py; mode = matched (primaer) | raw (Sekundaer i)
Gewichte (identische Regel): w = exp(eta_hat), eta_hat = -2*blockcenter(K-Nachbar-Logabstandssumme)
Varianzabgleich (primaer): eta_hat_GUE -> eta_hat_GUE * sigma(eta_hat_zeta)/sigma(eta_hat_GUE)
Je Welt gespeichert: Profil log m_r der echten Paarung + 32 permB-Profile (Seeds 700+s),
  in total-mass-Gauge (log m_r) UND kanonischer Gauge (log(m_r/m_0)), dps 80.

Aufrufe
  python3 r10c_run.py zeta
  python3 r10c_run.py zprime
  python3 r10c_run.py gue matched 0 1 2 ...
  python3 r10c_run.py gue raw 0 1 2 ...
WAECHTER W4: hoechster gelesener Ordinatenindex = #1525 (assert).
"""
import json, os, sys, time, warnings
import numpy as np
from scipy.linalg import eigh_tridiagonal
from mpmath import mp, mpf
from string_lab import measure_to_string
from chain_lab import nbar_inv
from round3_build import block_permute

BS, K, N = 25, 25, 500
I0 = 1000                      # 0-basiert: Index 1000 = Nullstelle #1001
NPERM = 32                     # permB-Seeds 700+s, s = 0..31
CUT = int(0.85 * N)            # 425
ZEROS = "zeros_cache_1525.json"
ZPRIME = "zprime_cache_1500.json"
OUT = "worlds"
W4_FIRST_FORBIDDEN = 1531      # Praeregistrierungsgrenze


# ------------------------------------------------------------------ Bausteine
def blockcenter(x):
    o = x.copy()
    for b in range(0, N, BS):
        o[b:b + BS] -= x[b:b + BS].mean()
    return o


def eta_hat_from(gext):
    """WOERTLICH gue_fair.eta_hat_from: gext Laenge N+2K; eta_hat der mittleren N."""
    s = np.zeros(N)
    for j in range(N):
        gj = gext[K + j]
        acc = 0.0
        for d in range(1, K + 1):
            acc += np.log(abs(gj - gext[K + j - d])) + np.log(abs(gj - gext[K + j + d]))
        s[j] = acc
    return -2.0 * blockcenter(s)


def load_zeta_gext():
    zc = json.load(open(ZEROS))
    assert len(zc) < W4_FIRST_FORBIDDEN, f"W4-WAECHTER: Cache enthaelt {len(zc)} Eintraege"
    lo, hi = I0 - K, I0 + N + K           # 975 .. 1525 (exklusiv) -> #976 .. #1525
    assert hi <= 1525 and hi < W4_FIRST_FORBIDDEN, "W4-WAECHTER verletzt"
    gext = np.array([float(v) for v in zc[lo:hi]])
    assert len(gext) == N + 2 * K
    return gext, (lo + 1, hi)             # 1-basierte Indexspanne (#976, #1525)


def gue_gext(sd):
    """WOERTLICH gue_fair (GUE-Zweig): Seeds 3000+sd, M=3000, polyfit Grad 9, pad 100,
    counts auf [1/2, N-1/2] (mittlere N), Abbildung nbar_inv(c+1000) mit Warmstart. K4: dps 40."""
    rng = np.random.default_rng(3000 + sd)
    M = 3000
    d = rng.normal(size=M) * np.sqrt(2.0)
    e = np.sqrt(rng.chisquare(2 * np.arange(M - 1, 0, -1)))
    ev = eigh_tridiagonal(d, e, eigvals_only=True)
    i0 = (M - (N + 2 * K)) // 2
    pad = 100
    win = ev[i0 - pad:i0 + N + 2 * K + pad]
    ranks = np.arange(i0 - pad, i0 + N + 2 * K + pad)
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always")
        coef = np.polyfit(win, ranks, 9)
    wmsg = [str(w.message)[:80] for w in wlist]
    unf = np.polyval(coef, ev[i0:i0 + N + 2 * K])
    counts = unf - unf[0] + 0.5 - K
    mp.dps = 40
    gl, prev = [], None
    for c in counts:
        prev = nbar_inv(mpf(float(c + 1000)), T0=prev)
        gl.append(float(prev))
    gext = np.array(gl)
    assert np.all(np.diff(gext) > 0), "Entfaltung nicht monoton"
    return gext, counts, wmsg


def profiles(g, w, tag):
    """Saitenprofile (dps 80) der echten Paarung + NPERM Blockpermutationen, beide Gauges.
    K3: lambda aus float-Ordinaten bei mp.dps = 80, identisch in allen Welten."""
    mp.dps = 80
    lam = [(mpf(float(g[i])) / mpf(float(g[-1]))) ** 2 for i in range(N)]

    def F(ww):
        mp.dps = 80
        v = [mpf(float(x)) for x in ww]
        t = mp.fsum(v)
        l, m, *_ = measure_to_string(lam, [x / t for x in v], dps=80)
        tm = np.array([float(mp.log(x)) for x in m])            # total-mass-Gauge: log m_r
        can = np.array([float(mp.log(x / m[0])) for x in m])    # kanonisch: log(m_r/m_0)
        summ = float(mp.fsum(m))                                # Kontrolle: Summe m = s_0 = 1
        return tm, can, summ

    t0 = time.time()
    tm0, can0, s0 = F(w)
    Btm, Bcan = [], []
    for s in range(NPERM):
        rng = np.random.default_rng(700 + s)
        p = block_permute(rng, N, BS)
        a, b, _ = F(w[p])
        Btm.append(a); Bcan.append(b)
        if (s + 1) % 8 == 0:
            print(f"    {tag}: permB {s+1}/{NPERM} [{time.time()-t0:.0f}s]", flush=True)
    return tm0, can0, np.array(Btm), np.array(Bcan), s0


def zstat(x, B, cut=CUT):
    """WOERTLICH round7_window.phase_closure: d = std_r(D), LOO-Null ueber die permB-Seeds."""
    xz = x[:cut]
    Bc = B[:, :cut]
    n = Bc.shape[0]
    d = np.std(xz - Bc.mean(0))
    loo = np.array([np.std(Bc[j] - np.delete(Bc, j, 0).mean(0)) for j in range(n)])
    z = (d - loo.mean()) / loo.std(ddof=1)
    return z, d, loo, int((d > loo).sum())


def save_world(name, **kw):
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, name + ".npz"), **kw)


def report(tag, eta, w, tm0, can0, Btm, Bcan, summ):
    z_tm, d_tm, loo_tm, k_tm = zstat(tm0, Btm)
    z_cn, d_cn, loo_cn, k_cn = zstat(can0, Bcan)
    Dtm = (tm0 - Btm.mean(0))[:CUT]
    Dcn = (can0 - Bcan.mean(0))[:CUT]
    pr = 1.0 / (w ** 2).sum()
    print(f"{tag}: sigma(eta)={np.std(eta):.6f} PR={pr:.1f} | z_tm={z_tm:.4f} ({k_tm}/{NPERM}) "
          f"z_can={z_cn:.4f} ({k_cn}/{NPERM}) |dz|={abs(z_tm-z_cn):.2e} | "
          f"D_tm(cut)={Dtm[-1]:+.4f} D_L(cut)={Dcn[-1]:+.4f} delta={Dtm[-1]-Dcn[-1]:+.4f} "
          f"| sum m = {summ:.12f}", flush=True)


# ------------------------------------------------------------------ Laeufe
def run_zeta(kind):
    gext, span = load_zeta_gext()
    g = gext[K:K + N]
    eta = eta_hat_from(gext)
    if kind == "zeta":
        w = np.exp(eta); w /= w.sum()
        name = "zeta_etahat"
    else:                                   # Waechter W2 / K9a: Gewichte 1/|zeta'|^2
        zp = np.array([float(v) for v in json.load(open(ZPRIME))])
        assert len(zp) == 1500
        w = 1.0 / zp[I0:I0 + N] ** 2; w /= w.sum()
        name = "zeta_zprime"
    print(f"[{name}] Ordinaten #{span[0]}-#{span[1]} gelesen (W4-Waechter: max #{span[1]} < #1531)")
    tm0, can0, Btm, Bcan, summ = profiles(g, w, name)
    save_world(name, gext=gext, eta=eta, w=w, tm=tm0, can=can0, Btm=Btm, Bcan=Bcan,
               span=np.array(span), summ=summ)
    report(name, eta if kind == "zeta" else np.log(w) - blockmean(np.log(w)), w,
           tm0, can0, Btm, Bcan, summ)


def blockmean(x):
    o = np.zeros_like(x)
    for b in range(0, N, BS):
        o[b:b + BS] = x[b:b + BS].mean()
    return o


def run_gue(mode, sds):
    gz, _ = load_zeta_gext()
    sig_z = float(np.std(eta_hat_from(gz)))           # K2: sigma der zeta-Welt (unveraendert)
    print(f"[gue/{mode}] sigma(eta_hat_zeta) = {sig_z:.12f}", flush=True)
    for sd in sds:
        name = f"gue_{mode}_sd{sd:02d}"
        if os.path.exists(os.path.join(OUT, name + ".npz")):
            print(f"  {name}: vorhanden, uebersprungen", flush=True)
            continue
        t0 = time.time()
        gext, counts, wmsg = gue_gext(sd)
        g = gext[K:K + N]
        eta_raw = eta_hat_from(gext)
        sig_raw = float(np.std(eta_raw))
        scale = sig_z / sig_raw if mode == "matched" else 1.0
        eta = eta_raw * scale
        w = np.exp(eta); w /= w.sum()
        tm0, can0, Btm, Bcan, summ = profiles(g, w, name)
        save_world(name, gext=gext, counts=counts, eta_raw=eta_raw, eta=eta, w=w,
                   tm=tm0, can=can0, Btm=Btm, Bcan=Bcan, sig_raw=sig_raw, sig_z=sig_z,
                   scale=scale, summ=summ, seed=3000 + sd)
        print(f"  seed {3000+sd}: sigma_raw={sig_raw:.6f} scale={scale:.6f} "
              f"sigma_nach={np.std(eta):.12f} polyfit-Warnungen={wmsg}", flush=True)
        report(name, eta, w, tm0, can0, Btm, Bcan, summ)
        print(f"  [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    a = sys.argv[1]
    if a in ("zeta", "zprime"):
        run_zeta(a)
    elif a == "gue":
        run_gue(sys.argv[2], [int(v) for v in sys.argv[3:]])
    else:
        raise SystemExit(__doc__)
