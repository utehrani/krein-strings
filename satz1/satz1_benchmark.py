#!/usr/bin/env python3
"""satz1_benchmark.py — Analytische Validierung des Ableitungskalküls (R48).

VOLLSTÄNDIG SPEZIFIZIERTER BENCHMARK (nichts ist implizit):
  Ordinaten    : Riemann-Nullstellen Nr. 1001–1200 (die ersten 200 des
                 Fensters #1001–1500), mpmath.zetazero, 45 Stellen, gecacht
                 in zeros_cache_1500.json (Eintrag k = gamma_{k+1})
  Ableitungen  : |zeta'(rho_k)| ebenda, zprime_cache_1500.json
  Knoten       : lam_j = (gamma_j / gamma_1200)^2   in (0,1]
  Gewichte     : w_j proportional 1/|zeta'(rho_j)|^2, normiert sum_j w_j = 1
  Saitenindex  : e = 169            (N = 200; entspricht dem 0.85-N-Schnitt)
  Präzision    : dps = 120          (Begründung: siehe Summenregel unten)
  Gradient     : einseitige Differenzenquotienten, h = 1e-4
  Hesse        : 4-Punkt-Zentraldifferenz, h = 1e-6, 8 Richtungspaare
                 (numpy default_rng(11), L2-normiert; 3x u=v, 5 gemischt)
  Gauges       : kanonisch (m_0 = 1/s_0) UND total-mass (sum_r m_r = s_0)

PRÄZISIONSHINWEIS (R47/R48): Die Leverage-Summenregel sum_j l0_{n,j} = n+1
ist die erste Größe, die degradiert. Bei dps 80 bricht sie am LETZTEN Index
n = N-1 (203.98 statt 200); da der total-mass-Gauge-Term über alle r mittelt,
ist er dort unbrauchbar. Die kanonische Gauge braucht diesen Index nicht.
Bei dps 120 hält die Summenregel über den vollen Bereich (Fehler < 6e-117).

Aufruf:  python3 satz1_benchmark.py            (alle drei Tests)
"""
import json, time, sys
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.dirname(_HERE)
_sys.path.insert(0, _os.path.join(_ROOT, "lib"))
import numpy as np
from mpmath import mp, mpf
from chain_lab import rkpw
from string_lab import jacobi_to_string

N, E, DPS, OFFSET = 200, 169, 120, 1000
ZEROS = _os.path.join(_ROOT, "data", "zeros_cache_1500.json")
ZPRIME = _os.path.join(_ROOT, "data", "zprime_cache_1500.json")


def setup():
    mp.dps = DPS
    gam = [mpf(v) for v in json.load(open(ZEROS))[OFFSET:OFFSET + N]]
    zp = [mpf(v) for v in json.load(open(ZPRIME))[OFFSET:OFFSET + N]]
    lam = [(g / gam[-1]) ** 2 for g in gam]
    wr = [1 / (v * v) for v in zp]
    tot = mp.fsum(wr)
    return lam, [v / tot for v in wr]


def onp(lam, w):
    """Orthonormalpolynome via Dreitermrekursion aus den Jacobi-Daten."""
    al, be = rkpw(lam, w)
    n = len(lam)
    p = [[1 / mp.sqrt(be[0])] * n]
    for i in range(n - 1):
        pr = p[i - 1] if i > 0 else [mpf(0)] * n
        p.append([((lam[j] - al[i]) * p[i][j] - (mp.sqrt(be[i]) if i > 0 else 0) * pr[j])
                  / mp.sqrt(be[i + 1]) for j in range(n)])
    return p


def leverages(lam, w):
    n = len(lam)
    p = onp(lam, w)
    q = onp(lam, [w[j] * lam[j] for j in range(n)])
    L0 = [[mpf(0)] * n for _ in range(n)]
    L1 = [[mpf(0)] * n for _ in range(n)]
    for j in range(n):
        c0 = c1 = mpf(0)
        for i in range(n):
            c0 += p[i][j] ** 2
            c1 += q[i][j] ** 2
            L0[i][j] = w[j] * c0
            L1[i][j] = w[j] * lam[j] * c1
    return L0, L1, p, q


def logm(lam, w, e, gauge):
    """log m_e in der gewählten Gauge (Ratios sind gauge-invariant)."""
    al, be = rkpw(lam, w)
    l, m = jacobi_to_string(al, be)          # liefert sum m = beta_0 = s_0
    if gauge == "canonical":
        return mp.log(m[e] / m[0]) - mp.log(mp.fsum(w))
    return mp.log(m[e])


def main():
    t = time.time()
    lam, w = setup()
    L0, L1, p, q = leverages(lam, w)
    s0 = mp.fsum(w)
    pi = [w[j] / s0 for j in range(N)]

    print("== Selbstprobe: Leverage-Summenregel (Soll n+1) ==")
    for n in (0, E - 1, E, N - 1):
        S = mp.fsum([L0[n][j] for j in range(N)])
        print(f"   n={n:3d}: Fehler {mp.nstr(abs(S - (n + 1)), 3)}")

    g = lambda r, j: mpf(0) if r == 0 else L0[0][j] - L0[r - 1][j] - L0[r][j] + 2 * L1[r - 1][j]
    al, be = rkpw(lam, w)
    l, m = jacobi_to_string(al, be)
    Sm = mp.fsum(m)
    gb = [mp.fsum([m[r] / Sm * g(r, j) for r in range(N)]) for j in range(N)]
    F = {"canonical": [g(E, j) - pi[j] for j in range(N)],
         "total-mass": [g(E, j) + pi[j] - gb[j] for j in range(N)]}

    print("\n== Gradient: Formel vs. einseitiger Differenzenquotient (h=1e-4) ==")
    h = mpf(10) ** -4
    for gauge in ("canonical", "total-mass"):
        base = logm(lam, w, E, gauge)
        D = []
        for j in range(N):
            w2 = list(w); w2[j] = w[j] * mp.e ** h
            D.append((logm(lam, w2, E, gauge) - base) / h)
        f = [float(v) for v in F[gauge]]; d = [float(v) for v in D]
        mf = sum(f) / N; md = sum(d) / N
        cov = sum((a - mf) * (b - md) for a, b in zip(f, d))
        sf = sum((a - mf) ** 2 for a in f) ** .5
        sd = sum((b - md) ** 2 for b in d) ** .5
        ss = sum((a - b) ** 2 for a, b in zip(f, d))
        st = sum((b - md) ** 2 for b in d)
        print(f"   {gauge:11s}: corr={cov/(sf*sd):.7f}  R2={1-ss/st:.7f}  "
              f"RMS-Residuum={(ss/N)**.5:.3e}")

    print("\n== Gradient: O(h)-Skalierung des Residuums (20 Komponenten, kanonisch) ==")
    base = logm(lam, w, E, "canonical")
    idx = list(range(0, N, 10))
    for hexp in (4, 5, 6):
        hh = mpf(10) ** -hexp; acc = mpf(0)
        for j in idx:
            w2 = list(w); w2[j] = w[j] * mp.e ** hh
            acc += ((logm(lam, w2, E, "canonical") - base) / hh - F["canonical"][j]) ** 2
        print(f"   h=1e-{hexp}: RMS-Residuum {float(mp.sqrt(acc/len(idx))):.3e}")

    print("\n== Hesse: Formel vs. 4-Punkt-Zentraldifferenz (h=1e-6, kanonisch) ==")
    Pm = np.array([[float(p[i][j]) for j in range(N)] for i in range(N)])
    Qm = np.array([[float(q[i][j]) for j in range(N)] for i in range(N)])
    wv = np.array([float(v) for v in w]); piv = np.array([float(v) for v in pi])
    wl = wv * np.array([float(v) for v in lam])

    def Hlog(Pt, n, weights):
        K = Pt[:n + 1].T @ Pt[:n + 1]
        lev = weights * np.diag(K)
        return np.diag(lev) - np.outer(weights, weights) * K ** 2

    Hcan = (Hlog(Pm, 0, wv) - Hlog(Pm, E - 1, wv) - Hlog(Pm, E, wv)
            + 2 * Hlog(Qm, E - 1, wl)) - (np.diag(piv) - np.outer(piv, piv))
    rng = np.random.default_rng(11)
    dirs = [d / np.linalg.norm(d) for d in (rng.standard_normal(N) for _ in range(6))]
    hH = mpf(10) ** -6
    devs = []

    def Fev(vec):
        w2 = [w[j] * mp.e ** mpf(float(vec[j])) for j in range(N)]
        return logm(lam, w2, E, "canonical")

    for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (3, 4), (3, 5)]:
        u, v = dirs[a], dirs[b]
        hu = [hH * float(x) for x in u]; hv = [hH * float(x) for x in v]
        meas = float((Fev([hu[j] + hv[j] for j in range(N)])
                      - Fev([hu[j] - hv[j] for j in range(N)])
                      - Fev([-hu[j] + hv[j] for j in range(N)])
                      + Fev([-hu[j] - hv[j] for j in range(N)])) / (4 * hH ** 2))
        form = float(u @ Hcan @ v)
        devs.append(abs(form - meas) / max(abs(meas), 1e-30))
        print(f"   ({a},{b}): Formel {form:+.9e}  gemessen {meas:+.9e}  rel {devs[-1]:.3e}")
    print(f"\n   max. rel. Abweichung: {max(devs):.3e}")
    print(f"\nLaufzeit {time.time()-t:.0f}s")


if __name__ == "__main__":
    main()
