#!/usr/bin/env python3
"""Was dominiert die Hesse-Abweichung 5.860e-14 -- Diskretisierung oder float64?

satz1_benchmark.py wertet die FORMEL-Hesse in numpy float64 aus (Pm, Qm, wv,
piv), die GEMESSENE Seite dagegen voll in mpmath (dps 120). Wenn der Rest von
der float64-Formelseite kommt, muss er sinken, sobald man die Formel ebenfalls
in mpmath baut -- bei gleichem h, gleichen Richtungen, gleicher Messseite.
"""
import numpy as np
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from mpmath import mp, mpf
import satz1_benchmark as B

mp.dps = B.DPS
N, E = B.N, B.E
lam, w = B.setup()
L0, L1, p, q = B.leverages(lam, w)
s0 = mp.fsum(w)
pi = [w[j] / s0 for j in range(N)]


def Hlog_mp(P, n, weights):
    K = [[mp.fsum([P[i][a] * P[i][b] for i in range(n + 1)]) for b in range(N)]
         for a in range(N)]
    lev = [weights[a] * K[a][a] for a in range(N)]
    return [[(lev[a] if a == b else mpf(0)) - weights[a] * weights[b] * K[a][b] ** 2
             for b in range(N)] for a in range(N)]


wl = [w[j] * lam[j] for j in range(N)]
A = Hlog_mp(p, 0, w)
Bm = Hlog_mp(p, E - 1, w)
C = Hlog_mp(p, E, w)
D = Hlog_mp(q, E - 1, wl)
Hcan_mp = [[A[a][b] - Bm[a][b] - C[a][b] + 2 * D[a][b]
            - ((pi[a] if a == b else mpf(0)) - pi[a] * pi[b]) for b in range(N)]
           for a in range(N)]

Pm = np.array([[float(p[i][j]) for j in range(N)] for i in range(N)])
Qm = np.array([[float(q[i][j]) for j in range(N)] for i in range(N)])
wv = np.array([float(v) for v in w])
piv = np.array([float(v) for v in pi])
wlf = wv * np.array([float(v) for v in lam])


def Hlog_f(Pt, n, weights):
    K = Pt[:n + 1].T @ Pt[:n + 1]
    lev = weights * np.diag(K)
    return np.diag(lev) - np.outer(weights, weights) * K ** 2


Hcan_f = (Hlog_f(Pm, 0, wv) - Hlog_f(Pm, E - 1, wv) - Hlog_f(Pm, E, wv)
          + 2 * Hlog_f(Qm, E - 1, wlf)) - (np.diag(piv) - np.outer(piv, piv))

rng = np.random.default_rng(11)
dirs = [d / np.linalg.norm(d) for d in (rng.standard_normal(N) for _ in range(6))]
hH = mpf(10) ** -6


def Fev(vec):
    return B.logm(lam, [w[j] * mp.e ** mpf(float(vec[j])) for j in range(N)],
                  E, "canonical")


print("  pair      rel(formula float64)   rel(formula mpmath)")
df, dm = [], []
for (a, b) in [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2), (3, 4), (3, 5)]:
    u, v = dirs[a], dirs[b]
    hu = [hH * float(x) for x in u]
    hv = [hH * float(x) for x in v]
    meas = (Fev([hu[j] + hv[j] for j in range(N)])
            - Fev([hu[j] - hv[j] for j in range(N)])
            - Fev([-hu[j] + hv[j] for j in range(N)])
            + Fev([-hu[j] - hv[j] for j in range(N)])) / (4 * hH ** 2)
    f64 = mpf(float(u @ Hcan_f @ v))
    fmp = mp.fsum([mpf(float(u[i]))
                   * mp.fsum([Hcan_mp[i][j] * mpf(float(v[j])) for j in range(N)])
                   for i in range(N)])
    rf = abs(f64 - meas) / abs(meas)
    rm = abs(fmp - meas) / abs(meas)
    df.append(rf)
    dm.append(rm)
    print(f"  ({a},{b})   {mp.nstr(rf, 4):>18s}   {mp.nstr(rm, 4):>18s}")
print(f"\n  max rel, Formel in float64 : {mp.nstr(max(df), 4)}   (Paper: 5.860e-14)")
print(f"  max rel, Formel in mpmath  : {mp.nstr(max(dm), 4)}")
