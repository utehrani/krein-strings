#!/usr/bin/env python3
"""xi_prime_bias_R17.py -- Referenzimplementierung des Ankers xi_prime_window_bias (6.4 +- 1.6 %).

Rekonstruiert R108 aus dem R17-Originalcode (Transkript 2026-08-14, Werkzeugaufruf vom 28.07.):
  Fenster III (Paper) = intern W2: Ordinaten #1001-#1500, N = 500, gamma_max = gamma_1500.
  Zweites Spektrum mit GLEICHEN Gewichten (Lemma 4.1(ii) des Krein-Papers): mu_j = Nullstellen von
      W_N(z) = sum_j 1/(lambda_j - z),  lambda_j = (gamma_j/gamma_max)^2,  eine je Luecke (lambda_j, lambda_{j+1});
  in Ordinaten: t_j = gamma_max * sqrt(mu_j)  (positive stationaere Punkte von P_N(t) = prod (1 - t^2/gamma_j^2)).
  Stationaere Punkte der vollendeten Zeta-Funktion: tau_j = Nullstelle von
      Xi'/Xi(t) = -Im[ xi'/xi(1/2 + i t) ],  xi'/xi(s) = 1/s + 1/(s-1) - log(pi)/2 + psi(s/2)/2 + zeta'/zeta(s),
  durch Bisektion in (gamma_j, gamma_{j+1}) (Start 15 % vom Rand, Toleranz 1e-7).
  Luecken: Fensterindizes j = 199..218 (0-basiert), d.h. zwischen den Nullstellen #1200/#1201 ... #1219/#1220.
  Abweichung je Luecke:  d_j = (tau_j - t_j) / (gamma_{j+1} - gamma_j)   (Anteil der lokalen Luecke).
  Berichtet: Mittelwert und Standardabweichung (numpy std, ddof = 0) der 20 d_j.
Unterschied zum Original: mu_j dort aus den Eigenwerten von J^(1) (RKPW, Datei mu1_W2.npy); hier direkt als
Nullstellen von W_N (mathematisch identisch nach Lemma 4.1; numerisch in mpmath, dps 40).
Aufruf: python3 xi_prime_bias_R17.py <zeros_cache.json mit >= 1500 Eintraegen>
"""
import json, sys
import numpy as np
from mpmath import mp, mpf, pi, digamma, zeta, log as mlog

zc = json.load(open(sys.argv[1]))
N, i0 = 500, 1000
assert len(zc) >= i0 + N
mp.dps = 40
gam_mp = [mpf(zc[i0 + i]) for i in range(N)]
gmax = gam_mp[-1]
lam = [(g / gmax) ** 2 for g in gam_mp]

def W(z):
    return mp.fsum(1 / (l - z) for l in lam)

def mu_in_gap(j):
    a, b = lam[j], lam[j + 1]; h = (b - a) * mpf(10) ** -12
    lo, hi = a + h, b - h                       # W -> -inf rechts von a, +inf links von b (Lemma 4.1(i))
    for _ in range(200):
        m = (lo + hi) / 2
        if W(m) < 0: lo = m
        else: hi = m
    return (lo + hi) / 2

mp.dps = 25
def xiprime_over_xi(t):
    s = mpf("0.5") + 1j * mpf(t)
    v = 1 / s + 1 / (s - 1) - mlog(pi) / 2 + digamma(s / 2) / 2 + zeta(s, derivative=1) / zeta(s)
    return float(-v.imag)

gam = np.array([float(g) for g in gam_mp])
d = []
for j in range(199, 219):
    mp.dps = 40; t_j = float(gmax * mp.sqrt(mu_in_gap(j))); mp.dps = 25
    a, b = gam[j], gam[j + 1]
    ta, tb = a + 0.15 * (b - a), b - 0.15 * (b - a)
    fa, fb = xiprime_over_xi(ta), xiprime_over_xi(tb)
    while fa * fb > 0 and tb - ta > 1e-6:
        ta = a + 0.5 * (ta - a); tb = b - 0.5 * (b - tb)
        fa, fb = xiprime_over_xi(ta), xiprime_over_xi(tb)
    for _ in range(60):
        tm = 0.5 * (ta + tb); fm = xiprime_over_xi(tm)
        if fa * fm <= 0: tb, fb = tm, fm
        else: ta, fa = tm, fm
        if tb - ta < 1e-7: break
    tau_j = 0.5 * (ta + tb)
    assert a < t_j < b and a < tau_j < b
    d.append((tau_j - t_j) / (b - a))
d = np.array(d)
print(f"Fenster III (#1001-#1500), 20 Luecken j = 199..218 (Nullstellen #1200/#1201 .. #1219/#1220):")
print(f"  d_j = (tau_j - t_j)/(gamma_(j+1) - gamma_j):  mean {d.mean():+.4f}  std(ddof=0) {d.std():.4f}  "
      f"min {d.min():+.4f}  max {d.max():+.4f}")
print(f"  Anker: 6.4 +- 1.6 % der lokalen Luecke (R17)")
