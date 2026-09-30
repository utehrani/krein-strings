#!/usr/bin/env python3
"""theta_ref_R17.py -- Referenzimplementierung der theta-Observable (PREREG_W4 P4).

DEFINITION (R17-Originalcode, aus dem Transkript 2026-08-14 rekonstruiert;
reproduziert den Anker theta_logit_corr = -0.77 auf W2, Main R74):
  lam_j = (gamma_j / gamma_last)^2                 (Fenster, N Atome, 45-Stellen-Ordinaten)
  w_j   = 1/|zeta'(rho_j)|^2, normiert            (Gewichte)
  (alpha, beta) = RKPW(lam, w) bei dps 50          (Jacobi-Daten)
  mu_j  = Eigenwerte von J^(1) (erste Zeile/Spalte gestrichen), j = 0..N-2;
          Interlacing lam_j < mu_j < lam_{j+1} wird geprueft.
  theta_j = (mu_j - lam_j) / (lam_{j+1} - lam_j)  in (0,1)
  Statistik: corr( bc(logit theta_j), bc(dlog w_j) ),  dlog w_j = log(w_{j+1}/w_j),
             bc = Blockzentrierung mit BS = 25 ueber ALLE Bloecke (auch den letzten,
             unvollstaendigen), GANZES Fenster (N-1 Luecken).
  Hinweis: Der R17-Originalcode zentrierte nur die ersten len//BS*BS Werte
  (Eigenheit); Original -0.7709, vollstaendige Zentrierung -0.7734. PREREG_W4
  fixiert die VOLLSTAENDIGE Zentrierung. Eigenwerte: float64 (eigh_tridiagonal)
  und mpmath (dps 50, Sturm-Bisektion) stimmen auf 6e-12 relativ ueberein (R74).

Aufruf:  python3 theta_ref_R17.py <zeros_cache.json> <zprime_cache.json> <i0> [N]
         i0 = 0-basierter Startindex (W2: 1000), N = 500
Wächter: der hoechste gelesene Index wird ausgegeben; der Aufrufer prueft ihn
         gegen die geltende Grenze (W4-PREP: 1525; W4-Sprint: 2055).
"""
import json, sys
import numpy as np
from scipy.linalg import eigh_tridiagonal
from mpmath import mp, mpf
from chain_lab import rkpw

BS = 25


def bc(x, bs=BS):
    o = x.copy()
    for b0 in range(0, len(x), bs):
        o[b0:b0 + bs] -= x[b0:b0 + bs].mean()
    return o


def theta_stats(zc, zp, i0, N):
    mp.dps = 50
    lam = [(mpf(zc[i0 + i]) / mpf(zc[i0 + N - 1])) ** 2 for i in range(N)]
    lamf = np.array([float(v) for v in lam])
    wz = 1.0 / np.array([float(v) for v in zp[i0:i0 + N]]) ** 2
    wz /= wz.sum()
    al, be = rkpw(lam, [mpf(float(v)) for v in wz])
    a = np.array([float(v) for v in al])
    b = np.sqrt(np.array([float(v) for v in be[1:]]))
    mu = eigh_tridiagonal(a[1:], b[1:], eigvals_only=True)          # J^(1)
    assert np.all((mu > lamf[:-1]) & (mu < lamf[1:])), "Interlacing verletzt"
    th = (mu - lamf[:-1]) / (lamf[1:] - lamf[:-1])
    lt = np.log(th / (1 - th))
    dlogw = np.diff(np.log(wz))
    corr = np.corrcoef(bc(lt), bc(dlogw))[0, 1]
    return dict(corr_logit_theta_dlogw=float(corr), std_theta=float(th.std()),
                mean_theta=float(th.mean()), n_gaps=int(N - 1),
                max_index_read_1based=int(i0 + N))


if __name__ == "__main__":
    zc = json.load(open(sys.argv[1])); zp = json.load(open(sys.argv[2]))
    i0 = int(sys.argv[3]); N = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    r = theta_stats(zc, zp, i0, N)
    print(f"theta (i0={i0}, N={N}): corr(bc logit theta, bc dlog w) = {r['corr_logit_theta_dlogw']:+.4f}  "
          f"std theta = {r['std_theta']:.4f}  | hoechster gelesener Index #{r['max_index_read_1based']}")
    print("Anker W2 (i0=1000): -0.77")
