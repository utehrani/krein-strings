#!/usr/bin/env python3
"""Runde 4: Krein-Stieltjes-Saite der Nullstellen.
Mass nu = sum w_i delta(lambda_i) auf (0,1], lambda_i = (gamma_i/gamma_N)^2.
Kern-Identitaet: Die RKPW-Jacobi-Matrix J des Masses IST (bis auf Vorzeichen
der Nebendiagonale) die symmetrisierte Saitenmatrix
    T = D_m^{-1/2} L(1/l) D_m^{-1/2},   L = Pfad-Laplacian, rechtes Ende fest.
Daraus (l_k, m_k) rekursiv:
    d_0 = 1/(l_0 m_1);  |o_k| = 1/(l_k sqrt(m_{k+1} m_{k+2}));
    d_k = (1/l_{k-1} + 1/l_k)/m_{k+1};  Skala: sum m_k = beta_0.
Das ist das stueckweise konstante H(x)-Profil des kanonischen Systems."""
import json
import numpy as np
from mpmath import mp, mpf
from chain_lab import rkpw

def jacobi_to_string(al, be):
    """(alpha_k, beta_k) -> (lengths l_0..l_{N-1}, masses m_1..m_N), Skala sum m = beta0."""
    N = len(al)
    d = [mpf(v) for v in al]
    o = [mp.sqrt(be[k]) for k in range(1, N)]
    m = [mpf(1)]                       # m_1 := 1 (Skala spaeter)
    l = [1 / (d[0] * m[0])]            # d_0 = 1/(l_0 m_1)
    for k in range(N - 1):
        m.append(1 / (l[k] ** 2 * o[k] ** 2 * m[k]))          # aus |o_k|
        if k < N - 2:
            denom = d[k + 1] * m[k + 1] - 1 / l[k]            # aus d_{k+1}
            assert denom > 0, f"keine Stieltjes-Saite (l_{k+1})"
            l.append(1 / denom)
    denom = d[N - 1] * m[N - 1] - 1 / l[N - 2]                # letzte Diagonale -> Wandkante
    assert denom > 0, "keine Stieltjes-Saite (Randkante)"
    l.append(1 / denom)
    c = be[0] / mp.fsum(m)             # Skalenfix: Gesamtmasse = beta_0
    m = [v * c for v in m]
    l = [v / c for v in l]             # (l,m) -> (l/c, c*m) laesst T invariant
    return l, m

def string_matrix(l, m):
    """Symmetrisierte Saitenmatrix (rechtes Ende fest, linkes frei)."""
    n = len(m)
    # Aufbau exakt spiegelbildlich zur Extraktion:
    T = mp.zeros(n)
    T[0, 0] = 1 / (l[0] * m[0])
    for k in range(n - 1):
        T[k, k + 1] = T[k + 1, k] = -1 / (l[k] * mp.sqrt(m[k] * m[k + 1]))
        T[k + 1, k + 1] = (1 / l[k] + 1 / l[k + 1]) / m[k + 1]
    return T

def measure_to_string(lam, w, dps=80):
    mp.dps = dps
    al, be = rkpw([mpf(v) for v in lam], [mpf(v) for v in w])
    l, m = jacobi_to_string(al, be)
    return l, m, al, be

def selftest():
    print("== Saiten-Selbsttest ==")
    mp.dps = 60
    # (1) Roundtrip Implementierung: (l,m) -> T -> muss J(al,be) reproduzieren
    rng = np.random.default_rng(5)
    lam = sorted(mpf(v) for v in rng.uniform(0.05, 1.0, 7))
    wv = [mpf(v) for v in rng.uniform(0.2, 1.0, 7)]
    al, be = rkpw(lam, wv)
    l, m = jacobi_to_string(al, be)
    T = string_matrix(l, m)
    errJ = mpf(0)
    for i in range(7):
        errJ = max(errJ, abs(T[i, i] - al[i]))
        if i < 6:
            errJ = max(errJ, abs(abs(T[i, i + 1]) - mp.sqrt(be[i + 1])))
    print(f"  |T - J|_max = {mp.nstr(errJ, 3)}")
    # (2) Unabhaengiger Roundtrip: Saite vorgeben -> Spektrum/Gewichte -> zurueck
    l0 = [mpf(v) for v in rng.uniform(0.3, 1.5, 6)]
    m0 = [mpf(v) for v in rng.uniform(0.3, 1.5, 6)]
    T0 = string_matrix(l0, m0)
    E, V = mp.eigsy(T0)
    lam2 = [E[i] for i in range(6)]
    tot = mp.fsum(m0)
    w2 = [tot * V[0, i] ** 2 for i in range(6)]   # Spektralmass bzgl e1, Masse-normiert
    l2, m2, *_ = measure_to_string(lam2, w2, dps=60)
    err = max(max(abs(a - b) for a, b in zip(l0, l2)),
              max(abs(a - b) for a, b in zip(m0, m2)))
    print(f"  Saite -> Spektrum -> Saite: max diff = {mp.nstr(err, 3)}")
    # (3) Praezisionsdoppellauf auf echtem Mass (N=100, gamma^2)
    zc = json.load(open("zeros_cache.json"))
    g = [mpf(v) for v in zc[:100]]
    lam3 = [(x / g[-1]) ** 2 for x in g]
    w3 = [mpf(1) / 100] * 100
    outs = []
    for dps in (50, 110):
        l3, m3, *_ = measure_to_string(lam3, w3, dps=dps)
        outs.append([mp.log(v) for v in m3])
    mp.dps = 110
    dd = max(abs(mpf(mp.nstr(a, 30)) - b) for a, b in zip(outs[0], outs[1]))
    print(f"  dps 50 vs 110 (N=100, log m): max diff = {mp.nstr(dd, 3)}")

if __name__ == "__main__":
    selftest()
