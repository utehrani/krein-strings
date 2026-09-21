#!/usr/bin/env python3
"""Schritt A exakt: (R1),(R2) fuer die string_lab-Konvention, alles in Q.
(b') Kontraktion S-Bruch->J-Bruch  (c') Rekursions-Invariante  (e') End-to-End."""
from fractions import Fraction as Fr
import random

M = 13  # Reihenordnung

def series_inv(a):
    """1/(a0 + a1 z + ...) mod z^M, a0 != 0."""
    b = [Fr(1)/a[0]] + [Fr(0)]*(M-1)
    for n in range(1, M):
        b[n] = -sum(a[k]*b[n-k] for k in range(1, min(n, len(a)-1)+1))/a[0]
    return b

def series_mul(a, b):
    return [sum(a[k]*b[n-k] for k in range(0, n+1) if k < len(a) and n-k < len(b)) for n in range(M)]

def sbruch_series(zetas, s0):
    """s0/(1 - z1 z/(1 - z2 z/(1-...))) als Reihe mod z^M."""
    cf = [Fr(1)] + [Fr(0)]*(M-1)
    for zk in reversed(zetas):
        t = [Fr(1)] + [-zk*c for c in cf[:M-1]]     # 1 - zk*z*cf
        cf = series_inv(t)
    return [s0*c for c in cf]

def jbruch_series(al, be, s0):
    """s0/(1 - a0 z - b1 z^2/(1 - a1 z - b2 z^2/(...)))"""
    tail = [Fr(0)]*M
    for k in range(len(be), 0, -1):
        den = [Fr(1), -al[k]] + [Fr(0)]*(M-2)
        den = [den[i] - tail[i] for i in range(M)]
        inv = series_inv(den)
        tail = [Fr(0), Fr(0)] + [be[k-1]*c for c in inv[:M-2]]
    den = [Fr(1), -al[0]] + [Fr(0)]*(M-2)
    den = [den[i] - tail[i] for i in range(M)]
    return [s0*c for c in series_inv(den)]

rng = random.Random(7)
def rq(): return Fr(rng.randint(1, 40), rng.randint(1, 40))

# ---------- (b') Kontraktionsformeln, 3 Zufallsbelegungen ----------
okb = True
for trial in range(3):
    zt = [rq() for _ in range(M)]          # zeta_1..zeta_M > 0
    s0 = rq()
    Rj = (M-1)//2
    al = [zt[0]] + [zt[2*k-1] + zt[2*k] for k in range(1, Rj)]
    be = [zt[2*k-2]*zt[2*k-1] for k in range(1, Rj)]
    Fs = sbruch_series(zt, s0); Fj = jbruch_series(al, be, s0)
    okb &= all(Fs[n] == Fj[n] for n in range(2*Rj-1))
print("(b') Kontraktion alpha0=z1, alpha_k=z2k+z2k+1, beta_k=z2k-1*z2k:", "PASS" if okb else "FAIL")

# ---------- (c') string_lab-Rekursion auf zeta-Ebene ----------
okc = True
for trial in range(3):
    Rr = 8
    zt = [rq() for _ in range(2*Rr+2)]     # zeta_1..zeta_{2Rr+2}
    A = [zt[0]] + [zt[2*k-1] + zt[2*k] for k in range(1, Rr+1)]
    B = [zt[2*k-2]*zt[2*k-1] for k in range(1, Rr+1)]     # beta_k
    m = [Fr(1)]; l = [1/(A[0]*m[0])]
    for k in range(Rr):
        m.append(1/(l[k]**2 * B[k] * m[k]))
        if k+1 <= Rr-1:
            l.append(1/(A[k+1]*m[k+1] - 1/l[k]))
    for r in range(1, Rr):                 # Invariante (Saitenindizes, m[r-1]=m_r)
        okc &= (1/(l[r-1]*m[r-1]) == zt[2*r-2])           # 1/(l_{r-1}m_r) = zeta_{2r-1}
        okc &= (1/(l[r-1]*m[r])   == zt[2*r-1])           # 1/(l_{r-1}m_{r+1}) = zeta_{2r}
    for r in range(1, Rr):
        okc &= (m[r]/m[r-1] == zt[2*r-2]/zt[2*r-1])       # (R1)
    for r in range(1, Rr-1):
        okc &= (l[r]/l[r-1] == zt[2*r-1]/zt[2*r])         # (R2)
print("(c') Invariante + (R1) + (R2) aus der Code-Rekursion, r<=8:", "PASS" if okc else "FAIL")

# ---------- (e') End-to-End: Mass -> Momente -> {Hankel | RKPW->Saite} ----------
def rkpw(nodes, weights):
    Mn = len(nodes)
    p0 = list(nodes); p1 = [Fr(0)]*Mn; p1[0] = weights[0]
    for j in range(1, Mn):
        pn = weights[j]; gam, sig, t = Fr(1), Fr(0), Fr(0); xlam = nodes[j]
        for k in range(j+1):
            rho = p1[k] + pn; tmp = gam*rho; tsig = sig
            if rho == 0: gam, sig = Fr(1), Fr(0)
            else: gam = p1[k]/rho; sig = pn/rho
            tk = sig*(p0[k]-xlam) - gam*t
            p0[k] = p0[k] - (tk - t); t = tk
            pn = tsig*p1[k] if sig == 0 else t*t/sig
            p1[k] = tmp
    return p0, p1

oke = True
for trial in range(2):
    N = 7
    lam = sorted({Fr(rng.randint(1, 200), rng.randint(1, 9)) for _ in range(30)})[:N]
    w = [rq() for _ in range(N)]
    s = [sum(w[j]*lam[j]**k for j in range(N)) for k in range(2*N)]
    # zeta via S-Bruch-Extraktion aus der Momentenreihe (exakt)
    zt = []
    cur = [c/s[0] for c in s]                       # normierte Reihe, cur[0]=1
    for k in range(1, 2*N-1):
        g = series_inv(cur)                         # 1/cur = 1 - z_k z * next
        zk = -g[1]
        if zk == 0: break
        zt.append(zk)
        nxt = [-g[i+1]/zk for i in range(M-1)] ; nxt = [Fr(1)] + [ -g[i]/zk for i in range(2, M)]
        nxt = [Fr(1)] + [-g[i]/zk for i in range(2, M)]
        cur = nxt + [Fr(0)]*(M-len(nxt))
    # Hankel-Deltas
    import itertools
    def det(Mx):
        n = len(Mx)
        if n == 0: return Fr(1)
        # Bareiss exakt
        A = [row[:] for row in Mx]; prev = Fr(1)
        for i in range(n-1):
            for j in range(i+1, n):
                for k in range(i+1, n):
                    A[j][k] = (A[j][k]*A[i][i] - A[j][i]*A[i][k])/prev
            prev = A[i][i]
        return A[n-1][n-1]
    D  = [det([[s[i+j] for j in range(n+1)] for i in range(n+1)]) for n in range(N)]
    Dp = [det([[s[i+j+1] for j in range(n+1)] for i in range(n+1)]) for n in range(N)]
    Dm1 = Fr(1)
    # Lemma-0-Formeln: zeta_{2r} = D_r Dp_{r-2}/(D_{r-1} Dp_{r-1}) [Dp_{-1}=1], zeta_{2r+1} = D_{r-1} Dp_r/(D_r Dp_{r-1})
    okz = True
    for r in range(0, N-1):
        z_odd = (D[r-1] if r>=1 else Dm1)*Dp[r]/(D[r]*(Dp[r-1] if r>=1 else Dm1))
        okz &= (zt[2*r] == z_odd) if 2*r < len(zt) else True
        if r >= 1:
            z_even = D[r]*(Dp[r-2] if r>=2 else Dm1)/(D[r-1]*Dp[r-1])
            okz &= (zt[2*r-1] == z_even) if 2*r-1 < len(zt) else True
    # Kette + Saite exakt
    al, be = rkpw(lam, w)
    A2 = al; B2 = be[1:]
    m = [Fr(1)]; l = [1/(A2[0]*m[0])]
    for k in range(N-1):
        m.append(1/(l[k]**2 * B2[k] * m[k]))
        if k < N-2:
            l.append(1/(A2[k+1]*m[k+1] - 1/l[k]))
    okr = all(m[r]/m[r-1] == zt[2*r-2]/zt[2*r-1] for r in range(1, N-1))
    okr &= all(l[r]/l[r-1] == zt[2*r-1]/zt[2*r] for r in range(1, N-2))
    # (M_r),(L_r) direkt gegen Hankel
    okml = True
    for r in range(1, N-1):
        Mr = D[0]*(Dp[r-1])**2/(D[r-1]*D[r])
        okml &= (m[r]/m[0] == Mr)
    for r in range(1, N-2):
        Lr = D[r]**2*Dp[0]/(D[0]**2*Dp[r-1]*Dp[r])
        okml &= (l[r]/l[0] == Lr)
    oke &= okz and okr and okml
print("(e') End-to-End Mass->{S-Bruch|Hankel|RKPW->Saite}: zeta-Formeln, (R1),(R2), (M_r),(L_r):", "PASS" if oke else "FAIL")
