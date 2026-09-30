#!/usr/bin/env python3
"""z3_exact_checks.py -- Main-Pruefung Zyklus 3 (R108), exakt in Q (sympy Rational).
(1) Reviewer N1: Knoten (1,2,4), gleiche Gewichte, unverschobene Familie: Omega_1 - Omega_0 hat Rang 2 (nicht 1),
    Eintraege wie im Review (Nenner 1764), Zeilensummen null.
(2) Reviewer C1: Omega_n - Omega_{n-1} = diag(q) - 2 D_u P_{n-1} D_u - q q^T  (q = u o u, P_n = P_{n-1} + u u^T),
    und |x^T (Omega_n - Omega_{n-1}) x| <= sum q x^2 - (sum q x)^2, an N=6 (Knoten (j+1)/7, rationale Gewichte),
    beide Familien, n = 1..5, 200 rationale Zufallsvektoren x je Fall.
Omega_n = diag(l) - P o P, P = diag(sqrt w) V (V^T W V)^{-1} V^T diag(sqrt w); die Wurzeln kuerzen sich in P o P und l:
    (P o P)_{jk} = w_j w_k K_jk^2, l_j = w_j K_jj -- daher exakt rational.
"""
import random
from sympy import Rational as R, Matrix, zeros, eye, diag
def kern(lam,w,n):
    V=Matrix([[lam[j]**i for i in range(n+1)] for j in range(len(lam))]); W=diag(*w)
    return V*(V.T*W*V).inv()*V.T
def omega(lam,w,n):
    K=kern(lam,w,n); N=len(lam)
    return Matrix(N,N,lambda j,k:(w[j]*K[j,j] if j==k else 0)-w[j]*w[k]*K[j,k]**2)
# (1)
lam=[R(1),R(2),R(4)]; w=[R(1)]*3
D=omega(lam,w,1)-omega(lam,w,0)
print("(1) 1764*(Omega_1-Omega_0) =",(1764*D).tolist())
print("    Zeilensummen:",[sum(D.row(i)) for i in range(3)],"  Rang:",D.rank(),"  2x2-Minor:",D[:2,:2].det())
# (2)
random.seed(1)
N=6; lam=[R(j+1,7) for j in range(N)]; w0=[R(3,5),R(7,4),R(2,9),R(5,3),R(1,2),R(4,7)]
worst_id=0; worst_bd=None; nchk=0
for fam in (0,1):
    w=[w0[j]*(lam[j] if fam else 1) for j in range(N)]
    for n in range(1,N):
        Kn,Km=kern(lam,w,n),kern(lam,w,n-1)
        Dn=Matrix(N,N,lambda j,k:w[j]*w[k]*(Kn[j,k]-Km[j,k]))       # = sqrt-frei: (u u^T) o (sqrt w sqrt w^T)... s.u.
        # u u^T = diag(sqrt w)(K_n - K_{n-1})diag(sqrt w); q_j = w_j (K_n-K_{n-1})_jj; D_u P_{n-1} D_u -> w_j w_k (K_n-K_{n-1})_jk (K_{n-1})_jk
        q=[w[j]*(Kn[j,j]-Km[j,j]) for j in range(N)]
        rhs=Matrix(N,N,lambda j,k:(q[j] if j==k else 0)-2*w[j]*w[k]*(Kn[j,k]-Km[j,k])*Km[j,k]-q[j]*q[k])
        lhs=omega(lam,w,n)-omega(lam,w,n-1)
        worst_id=max(worst_id,max(abs(x) for x in (lhs-rhs)))
        for _ in range(200):
            x=[R(random.randint(-9,9),random.randint(1,5)) for _ in range(N)]
            X=Matrix(x); qf=(X.T*lhs*X)[0]; var=sum(q[j]*x[j]**2 for j in range(N))-sum(q[j]*x[j] for j in range(N))**2
            slack=var-abs(qf); worst_bd=slack if worst_bd is None else min(worst_bd,slack); nchk+=1
print(f"(2) Update-Identitaet: max|lhs-rhs| = {worst_id}  (beide Familien, n=1..5)")
print(f"    Schranke |x^T dOmega x| <= Var_q(x): {nchk} Pruefungen, minimaler Abstand = {float(worst_bd):.3e} (>= 0 verlangt)")
# Negativprobe: Faktor 2 -> 1 im Kreuzterm muss die Identitaet brechen
lhs=omega(lam,w0,2)-omega(lam,w0,1); Kn,Km=kern(lam,w0,2),kern(lam,w0,1); q=[w0[j]*(Kn[j,j]-Km[j,j]) for j in range(N)]
bad=Matrix(N,N,lambda j,k:(q[j] if j==k else 0)-1*w0[j]*w0[k]*(Kn[j,k]-Km[j,k])*Km[j,k]-q[j]*q[k])
print("    Negativprobe (Faktor 2 -> 1): max|lhs-bad| =", float(max(abs(x) for x in (lhs-bad))), "(muss != 0)")
