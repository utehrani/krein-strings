#!/usr/bin/env python3
"""satz1_check7.py -- H1 (Zyklus 3): exakte Pruefung der Signatur-Relation.

Behauptung v0.2 (falsch):   J = M^{-1/2} K M^{-1/2}
Korrektur (Reviewer/Main):  M^{-1/2} K M^{-1/2} = S J S,  S = diag((-1)^r)
und: W(z) = e0^T (K - zM)^{-1} e0 ist davon unberuehrt (S e0 = e0).
Zusaetzlich (Main Pkt. 5): Spektralmass von J bei e0 ist nu/s0
(p_0 = s_0^{-1/2}).  Alles exakt in Q, N = 4, m_0 frei symbolisch.
"""
from sympy import Rational, Matrix, symbols, simplify, sqrt, diag, zeros, eye, together

N = 4
LAM = [Rational(1,5), Rational(1,2), Rational(4,3), Rational(5,2)]
W   = [Rational(2,7), Rational(3,5), Rational(1,4), Rational(5,9)]
m0, z = symbols('m0 z', positive=True)

def ip(f, g): return sum(W[j]*f[j]*g[j] for j in range(N))
# exakte Jacobi-Daten (Gram-Schmidt) + orthonormale Polynome an den Knoten
al, be = [], [sum(W)]
pp = [Rational(0)]*N; pc = [Rational(1)]*N; P = []
for k in range(N):
    a = ip([LAM[j]*pc[j] for j in range(N)], pc)/ip(pc, pc); al.append(a)
    P.append([pc[j]/sqrt(ip(pc, pc)) for j in range(N)])
    if k < N-1:
        pn = [(LAM[j]-a)*pc[j] - (ip(pc,pc)/ip(pp,pp))*pp[j] if k > 0
              else (LAM[j]-a)*pc[j] for j in range(N)]
        be.append(ip(pn,pn)/ip(pc,pc)); pp, pc = pc, pn

J = zeros(N, N)
for r in range(N):
    J[r, r] = al[r]
    if r > 0: J[r-1, r] = J[r, r-1] = sqrt(be[r])

# Saite aus (D1)-(D3), m_0 symbolisch frei
m = [m0]; l = [1/(al[0]*m0)]
for r in range(1, N):
    m.append(1/(l[r-1]**2*be[r]*m[r-1]))
    l.append(1/(al[r]*m[r] - 1/l[r-1]))
M = diag(*m)
K = zeros(N, N)
K[0, 0] = 1/l[0]
for r in range(1, N):
    K[r, r] = 1/l[r-1] + 1/l[r]
    K[r-1, r] = K[r, r-1] = -1/l[r-1]
Mh = diag(*[1/sqrt(v) for v in m])
S = diag(*[(-1)**r for r in range(N)])

A = (Mh*K*Mh).applyfunc(simplify)
print("== H1: Signatur-Relation, N=4, m_0 frei ==")
d1 = (A - J).applyfunc(simplify); d2 = (A - S*J*S).applyfunc(simplify)
print("  M^-1/2 K M^-1/2 - J      == 0 ?", d1 == zeros(N,N), " (Nebendiag. z.B.", d1[0,1], ")")
print("  M^-1/2 K M^-1/2 - S J S  == 0 ?", d2 == zeros(N,N))
print("  Diagonale stimmt in beiden:", all(simplify(A[r,r]-J[r,r]) == 0 for r in range(N)))

# Weyl-Funktion, z symbolisch
e0 = Matrix([1]+[0]*(N-1))
Wz = simplify((e0.T*(K - z*M).inv()*e0)[0,0])
target = sum(W[j]/(LAM[j]-z) for j in range(N))
print("\n== Prop. 2.5: W(z) = 1/(m0 s0) * sum w_j/(lam_j - z), z symbolisch ==")
print("  Differenz:", simplify(together(Wz - target/(m0*sum(W)))))
print("  kanonisch (m0 = 1/s0):", simplify(together(Wz.subs(m0, 1/sum(W)) - target)))

# Punkt 5: Spektralmass von J bei e0
print("\n== Pkt. 5: Spektralmass von J bei e_0 ==")
p0 = P[0][0]
print("  p_0 =", p0, "= s_0^{-1/2} ?", simplify(p0 - 1/sqrt(sum(W))) == 0)
# e0^T (J-z)^{-1} e0 = sum_j w_j p_0(lam_j)^2 /(lam_j - z)
lhs = simplify((e0.T*(J - z*eye(N)).inv()*e0)[0,0])
rhs = sum(W[j]*p0**2/(LAM[j]-z) for j in range(N))
print("  e0^T(J-z)^-1 e0 - sum_j w_j p0^2/(lam_j-z):", simplify(together(lhs-rhs)))
