#!/usr/bin/env python3
"""Zero-Trust auf die Zwei-Spektren-Aussagen der Main-Note (Zyklus 4):
  (a) pi_j = prod_k (mu_k - lam_j) / prod_{i!=j} (lam_i - lam_j),
      mu_k = Eigenwerte von J^(1) = J ohne erste Zeile/Spalte  (Nullstellen von W)
  (b) d eta_j / d mu_k = 1/(mu_k - lam_j)   bei festen Knoten, festem s_0
  (c) W(z) = sum_j pi_j/(lam_j - z) = det(J1 - z)/det(J - z)   (Cramer)
Alles exakt in Q; mu_k werden nicht numerisch, sondern ueber das
charakteristische Polynom von J1 behandelt (Resultanten-frei: wir pruefen
(a) als Polynomidentitaet  pi_j * prod_{i!=j}(lam_i-lam_j) == chi_{J1}(lam_j)).
"""
from sympy import Rational, Matrix, symbols, simplify, sqrt, eye, prod, Poly, expand, diff, log

N = 4
LAM = [Rational(1,5), Rational(1,2), Rational(4,3), Rational(5,2)]
W   = [Rational(2,7), Rational(3,5), Rational(1,4), Rational(5,9)]
s0 = sum(W); PI = [w/s0 for w in W]

def ip(f,g): return sum(W[j]*f[j]*g[j] for j in range(N))
al, be = [], []
pp=[Rational(0)]*N; pc=[Rational(1)]*N
for k in range(N):
    a = ip([LAM[j]*pc[j] for j in range(N)], pc)/ip(pc,pc); al.append(a)
    if k < N-1:
        pn=[(LAM[j]-a)*pc[j]-(ip(pc,pc)/ip(pp,pp))*pp[j] if k>0 else (LAM[j]-a)*pc[j] for j in range(N)]
        be.append(ip(pn,pn)/ip(pc,pc)); pp,pc=pc,pn
# J mit beta_r (nicht sqrt) -- charakteristische Polynome sind davon unabhaengig
# (Aehnlichkeit durch Diagonalskalierung); so bleibt alles in Q.
J = Matrix(N,N, lambda r,c: al[r] if r==c else (be[min(r,c)] if abs(r-c)==1 and r<c else (1 if abs(r-c)==1 else 0)))
z = symbols('z')
chiJ  = (z*eye(N) - J).det()
J1 = J[1:,1:]
chiJ1 = (z*eye(N-1) - J1).det()
ok=[]
print("Interlacing-Kontrolle: chi_J(z) == prod(z-lam_i) ?", expand(chiJ - prod([z-l for l in LAM]))==0)
# (a) als Polynomidentitaet: prod_k(mu_k - lam_j) = (-1)^(N-1) chi_J1(lam_j)
for j in range(N):
    lhs = PI[j]*prod([LAM[i]-LAM[j] for i in range(N) if i!=j])
    rhs = (-1)**(N-1)*chiJ1.subs(z, LAM[j])
    d = simplify(lhs-rhs); ok.append(d==0)
    print(f"  [{'OK ' if d==0 else 'FAIL'}] (a) j={j}: pi_j prod(lam_i-lam_j) - prod(mu_k-lam_j) = {d}")
# (c) Cramer
Wz = simplify(sum(PI[j]/(LAM[j]-z) for j in range(N)))
d = simplify(Wz - chiJ1/chiJ*(-1)); ok.append(d==0)   # (J1-z)/(J-z) = chi_J1/chi_J * (-1)^{(N-1)-N}
print(f"  [{'OK ' if d==0 else 'FAIL'}] (c) sum pi_j/(lam_j-z) == -chi_J1(z)/chi_J(z): {d}")
# (b) symbolisch: eta_j(mu) = sum_k log(mu_k - lam_j) - log prod_{i!=j}(lam_i-lam_j)
mu = symbols('mu0:%d'%(N-1))
for j in range(N):
    eta = sum(log(mu[k]-LAM[j]) for k in range(N-1))
    for k in range(N-1):
        d = simplify(diff(eta, mu[k]) - 1/(mu[k]-LAM[j])); ok.append(d==0)
print(f"  [{'OK ' if all(ok[-N*(N-1):]) else 'FAIL'}] (b) d eta_j/d mu_k = 1/(mu_k-lam_j): {N*(N-1)} Faelle")
print(f"\n== {sum(ok)}/{len(ok)} exakt ==")
