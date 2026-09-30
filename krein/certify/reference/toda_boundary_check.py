#!/usr/bin/env python3
"""toda_boundary_check.py -- Main-Pruefung R113 (Review Zyklus 5, R1), exakt (sympy).
Fluss w_j(tau) = w_j e^{tau lambda_j}; Jacobi-Daten alpha_r, beta_r (beta_0 = s_0, Konvention §2 des Papers)
aus dem Stieltjes-Prozess mit monischen Polynomen, symbolisch in tau, Ableitung bei tau = 0.
(1) Gegenbeispiel des Reviews: nu = 1/2 delta_1 + 1/2 delta_2: alpha_0' = Var = 1/4 = beta_1, nicht beta_1 - beta_0 = -3/4.
(2) Randfassung des Reviews (Teil C) an zwei Massen (N = 4, generisch; N = 5):
    alpha_0' = beta_1;  alpha_r' = beta_{r+1} - beta_r (1 <= r <= N-2);  alpha_{N-1}' = -beta_{N-1};
    beta_r' = beta_r (alpha_r - alpha_{r-1}) (1 <= r <= N-1).
Negativprobe: die v0.5-Fassung alpha_0' = beta_1 - beta_0 muss scheitern.
"""
from sympy import Rational as R, symbols, exp, diff, simplify, expand, cancel
tau=symbols('tau')
def jacobi(lam,w):
    N=len(lam); ip=lambda p,q: sum(w[j]*p(lam[j])*q(lam[j]) for j in range(N))
    ev=lambda c,x: sum(ci*x**i for i,ci in enumerate(c))
    polys=[[1]]; al=[]; be=[sum(w)]
    for r in range(N):
        p=polys[r]; nr=ip(lambda x:ev(p,x),lambda x:ev(p,x))
        a=cancel(ip(lambda x:x*ev(p,x),lambda x:ev(p,x))/nr); al.append(a)
        if r>0: be.append(cancel(nr/ip(lambda x:ev(polys[r-1],x),lambda x:ev(polys[r-1],x))))
        if r==N-1: break
        nxt=[0]+list(p); nxt=[nxt[i]-a*(p[i] if i<len(p) else 0) for i in range(len(nxt))]
        if r>0:
            q=polys[r-1]; nxt=[nxt[i]-be[r]*(q[i] if i<len(q) else 0) for i in range(len(nxt))]
        polys.append([cancel(c) for c in nxt])
    return al,be
def rates(lam,w0):
    w=[w0[j]*exp(tau*lam[j]) for j in range(len(lam))]
    al,be=jacobi(lam,w)
    at=lambda f: simplify(f.subs(tau,0))
    return [at(a) for a in al],[at(b) for b in be],[at(diff(a,tau)) for a in al],[at(diff(b,tau)) for b in be]
# (1)
al,be,da,db=rates([R(1),R(2)],[R(1,2),R(1,2)])
print(f"(1) nu = 1/2 d_1 + 1/2 d_2: s_0 = {be[0]}, alpha_0 = {al[0]}, beta_1 = {be[1]}, alpha_0' = {da[0]}  "
      f"| v0.5-Form beta_1 - beta_0 = {be[1]-be[0]}  | Review-Form beta_1 = {be[1]}")
# (2) exakt mit dualen Zahlen: w_j(eps) = w_j + eps w_j lambda_j, eps^2 = 0 (= Ableitung des Flusses bei tau = 0)
from fractions import Fraction as F
class D:
    def __init__(s,a,b=F(0)): s.a=F(a); s.b=F(b)
    def __add__(s,o): o=o if isinstance(o,D) else D(o); return D(s.a+o.a,s.b+o.b)
    __radd__=__add__
    def __sub__(s,o): o=o if isinstance(o,D) else D(o); return D(s.a-o.a,s.b-o.b)
    def __rsub__(s,o): return D(o)-s
    def __mul__(s,o): o=o if isinstance(o,D) else D(o); return D(s.a*o.a,s.a*o.b+s.b*o.a)
    __rmul__=__mul__
    def __truediv__(s,o): o=o if isinstance(o,D) else D(o); return D(s.a/o.a,(s.b*o.a-s.a*o.b)/o.a**2)
    def __pow__(s,n):
        r=D(1)
        for _ in range(n): r=r*s
        return r
def jac_dual(lam,w):
    N=len(lam); ip=lambda p,q: sum((w[j]*p(lam[j])*q(lam[j]) for j in range(N)),D(0))
    ev=lambda c,x: sum((ci*D(x)**i for i,ci in enumerate(c)),D(0))
    polys=[[D(1)]]; al=[]; be=[sum(w,D(0))]
    for r in range(N):
        p=polys[r]; nr=ip(lambda x:ev(p,x),lambda x:ev(p,x))
        a=ip(lambda x:D(x)*ev(p,x),lambda x:ev(p,x))/nr; al.append(a)
        if r>0: be.append(nr/ip(lambda x:ev(polys[r-1],x),lambda x:ev(polys[r-1],x)))
        if r==N-1: break
        nxt=[D(0)]+list(p); nxt=[nxt[i]-a*(p[i] if i<len(p) else D(0)) for i in range(len(nxt))]
        if r>0:
            q=polys[r-1]; nxt=[nxt[i]-be[r]*(q[i] if i<len(q) else D(0)) for i in range(len(nxt))]
        polys.append(nxt)
    return al,be
for lam,w0 in (([F(1,7),F(2,7),F(4,7),F(5,7)],[F(3,5),F(7,4),F(2,9),F(5,3)]),([F(1,3),F(1,2),F(2,3),F(5,6),F(1)],[F(1)]*5),([F(1),F(2)],[F(1,2),F(1,2)])):
    N=len(lam); al,be=jac_dual(lam,[D(w0[j],w0[j]*lam[j]) for j in range(N)])
    a=[x.a for x in al]; da=[x.b for x in al]; b=[x.a for x in be]; db=[x.b for x in be]
    ok=[da[0]==b[1], da[N-1]==-b[N-1]]+[da[r]==b[r+1]-b[r] for r in range(1,N-1)]+[db[r]==b[r]*(a[r]-a[r-1]) for r in range(1,N)]
    probe=(da[0]==b[1]-b[0])
    print(f"(2) N = {N}: Review-Randfassung {'PASS' if all(ok) else 'FAIL'} ({sum(ok)}/{len(ok)} Gleichungen)  "
          f"| Negativprobe v0.5-Form bei r = 0: {'haelt (FEHLER)' if probe else 'scheitert (wie verlangt)'}")
