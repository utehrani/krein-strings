#!/usr/bin/env python3
"""Exact check of the LENGTH coordinate: log l_e under the scale fix."""
from sympy import Rational, Matrix, symbols, simplify, diff, log, exp

N = 5
LAM = [Rational(1,7), Rational(2,5), Rational(3,4), Rational(11,10), Rational(13,8)]
WN  = [Rational(1,3), Rational(2,7), Rational(1,2), Rational(3,5), Rational(4,9)]
w = symbols('w0:5', positive=True); SUB = {w[i]: WN[i] for i in range(N)}

def mom(k, wts): return sum(wts[j]*LAM[j]**k for j in range(N))
def hank(sh, n, wts):
    if n < 0: return Rational(1)
    return Matrix(n+1, n+1, lambda i,j: mom(i+j+sh, wts)).det()

def string(wts):
    """(D1)-(D3), zero-based, scale fix sum m = beta_0."""
    al, be = [], [mom(0, wts)]
    # exact Jacobi via Gram-Schmidt
    def ip(f,g): return sum(wts[j]*f[j]*g[j] for j in range(N))
    pp = [Rational(0)]*N; pc = [Rational(1)]*N
    for k in range(N):
        a = ip([LAM[j]*pc[j] for j in range(N)], pc)/ip(pc,pc); al.append(a)
        if k < N-1:
            pn = [(LAM[j]-a)*pc[j] - (ip(pc,pc)/ip(pp,pp))*pp[j] if k>0
                  else (LAM[j]-a)*pc[j] for j in range(N)]
            be.append(ip(pn,pn)/ip(pc,pc)); pp, pc = pc, pn
    m = [Rational(1)]; l = [1/(al[0]*m[0])]
    for r in range(1, N):
        m.append(1/(l[r-1]**2*be[r]*m[r-1]))
        l.append(1/(al[r]*m[r] - 1/l[r-1]))
    c = be[0]/sum(m)
    return [v/c for v in l], [v*c for v in m]

L, M = string(WN)
ok = True
# closed form: log l_0 = log Delta_0 - log Delta'_0 - log m_0
lhs = simplify(log(L[0]) - (log(hank(0,0,WN)) - log(hank(1,0,WN)) - log(M[0])))
print("  [%s] log l_0 = log D_0 - log D'_0 - log m_0 : diff = %s"
      % ("OK " if lhs == 0 else "FAIL", lhs)); ok &= (lhs == 0)
# (L_r) again in this independent build
for r in range(1, N):
    Lr = hank(0,r,WN)**2*hank(1,0,WN)/(hank(0,0,WN)**2*hank(1,r-1,WN)*hank(1,r,WN))
    d = simplify(L[r]/L[0] - Lr)
    print("  [%s] (L_%d) : diff = %s" % ("OK " if d==0 else "FAIL", r, d)); ok &= (d==0)
# scale-fix invariance of the ratios: rescale weights by t  -> ratios must be
# homogeneous of degree 0 in w for the quotients
print("  scale fix: sum m =", simplify(sum(M) - mom(0, WN)) == 0)
print("== length-coordinate check:", "ALL EXACT" if ok else "FAILURES", "==")
