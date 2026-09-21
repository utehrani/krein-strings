#!/usr/bin/env python3
"""W1 negative probe: drop the softmax term and show the identity BREAKS.

A derivation that does not use the scale normalization essentially must
fail. We compare three candidate right-hand sides against the true
symbolic derivative of log m_e.
"""
from sympy import Rational, Matrix, symbols, simplify, diff, log, exp

N = 5
LAM = [Rational(1,7), Rational(2,5), Rational(3,4), Rational(11,10), Rational(13,8)]
WN  = [Rational(1,3), Rational(2,7), Rational(1,2), Rational(3,5), Rational(4,9)]
w = symbols('w0:5', positive=True); SUB = {w[i]: WN[i] for i in range(N)}
E = 3

def mom(k, wts): return sum(wts[j]*LAM[j]**k for j in range(N))
def hank(sh, n, wts):
    if n < 0: return Rational(1)
    return Matrix(n+1, n+1, lambda i,j: mom(i+j+sh, wts)).det()

def Lm(r, wts):
    if r == 0: return Rational(0)
    return (log(hank(0,0,wts)) - log(hank(0,r-1,wts))
            - log(hank(0,r,wts)) + 2*log(hank(1,r-1,wts)))

LR = [Lm(r, list(w)) for r in range(N)]
F = LR[E] + log(mom(0,list(w))) - log(sum(exp(x) for x in LR))

def Hm(sh,n,wts): return Matrix(n+1,n+1, lambda a,b: mom(a+b+sh,wts))
def lev(sh,n,j,wts):
    v = Matrix(n+1,1, lambda a,_: LAM[j]**a)
    f = wts[j]*(LAM[j] if sh==1 else 1)
    return f*(v.T*Hm(sh,n,wts).inv()*v)[0,0]
def gradL(r,wts):
    if r==0: return [Rational(0)]*N
    return [lev(0,0,j,wts)-lev(0,r-1,j,wts)-lev(0,r,j,wts)+2*lev(1,r-1,j,wts)
            for j in range(N)]

b0 = mom(0,WN); pi=[WN[j]/b0 for j in range(N)]
mv=[Rational(1)]+[simplify(exp(Lm(r,WN))) for r in range(1,N)]
sig=[v/sum(mv) for v in mv]
g=[gradL(r,WN) for r in range(N)]
gbar=[sum(sig[r]*g[r][j] for r in range(N)) for j in range(N)]

print("== W1 negative probe (e = %d) ==" % E)
for label, rhs in (
    ("FULL      g_e + pi - gbar        ", [g[E][j]+pi[j]-gbar[j] for j in range(N)]),
    ("NO SOFTMAX g_e + pi              ", [g[E][j]+pi[j]           for j in range(N)]),
    ("NO SCALE   g_e                   ", [g[E][j]                 for j in range(N)]),
    ("UNIFORM    g_e + pi - mean(g_r)  ", [g[E][j]+pi[j]-sum(g[r][j] for r in range(N))/N
                                           for j in range(N)]),
):
    diffs = []
    for j in range(N):
        lhs = simplify((w[j]*diff(F, w[j])).subs(SUB))
        diffs.append(simplify(lhs - rhs[j]))
    z = all(d == 0 for d in diffs)
    print("  %s -> %s   (max |diff| example: %s)"
          % (label, "EXACT ZERO" if z else "NONZERO -- breaks",
             [str(d)[:28] for d in diffs][1]))
