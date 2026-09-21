#!/usr/bin/env python3
"""satz1_check5.py -- N1: length gradient and length Hessian, BOTH gauges.

log l_e = Ll_e + log l_0,   log l_0 = log D_0 - log D'_0 - log m_0,
so with pi_j = w_j/s_0 = lev0_{0,j} and q_j = w_j lam_j/s_1 = lev1_{0,j}:

    grad log l_e = h_e + pi - q - grad log m_0
    Hess log l_e = H[Ll_e] + (diag pi - pi pi^T) - (diag q - q q^T)
                   - Hess log m_0

with the gauge term  grad log m_0 = pi - gbar (total-mass) resp. -pi
(canonical).  Standard: exact 0.
"""
import sympy as sp
N, E = 4, 2
LAM=[sp.Rational(1,7),sp.Rational(2,5),sp.Rational(3,4),sp.Rational(11,5)]
WN =[sp.Rational(1,3),sp.Rational(2,7),sp.Rational(1,2),sp.Rational(3,5)]
w = sp.symbols('w0:4', positive=True); SUB={w[i]:WN[i] for i in range(N)}
res=[]
def chk(n,e):
    v=sp.simplify(e); res.append((n,v==0,v))
    print(f"  [{'OK ' if v==0 else 'FAIL'}] {n}: difference = {v}"); return v==0
def mom(k,ws): return sum(ws[j]*LAM[j]**k for j in range(N))
def hank(sh,n,ws):
    if n<0: return sp.Integer(1)
    return sp.Matrix(n+1,n+1,lambda i,j: mom(i+j+sh,ws)).det()
def Lm(r,ws):
    return sp.Integer(0) if r==0 else (sp.log(hank(0,0,ws))-sp.log(hank(0,r-1,ws))
        -sp.log(hank(0,r,ws))+2*sp.log(hank(1,r-1,ws)))
def Ll(r,ws):
    return sp.Integer(0) if r==0 else (-2*sp.log(hank(0,0,ws))+2*sp.log(hank(0,r,ws))
        +sp.log(hank(1,0,ws))-sp.log(hank(1,r-1,ws))-sp.log(hank(1,r,ws)))
def Hm(sh,n,ws): return sp.Matrix(n+1,n+1,lambda a,b: mom(a+b+sh,ws))
def kern(sh,n,j,k,ws):
    vj=sp.Matrix(n+1,1,lambda a,_: LAM[j]**a); vk=sp.Matrix(n+1,1,lambda a,_: LAM[k]**a)
    return (vj.T*Hm(sh,n,ws).inv()*vk)[0,0]
def lev(sh,n,j,ws): return ws[j]*(LAM[j] if sh==1 else 1)*kern(sh,n,j,j,ws)
def gLl(r,j):
    return 0 if r==0 else (-2*lev(0,0,j,WN)+2*lev(0,r,j,WN)+lev(1,0,j,WN)
        -lev(1,r-1,j,WN)-lev(1,r,j,WN))
def gLm(r,j):
    return 0 if r==0 else (lev(0,0,j,WN)-lev(0,r-1,j,WN)-lev(0,r,j,WN)+2*lev(1,r-1,j,WN))
def d2(sh,n,j,k):
    if n<0: return 0
    wj=WN[j]*(LAM[j] if sh==1 else 1); wk=WN[k]*(LAM[k] if sh==1 else 1)
    b=-wj*wk*kern(sh,n,j,k,WN)**2
    return b+(lev(sh,n,j,WN) if j==k else 0)
def HLl(r,j,k):
    return 0 if r==0 else (-2*d2(0,0,j,k)+2*d2(0,r,j,k)+d2(1,0,j,k)-d2(1,r-1,j,k)-d2(1,r,j,k))
def HLm(r,j,k):
    return 0 if r==0 else (d2(0,0,j,k)-d2(0,r-1,j,k)-d2(0,r,j,k)+2*d2(1,r-1,j,k))
pi=[WN[j]/mom(0,WN) for j in range(N)]; q=[WN[j]*LAM[j]/mom(1,WN) for j in range(N)]
mv=[sp.Integer(1)]+[sp.simplify(sp.exp(Lm(r,WN))) for r in range(1,N)]
sig=[v/sum(mv) for v in mv]
gb=[sum(sig[r]*gLm(r,j) for r in range(N)) for j in range(N)]
Hsoft=lambda j,k: (sum(sig[r]*(HLm(r,j,k)+gLm(r,j)*gLm(r,k)) for r in range(N))-gb[j]*gb[k])
LR=[Lm(r,list(w)) for r in range(N)]
base = Ll(E,list(w))+sp.log(hank(0,0,list(w)))-sp.log(hank(1,0,list(w)))
gauges={
 "canonical": (base+sp.log(sum(w)), lambda j: -pi[j],
               lambda j,k: -((pi[j] if j==k else 0)-pi[j]*pi[k])),
 "total-mass":(base-(sp.log(sum(w))-sp.log(sum(sp.exp(x) for x in LR))),
               lambda j: pi[j]-gb[j],
               lambda j,k: ((pi[j] if j==k else 0)-pi[j]*pi[k])-Hsoft(j,k)),
}
for gname,(logl_e,gm0,Hm0) in gauges.items():
    print("==", gname, "gauge ==")
    for j in range(N):
        lhs=sp.simplify((w[j]*sp.diff(logl_e,w[j])).subs(SUB))
        chk("grad log l_e j=%d"%j, lhs-(gLl(E,j)+pi[j]-q[j]-gm0(j)))
    for (j,k) in ((0,0),(1,3)):
        lhs=sp.simplify((w[j]*sp.diff(w[k]*sp.diff(logl_e,w[k]),w[j])).subs(SUB))
        rhs=(HLl(E,j,k)+((pi[j] if j==k else 0)-pi[j]*pi[k])
             -((q[j] if j==k else 0)-q[j]*q[k])-Hm0(j,k))
        chk("Hess log l_e (%d,%d)"%(j,k), lhs-rhs)
bad=[r for r in res if not r[1]]
print("\n== summary: %d checks, %d exact zeros, %d FAILURES =="%(len(res),len(res)-len(bad),len(bad)))
