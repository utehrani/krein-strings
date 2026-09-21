import sympy as sp
"""satz1_check6.py -- the four steps of the Lemma 3.1 proof (Cholesky route)."""
N=6
LAM=[sp.Rational(1,7),sp.Rational(2,5),sp.Rational(3,4),sp.Rational(11,10),sp.Rational(13,8),sp.Rational(9,4)]
WN =[sp.Rational(1,3),sp.Rational(2,7),sp.Rational(1,2),sp.Rational(3,5),sp.Rational(4,9),sp.Rational(5,6)]
S=[sum(WN[j]*LAM[j]**k for j in range(N)) for k in range(2*N+3)]
def H(sh,n): return sp.Integer(1) if n<0 else sp.Matrix(n+1,n+1,lambda i,j:S[i+j+sh]).det()
D=lambda n:H(0,n); Dp=lambda n:H(1,n)
def ip(f,g): return sum(WN[j]*f[j]*g[j] for j in range(N))
pp=[sp.Integer(0)]*N; pc=[sp.Integer(1)]*N; al=[]; be=[S[0]]; nrm=[ip(pc,pc)]
for k in range(N):
    a=ip([LAM[j]*pc[j] for j in range(N)],pc)/ip(pc,pc); al.append(a)
    if k<N-1:
        pn=[(LAM[j]-a)*pc[j]-(ip(pc,pc)/ip(pp,pp))*pp[j] if k>0 else (LAM[j]-a)*pc[j] for j in range(N)]
        be.append(ip(pn,pn)/ip(pc,pc)); pp,pc=pc,pn; nrm.append(ip(pc,pc))
J=sp.zeros(N,N)
for r in range(N):
    J[r,r]=al[r]
    if r: J[r,r-1]=J[r-1,r]=sp.sqrt(be[r])
print("STEP 2  det J_n == D'_n/D_n :",
      [sp.simplify(J[:n+1,:n+1].det()-Dp(n)/D(n))==0 for n in range(N)])
print("STEP 4  ||P_n||^2 == D_n/D_{n-1} :",
      [sp.simplify(nrm[n]-D(n)/D(n-1))==0 for n in range(N)])
c={}
for n in range(N):
    c[2*n+1]=D(n-1)*Dp(n)/(D(n)*Dp(n-1))
    if n>=1: c[2*n]=D(n)*Dp(n-2)/(D(n-1)*Dp(n-1))
print("STEP 3  prod_{r<=n} c_{2r+1} == D'_n/D_n :",
      [sp.simplify(sp.prod([c[2*r+1] for r in range(n+1)])-Dp(n)/D(n))==0 for n in range(N)])
B=sp.zeros(N,N)
for r in range(N):
    B[r,r]=sp.sqrt(c[2*r+1])
    if r: B[r,r-1]=sp.sqrt(c[2*r])
print("STEP 1  Cholesky J == B B^T (bidiagonal) :",
      sp.simplify(sp.Matrix(J-B*B.T)).is_zero_matrix)
print("        J positive definite:", all(J[:n+1,:n+1].det()>0 for n in range(N)))
