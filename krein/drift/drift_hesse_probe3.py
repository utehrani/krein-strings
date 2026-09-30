#!/usr/bin/env python3
"""drift_hesse_probe3.py -- Drift bis DRITTER Ordnung (R79). Erweiterung von drift_hesse_probe.py.
Dritte Ableitung von log det H(eta), H = sum_j e^{eta_j} v_j v_j^T (hergeleitet, unten numerisch verifiziert):
  T_ijk = d_ijk l_i - (d_jk w_i w_j K_ij^2 + d_ij w_j w_k K_jk^2 + d_ik w_j w_k K_jk^2) + 2 w_i w_j w_k K_ij K_jk K_ki
Kubische Form: C(eta) = sum l_i eta_i^3 - 3 (w eta^2)^T (K o K)(w eta) + 2 tr((diag(w eta) K)^3).
Permutationsmittel exakt: nur Tripel im selben Block tragen; E[d^3]=m3/B, E[d_a^2 d_b]=-m3/(B(B-1)), E[d_a d_b d_c]=2 m3/(B(B-1)(B-2)).
Gauge-Term (log-sum-exp) kubisch = sum eta^3/N, permutationsinvariant -> faellt in D exakt weg.
"""
import numpy as np, sys, itertools
from mpmath import mp, mpf, matrix as mpm, log as mplog, det as mpdet
from chain_lab import rkpw
# ---------- (a) Verifikation der dritten Ableitung an N=6 (dps 50, Differenzenquotient) ----------
def verify_T():
    mp.dps=50; n=3; N=6
    lam=[mpf(k+1)/7 for k in range(N)]; eta0=[mpf(1)/(k+3) for k in range(N)]
    V=[[lam[j]**i for i in range(n+1)] for j in range(N)]
    def logdet(eta):
        H=mpm(n+1,n+1)
        for j in range(N):
            for a in range(n+1):
                for b in range(n+1): H[a,b]+=mp.e**eta[j]*V[j][a]*V[j][b]
        return mplog(mpdet(H))
    # analytisch
    H=np.zeros((n+1,n+1))
    Vf=np.array([[float(v) for v in row] for row in V]); w=np.array([float(mp.e**e) for e in eta0])
    H=(Vf*w[:,None]).T@Vf; Hi=np.linalg.inv(H); K=Vf@Hi@Vf.T; l=w*np.diag(K)
    def T(i,j,k):
        t=0.0
        if i==j==k: t+=l[i]
        if j==k: t-=w[i]*w[j]*K[i,j]**2
        if i==j: t-=w[j]*w[k]*K[j,k]**2
        if i==k: t-=w[j]*w[k]*K[j,k]**2
        return t+2*w[i]*w[j]*w[k]*K[i,j]*K[j,k]*K[k,i]
    h=mpf(10)**-8; worst=0.0
    for (i,j,k) in [(0,0,0),(1,1,2),(0,2,4),(3,3,3),(1,4,5)]:
        def f(a,b,c):
            e=list(eta0); e[i]+=a*h; e[j]+=b*h; e[k]+=c*h; return logdet(e)
        fd=(f(1,1,1)-f(1,1,-1)-f(1,-1,1)-f(-1,1,1)+f(-1,-1,1)+f(-1,1,-1)+f(1,-1,-1)-f(-1,-1,-1))/(8*h**3)
        worst=max(worst,abs(float(fd)-T(i,j,k)))
    return worst
print(f"(a) dritte Ableitung vs Differenzenquotient (N=6, 5 Tripel): max|diff| = {verify_T():.2e}")
# ---------- (b) Drift bis dritter Ordnung ----------
W=np.load(sys.argv[1]); eta=W['eta']; Dmeas=(W['can']-W['Bcan'].mean(0))
N,BS,CUT=len(eta),25,int(0.85*len(eta)); NB=N//BS
g=W['gext'][25:25+N]; mp.dps=120
lam=[(mpf(float(g[i]))/mpf(float(g[-1])))**2 for i in range(N)]; w=[mpf(1)/N]*N
def onp(lam,w):
    al,be=rkpw(lam,w); n=len(lam); p=[[1/mp.sqrt(be[0])]*n]
    for i in range(n-1):
        pr=p[i-1] if i>0 else [mpf(0)]*n
        p.append([((lam[j]-al[i])*p[i][j]-(mp.sqrt(be[i]) if i>0 else 0)*pr[j])/mp.sqrt(be[i+1]) for j in range(n)])
    return p
P=np.array([[float(v) for v in r] for r in onp(lam,w)]); Q=np.array([[float(v) for v in r] for r in onp(lam,[w[j]*lam[j] for j in range(N)])])
wv=np.full(N,1.0/N); wl=wv*np.array([float(v) for v in lam]); pi=wv
L0=np.cumsum(P**2,axis=0)*wv; L1=np.cumsum(Q**2,axis=0)*wl
blk=np.arange(N)//BS; Qb=np.array([(eta[blk==b]**2).sum() for b in range(NB)]); m3=np.array([(eta[blk==b]**3).sum() for b in range(NB)])
# Gewichte der Tripeltypen fuer E_perm (Block-intern)
B=BS; c111=1.0/B; c21=-1.0/(B*(B-1)); c3=2.0/(B*(B-1)*(B-2))
I=np.arange(B); Ti,Tj,Tk=np.meshgrid(I,I,I,indexing='ij')
typ=np.where((Ti==Tj)&(Tj==Tk),c111,np.where((Ti==Tj)|(Tj==Tk)|(Ti==Tk),c21,c3))
def forms(K,weights):
    """(quad, Eperm2, cubic, Eperm3) fuer log det mit Kernel K"""
    M=np.outer(weights,weights)*K**2; d=weights*np.diag(K); Hd=d-np.diag(M)
    quad=(d*eta**2).sum()-eta@M@eta
    a=weights*eta; cub=(d*eta**3).sum()-3*((weights*eta**2)@M@eta)/1.0 if False else None
    cub=(d*eta**3).sum()-3*(weights*eta**2)@(K**2)@(weights*eta)+2*np.trace((np.diag(a)@K)@(np.diag(a)@K)@(np.diag(a)@K))
    E2=0.0; E3=0.0
    for b in range(NB):
        idx=blk==b; Kb=K[np.ix_(idx,idx)]; wb=weights[idx]; lb=d[idx]
        Mb=M[np.ix_(idx,idx)]
        tr=Hd[idx].sum(); off=-(Mb.sum()-np.diag(Mb).sum()); E2+=Qb[b]/B*(tr-off/(B-1))
        # Block-Tensor T_ijk
        Tb=np.zeros((B,B,B))
        eye=np.eye(B)
        Tb+=np.einsum('ij,jk,i->ijk',eye,eye,lb)
        Wb=np.outer(wb,wb)*Kb**2
        Tb-=np.einsum('jk,ij->ijk',eye,Wb)+np.einsum('ij,jk->ijk',eye,Wb)+np.einsum('ik,jk->ijk',eye,Wb)
        Tb+=2*np.einsum('i,j,k,ij,jk,ki->ijk',wb,wb,wb,Kb,Kb,Kb)
        E3+=m3[b]*(Tb*typ).sum()
    return quad,E2,cub,E3
K0=np.outer(P[0],P[0]); f0=forms(K0,wv)
D1=np.zeros(CUT); D2=np.zeros(CUT); D3=np.zeros(CUT)
for e in range(1,CUT):
    if e==1: Kem1=K0.copy(); K1=np.outer(Q[0],Q[0])
    else:    Kem1=Kem1+np.outer(P[e-1],P[e-1]); K1=K1+np.outer(Q[e-1],Q[e-1])
    Ke=Kem1+np.outer(P[e],P[e])
    fa=forms(Kem1,wv); fb=forms(Ke,wv); fc=forms(K1,wl)
    comb=lambda idx: f0[idx]-fa[idx]-fb[idx]+2*fc[idx]
    gq=-((pi*eta**2).sum()-(pi@eta)**2); gE=-(Qb/N).sum()
    D1[e]=(L0[0]-L0[e-1]-L0[e]+2*L1[e-1]-pi)@eta
    D2[e]=0.5*(comb(0)+gq-(comb(1)+gE))
    D3[e]=(comb(2)-comb(3))/6.0                       # Gauge-Kubik faellt exakt weg
    if e%100==0: print(f"  e={e}",flush=True)
m=Dmeas[1:CUT]
for name,D in (("1.O",D1),("1.+2.O",D1+D2),("1.+2.+3.O",D1+D2+D3)):
    print(f"  {name:11s}: Profil-corr {np.corrcoef(D[1:],m)[0,1]:.4f}   D(cut) {D[CUT-1]:+.4f} (gemessen {Dmeas[CUT-1]:+.4f})   RMS {np.sqrt(np.mean((D[1:]-m)**2)):.4f}")
np.savez('drift_hesse_probe3_W2.npz',D1=D1,D2=D2,D3=D3,Dmeas=Dmeas[:CUT])
