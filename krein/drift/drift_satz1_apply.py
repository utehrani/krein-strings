#!/usr/bin/env python3
"""drift_satz1_apply.py -- Drift = Leverage-Kernel-Entwicklung (Satz I) um die BLOCKMITTEL-Saite, allgemein (R80; R107: --sample3
berechnet das kubische STICHPROBENMITTEL ueber die 32 Permutationen -- Korollar 3.3 vollstaendig; ohne Flag ist die 3. Ordnung
"mit Seeds" GEMISCHT (Stichprobe in 1./2., exaktes Mittel in 3. Ordnung) -- Reviewer-Befund H2, Zyklus 2).
Feld eta = log w beliebig; eta_bar = Blockmittel, delta = eta - eta_bar (blockzentriert); Entwicklungspunkt w_bar = exp(eta_bar).
Teleskop L^m_e = log(m_e/m_0): Gradient g_e = l0_0 - l0_{e-1} - l0_e + 2 l1_{e-1}; Hesse/Kubik aus log det (probe3).
Gauge-Terme entfallen exakt (pi blockkonstant, sum_b delta = 0). Permutationsmittel exakt UND mit den 32 Seeds 700+s.
Aufruf: python3 drift_satz1_apply.py <world.npz>   (Felder: gext, w, can, Bcan)
"""
import numpy as np, sys, time
from mpmath import mp, mpf
from chain_lab import rkpw
from round3_build import block_permute
SAMPLE3=('--sample3' in sys.argv)
W=np.load(sys.argv[1]); N,BS=len(W['w']),25; CUT=int(0.85*N); NB=N//BS; K=25
g=W['gext'][K:K+N]; eta=np.log(W['w']); Dmeas=(W['can']-W['Bcan'].mean(0))[:CUT]
blk=np.arange(N)//BS; ebar=np.array([eta[blk==b].mean() for b in range(NB)])[blk]; dl=eta-ebar
wbar=np.exp(ebar); wbar/=wbar.sum(); t0=time.time()
mp.dps=120; lam=[(mpf(float(g[i]))/mpf(float(g[-1])))**2 for i in range(N)]; wq=[mpf(float(x)) for x in wbar]
def onp(lam,w):
    al,be=rkpw(lam,w); n=len(lam); p=[[1/mp.sqrt(be[0])]*n]
    for i in range(n-1):
        pr=p[i-1] if i>0 else [mpf(0)]*n
        p.append([((lam[j]-al[i])*p[i][j]-(mp.sqrt(be[i]) if i>0 else 0)*pr[j])/mp.sqrt(be[i+1]) for j in range(n)])
    return p
P=np.array([[float(v) for v in r] for r in onp(lam,wq)]); Q=np.array([[float(v) for v in r] for r in onp(lam,[wq[j]*lam[j] for j in range(N)])])
wl=wbar*np.array([float(v) for v in lam]); L0=np.cumsum(P**2,axis=0)*wbar; L1=np.cumsum(Q**2,axis=0)*wl
print(f"{sys.argv[1]}: N={N}, std(delta)={dl.std():.3f}, Summenregel n={CUT-1}: {L0[CUT-1].sum():.4f}  [{time.time()-t0:.0f}s]",flush=True)
perms=np.array([block_permute(np.random.default_rng(700+s),N,BS) for s in range(32)]); Ds=dl[perms]
Qb=np.array([(dl[blk==b]**2).sum() for b in range(NB)]); m3=np.array([(dl[blk==b]**3).sum() for b in range(NB)])
I=np.arange(BS); Ti,Tj,Tk=np.meshgrid(I,I,I,indexing='ij'); B=BS
typ=np.where((Ti==Tj)&(Tj==Tk),1.0/B,np.where((Ti==Tj)|(Tj==Tk)|(Ti==Tk),-1.0/(B*(B-1)),2.0/(B*(B-1)*(B-2))))
def cubic_form(Kn,wt,d):
    a=wt*d; l=wt*np.diag(Kn)
    return (l*d**3).sum()-3*(wt*d**2)@(Kn**2)@(wt*d)+2*np.trace(np.linalg.matrix_power(np.diag(a)@Kn,3))
def forms(Kn,wt):
    M=np.outer(wt,wt)*Kn**2; d=wt*np.diag(Kn); Hd=d-np.diag(M); a=wt*dl
    quad=(d*dl**2).sum()-dl@M@dl; quad_s=((Ds**2*d).sum(1)-np.einsum('si,ij,sj->s',Ds,M,Ds)).mean()
    cub=(d*dl**3).sum()-3*(wt*dl**2)@(Kn**2)@(wt*dl)+2*np.trace(np.linalg.matrix_power(np.diag(a)@Kn,3))
    E2=0.0; E3=0.0; eye=np.eye(B)
    for b in range(NB):
        idx=blk==b; Kb=Kn[np.ix_(idx,idx)]; wb=wt[idx]; lb=d[idx]; Mb=M[np.ix_(idx,idx)]
        E2+=Qb[b]/B*(Hd[idx].sum()+(Mb.sum()-np.diag(Mb).sum())/(B-1))
        Wb=np.outer(wb,wb)*Kb**2
        Tb=np.einsum('ij,jk,i->ijk',eye,eye,lb)-(np.einsum('jk,ij->ijk',eye,Wb)+np.einsum('ij,jk->ijk',eye,Wb)+np.einsum('ik,jk->ijk',eye,Wb))+2*np.einsum('i,j,k,ij,jk,ki->ijk',wb,wb,wb,Kb,Kb,Kb)
        E3+=m3[b]*(Tb*typ).sum()
    cub_s=np.mean([cubic_form(Kn,wt,Ds[i]) for i in range(len(Ds))]) if SAMPLE3 else np.nan
    return np.array([quad,E2,quad_s,cub,E3,cub_s])
K0=np.outer(P[0],P[0]); f0=forms(K0,wbar); D1=np.zeros(CUT); E1=np.zeros(CUT); D2=np.zeros(CUT); D2s=np.zeros(CUT); D3=np.zeros(CUT); D3s=np.full(CUT,np.nan)
for e in range(1,CUT):
    if e==1: Kem1=K0.copy(); K1=np.outer(Q[0],Q[0])
    else:    Kem1=Kem1+np.outer(P[e-1],P[e-1]); K1=K1+np.outer(Q[e-1],Q[e-1])
    Ke=Kem1+np.outer(P[e],P[e]); F=f0-forms(Kem1,wbar)-forms(Ke,wbar)+2*forms(K1,wl)
    ge=L0[0]-L0[e-1]-L0[e]+2*L1[e-1]; D1[e]=ge@dl; E1[e]=ge@Ds.mean(0)
    D2[e]=0.5*(F[0]-F[1]); D2s[e]=0.5*(F[0]-F[2]); D3[e]=(F[3]-F[4])/6; D3s[e]=(F[3]-F[5])/6 if SAMPLE3 else np.nan
m=Dmeas[1:]; c=lambda D: np.corrcoef(D[1:],m)[0,1]
print(f"  exakt   : 1.O corr {c(D1):.4f} | 1.+2.O corr {c(D1+D2):.4f} D(cut) {(D1+D2)[CUT-1]:+.4f} | 1.+2.+3.O corr {c(D1+D2+D3):.4f} D(cut) {(D1+D2+D3)[CUT-1]:+.4f}   gemessen {Dmeas[CUT-1]:+.4f}")
Dsd=D1-E1+D2s
print(f"  mit Seeds: 1.+2.O corr {c(Dsd):.4f} D(cut) {Dsd[CUT-1]:+.4f} | 1.+2.+3.O(GEMISCHT, E3 exakt) corr {c(Dsd+D3):.4f} D(cut) {(Dsd+D3)[CUT-1]:+.4f}   Offset -g.delta_bar_S {-E1[CUT-1]:+.4f}   [{time.time()-t0:.0f}s]")
if SAMPLE3: print(f"  VOLLES Stichprobenpolynom (Kor. 3.3): 1.+2.+3.O corr {c(Dsd+D3s):.4f} D(cut) {(Dsd+D3s)[CUT-1]:+.4f}   kubischer Koeffizient exakt {D3[CUT-1]:+.6f} / Stichprobe {D3s[CUT-1]:+.6f}")
np.savez(sys.argv[1].replace('.npz','_satz1.npz'),D1=D1,E1=E1,D2=D2,D2s=D2s,D3=D3,D3s=D3s,Dmeas=Dmeas)
