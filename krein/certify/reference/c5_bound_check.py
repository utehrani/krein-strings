#!/usr/bin/env python3
"""c5_bound_check.py -- Main-Pruefung R108: Reviewer-Schranke C5 (Zyklus 3) auf den drei Welten.
d_{2,e}(delta) = 1/2 delta^T Hhat_e delta,  Hhat_e = C_B (H_e - Hbar_e) C_B,  C_B Hbar_e C_B = diag_b(kappa_b C_b),
kappa_b = tr(C_b (H_e)_bb C_b)/(B-1);  |d_2| <= Q_tot/2 * ||Hhat_e|_U||_op  (scharf bei festem Q_tot).
Nutzt die UNVERAENDERTE Praeambel von drift_satz1_apply.py (Basispunkt = Blockmittel-Saite, ONP dps 120).
Prueft (a) d_2 aus Hhat == D2 (exaktes Permutationsmittel, forms) und (b) Verhaeltnis Schranke/|d_2|.
Aufruf: python3 c5_bound_check.py <world.npz>
"""
import sys, numpy as np, time
t0=time.time()
SRC=open("drift_satz1_apply.py").read(); pre=SRC[:SRC.index("K0=np.outer(P[0],P[0]); f0=forms(K0,wbar)")]
sys.argv=["drift_satz1_apply.py",sys.argv[1]]; ns={"__name__":"pre"}; exec(compile(pre,"pre","exec"),ns)
P,Q,wbar,wl,dl,blk,BS,CUT,NB,N,forms=[ns[k] for k in ("P","Q","wbar","wl","dl","blk","BS","CUT","NB","N","forms")]
def Omega(K,wt):
    M=np.outer(wt,wt)*K**2; return np.diag(wt*np.diag(K))-M
Cb=np.eye(BS)-np.ones((BS,BS))/BS; CB=np.kron(np.eye(NB),Cb)
Qtot=float((dl**2).sum()); rows=[]
K0=np.outer(P[0],P[0]); O00=Omega(K0,wbar)
Kc=K0.copy(); K1c=np.outer(Q[0],Q[0]); prevK=None
targets={1,10,50,100,200,300,424}
for e in range(1,CUT):
    Kem1=Kc.copy() if e>1 else K0.copy()
    if e>1: K1c=K1c+np.outer(Q[e-1],Q[e-1])
    Ke=Kem1+np.outer(P[e],P[e])
    if e in targets:
        He=O00-Omega(Kem1,wbar)-Omega(Ke,wbar)+2*Omega(K1c,wl)
        C=CB@He@CB; Hhat=C.copy()
        for b in range(NB):
            s=slice(b*BS,(b+1)*BS); kap=np.trace(C[s,s])/(BS-1); Hhat[s,s]-=kap*Cb
        d2_hat=0.5*dl@Hhat@dl
        F=ns["f0"] if "f0" in ns else None
        f0=forms(K0,wbar); Fe=f0-forms(Kem1,wbar)-forms(Ke,wbar)+2*forms(K1c,wl); d2_forms=0.5*(Fe[0]-Fe[1])
        opn=np.max(np.abs(np.linalg.eigvalsh(Hhat))); bound=Qtot/2*opn
        rows.append((e,d2_hat,d2_forms,bound,bound/abs(d2_hat)))
    Kc=Ke
print(f"{sys.argv[1]}: Q_tot = {Qtot:.2f}  [{time.time()-t0:.0f}s]")
print("   e      d2 (Hhat)       d2 (forms, exakt)   |diff|      C5-Schranke   Schranke/|d2|")
for e,a,b,bd,r in rows: print(f"  {e:3d}  {a:+.6e}  {b:+.6e}   {abs(a-b):.1e}   {bd:.4e}   {r:8.1f}")
