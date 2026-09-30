#!/usr/bin/env python3
"""drift_closure_check.py -- Schliessungstest des Satz-I-Drift-Kalkuels (R79; R107: kubisches STICHPROBENMITTEL, Korollar 3.3
vollstaendig -- Reviewer-Befund H2; die alte Fassung mischte exaktes E3 mit Stichprobenmitteln 1./2. Ordnung).
(a) Drift gemessen fuer skalierte Felder t*eta_hat (t = 0.3, 0.6) mit denselben 32 permB-Seeds 700+s.
(b) Vorhersage 1.+2.(+3.) Ordnung FUER GENAU DIESE 32 PERMUTATIONEN (Stichproben-Versatz g.delta_bar
    und 2. Ordnung mit den Seeds), aus drift_hesse_probe3_W2.npz (D1, D3) + eigener Rechnung.
Erwartung: bei t = 0.3 stimmt 1.+2.+3.O mit der Messung auf ~1e-4 ueberein (Kalkuel exakt);
bei t = 1 bleibt ein Rest hoeherer Ordnung (~0.03 bei cut) und der Seed-Versatz (~-0.02).
Aufruf: python3 drift_closure_check.py <zeta_etahat.npz> <drift_hesse_probe3_W2.npz>
"""
import numpy as np, sys, time
from mpmath import mp, mpf
from chain_lab import rkpw
from string_lab import measure_to_string
from round3_build import block_permute
W=np.load(sys.argv[1]); R=np.load(sys.argv[2]); eta=W['eta']; D1,D3=R['D1'],R['D3']
N,BS,CUT=500,25,425; g=W['gext'][25:25+N]
lam80=None
def tele(ww):
    global lam80
    mp.dps=80
    if lam80 is None: lam80=[(mpf(float(g[i]))/mpf(float(g[-1])))**2 for i in range(N)]
    v=[mpf(float(x)) for x in ww]; t=mp.fsum(v); l,m,*_=measure_to_string(lam80,[x/t for x in v],dps=80)
    return np.array([float(mp.log(x/m[0])) for x in m])
perms=np.array([block_permute(np.random.default_rng(700+s),N,BS) for s in range(32)])
meas={}
for t in (0.3,0.6):
    w=np.exp(t*eta); w/=w.sum(); base=tele(w); B=np.array([tele(w[p]) for p in perms]); meas[t]=(base-B.mean(0))[CUT-1]
meas[1.0]=float((W['can']-W['Bcan'].mean(0))[CUT-1])
mp.dps=120; lam=[(mpf(float(g[i]))/mpf(float(g[-1])))**2 for i in range(N)]; w=[mpf(1)/N]*N
def onp(lam,w):
    al,be=rkpw(lam,w); n=len(lam); p=[[1/mp.sqrt(be[0])]*n]
    for i in range(n-1):
        pr=p[i-1] if i>0 else [mpf(0)]*n
        p.append([((lam[j]-al[i])*p[i][j]-(mp.sqrt(be[i]) if i>0 else 0)*pr[j])/mp.sqrt(be[i+1]) for j in range(n)])
    return p
P=np.array([[float(v) for v in r] for r in onp(lam,w)]); Q=np.array([[float(v) for v in r] for r in onp(lam,[w[j]*lam[j] for j in range(N)])])
wv=np.full(N,1.0/N); wl=wv*np.array([float(v) for v in lam]); L0=np.cumsum(P**2,axis=0)*wv; L1=np.cumsum(Q**2,axis=0)*wl
Dl=eta[perms]
def qf(K,weights):
    M=np.outer(weights,weights)*K**2; d=weights*np.diag(K)
    return (d*eta**2).sum()-eta@M@eta, ((Dl**2*d).sum(1)-np.einsum('si,ij,sj->s',Dl,M,Dl)).mean()
e=CUT-1; K0=np.outer(P[0],P[0]); Kem1=K0+sum(np.outer(P[i],P[i]) for i in range(1,e)); Ke=Kem1+np.outer(P[e],P[e]); K1=sum(np.outer(Q[i],Q[i]) for i in range(e))
f0,fa,fb,fc=qf(K0,wv),qf(Kem1,wv),qf(Ke,wv),qf(K1,wl)
def cubic(K,wt,d):
    a=wt*d; l=wt*np.diag(K)
    return (l*d**3).sum()-3*(wt*d**2)@(K**2)@(wt*d)+2*np.trace(np.linalg.matrix_power(np.diag(a)@K,3))
def Ctele(d): return cubic(K0,wv,d)-cubic(Kem1,wv,d)-cubic(Ke,wv,d)+2*cubic(K1,wl,d)
D3s=(Ctele(eta)-np.mean([Ctele(eta[p]) for p in perms]))/6              # kubischer Koeffizient mit STICHPROBENMITTEL (R107)
E1=(L0[0]-L0[e-1]-L0[e]+2*L1[e-1])@Dl.mean(0); D2s=0.5*((f0[0]-fa[0]-fb[0]+2*fc[0])-(f0[1]-fa[1]-fb[1]+2*fc[1]))
print(f"Offset -g.delta_bar_S bei cut: {-E1:+.4f}   D2 (mit Seeds) {D2s:+.4f}   D3 exakt {D3[e]:+.6f} / Stichprobe {D3s:+.6f}")
for t in (0.3,0.6,1.0):
    pmix=t*(D1[e]-E1)+t**2*D2s+t**3*D3[e]; pfull=t*(D1[e]-E1)+t**2*D2s+t**3*D3s
    print(f"  t={t}: gemischt (alt) {pmix:+.6f} | VOLLES Stichprobenpolynom {pfull:+.6f}   gemessen {meas[t]:+.5f}   Rest {meas[t]-pfull:+.6f}")
