#!/usr/bin/env python3
"""hadamard_slope_R8A.py -- Bildungsweg der Hadamard-Steigung 1.014 (Anker hadamard_local_corr), R108.
R8A-Original (Transkript 2026-08-14, round8a_hadamard.py): Regression DURCH DEN URSPRUNG,
slope = sum(eta*eta_hat)/sum(eta_hat^2), nur ueber 'valid' Atome, deren 2K Nachbarn im Cache liegen.
Damals hatte der Cache 1500 Eintraege -> fuer Fenster III (#1001-#1500) fehlen rechts die Nachbarn der
letzten 25 Atome -> 475 gueltige Atome. Der Sprint (krein_refs.py) rechnet polyfit MIT Achsenabschnitt
auf allen 500 Atomen (Cache 2055). Dieses Skript zeigt beide Wege auf denselben Daten.
Aufruf: python3 hadamard_slope_R8A.py <zeros_cache_2055.json> <zprime_cache_2030.json>
"""
import json, sys, numpy as np
zc=np.array([float(v) for v in json.load(open(sys.argv[1]))]); zp=np.array([float(v) for v in json.load(open(sys.argv[2]))])
BS,K,N,i0=25,25,500,1000
def bc(x):
    o=x.copy()
    for b in range(0,N,BS): o[b:b+BS]-=x[b:b+BS].mean()
    return o
w=1/zp[i0:i0+N]**2; et=bc(np.log(w/w.sum()))
def eta_hat(cache_len):
    s=np.zeros(N); valid=np.ones(N,bool)
    for j in range(N):
        gj=zc[i0+j]; acc=0.0
        for d in range(1,K+1):
            for idx in (i0+j-d,i0+j+d):
                if 0<=idx<cache_len: acc+=np.log(abs(gj-zc[idx]))
                else: valid[j]=False
        s[j]=acc
    return -2*bc(s),valid
for label,L in (("R8A: Cache 1500 (damals)",1500),("heute: Cache 2055",2055)):
    eh,v=eta_hat(L); a,b=et[v],eh[v]
    s0=(a*b).sum()/(b*b).sum(); s1=np.polyfit(b,a,1)[0]; c=np.corrcoef(a,b)[0,1]
    print(f"{label:26s} gueltig {v.sum():3d}: corr {c:.4f} | Steigung durch Ursprung {s0:.4f} | polyfit mit Achsenabschnitt {s1:.4f}")
