#!/usr/bin/env python3
"""krein_world_w4.py -- zeta-Welt des Fensters #1531-#2030 (eta_hat-Gewichte), Nachbau fuer Z2.

Wiederverwendet WOERTLICH die Bausteine von r10c_run.py (eta_hat_from, profiles, save_world,
report) -- nur die Cache-Datei (zeros_cache_2055.json) und der Fensterstart (#1531) wechseln.
Design identisch zu r10c_run.py zeta: K = BS = 25, N = 500, cut = 425, permB-Seeds 700+s,
dps 80, beide Gauges. Ausgabe: worlds/zeta_etahat_W4.npz (Felder gext, eta, w, tm, can, Btm, Bcan).
Aufruf: python3 krein_world_w4.py
"""
import json, numpy as np
import r10c_run as R

ZEROS = "zeros_cache_2055.json"
I0 = 1530                      # 0-basiert: Index 1530 = Nullstelle #1531
zc = json.load(open(ZEROS))
lo, hi = I0 - R.K, I0 + R.N + R.K          # 1505 .. 2055 (exklusiv) -> #1506 .. #2055
assert hi <= len(zc) == 2055, len(zc)
gext = np.array([float(v) for v in zc[lo:hi]]); assert len(gext) == R.N + 2 * R.K
g = gext[R.K:R.K + R.N]
eta = R.eta_hat_from(gext)
w = np.exp(eta); w /= w.sum()
name = "zeta_etahat_W4"
print(f"[{name}] Ordinaten #{lo+1}-#{hi} gelesen (Kern #{I0+1}-#{I0+R.N})", flush=True)
tm0, can0, Btm, Bcan, summ = R.profiles(g, w, name)
R.save_world(name, gext=gext, eta=eta, w=w, tm=tm0, can=can0, Btm=Btm, Bcan=Bcan,
             span=np.array((lo + 1, hi)), summ=summ)
R.report(name, eta, w, tm0, can0, Btm, Bcan, summ)
