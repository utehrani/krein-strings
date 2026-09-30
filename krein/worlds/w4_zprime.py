#!/usr/bin/env python3
"""Sprint W4 -- |zeta'(rho_n)| fuer #1501-#2030 (Verfahren zprime.py: mp.dps = 45, zeta(1/2+i gamma, derivative=1),
mp.nstr(v, 35); Ordinate = 45-Stellen-String des Caches). Basis: zprime_cache_1500.json (Strings unveraendert uebernommen).
Herkunftsprobe: #1, #500, #999, #1000 zeichengenau (zprime.py-Abschnitt des Basis-Caches); #1001-#1500 (anderes, nicht
ueberliefertes Verfahren, 45 Stellen) float64-identisch an 25 Stichproben. #1501-#1530 werden nur fuer die Index-Ausrichtung
berechnet und von KEINER W4-Statistik benutzt (W4-Kern #1531-#2030).
WAECHTER: Ordinaten nur ueber w4_lib (<= #2055); |zeta'| wird fuer keinen Index > 2030 berechnet.
Kreuzcheck wie zprime.py: |zeta'| gegen |Z'| (Riemann-Siegel, siegelz derivative=1) an 15 Stichproben (random.seed(3))."""
import json, random, hashlib, time
from mpmath import mp, mpf, zeta, siegelz
import w4_lib as L
HARD_MAX_ZP = 2030
mp.dps = 45
zc = L.load_zeros_str(1, HARD_MAX_ZP)
base = json.load(open("zprime_cache_1500.json")); assert len(base) == 1500
def zp(k):
    assert 1 <= k <= HARD_MAX_ZP
    return mp.nstr(abs(zeta(mpf('0.5') + 1j * mpf(zc[k - 1]), derivative=1)), 35, strip_zeros=False)
t0 = time.time()
for k in (1, 500, 999, 1000):
    s = zp(k); print(f"  Herkunftsprobe #{k}: neu {s} | cache {base[k-1]} | zeichengleich {s == base[k-1]}"); assert s == base[k-1]
random.seed(2026); nf = 0
for k in sorted(random.sample(range(1001, 1501), 25)):
    nf += float(zp(k)) == float(base[k - 1])
print(f"  Herkunftsprobe #1001-#1500 (fremdes Verfahren, 45 Stellen): float64-identisch {nf}/25"); assert nf == 25
out = list(base)
for k in range(1501, HARD_MAX_ZP + 1):
    out.append(zp(k))
assert len(out) == HARD_MAX_ZP
random.seed(3); worst = mpf(0)
for k in random.sample(range(1530, HARD_MAX_ZP), 15):
    worst = max(worst, abs(mpf(out[k]) - abs(siegelz(mpf(zc[k]), derivative=1))))
print(f"  Kreuzcheck |zeta'| vs |Z'| an 15 Stichproben aus #1531-#2030: max diff = {mp.nstr(worst, 3)}")
vals = [float(s) for s in out[1530:2030]]
print(f"  W4-Kern: min |zeta'| {min(vals):.4f}  max {max(vals):.2f}  (alle > 0: {min(vals) > 0})  [{time.time()-t0:.0f}s]")
json.dump(out, open("zprime_cache_2030.json", "w"))
print("zprime_cache_2030.json geschrieben:", len(out), "Eintraege; sha256", hashlib.sha256(open("zprime_cache_2030.json", "rb").read()).hexdigest())
print("  " + L.guard_report())
