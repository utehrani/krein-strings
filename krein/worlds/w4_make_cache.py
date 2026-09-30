#!/usr/bin/env python3
"""Sprint W4 -- OEFFNUNG: Cache-Erweiterung Ordinaten #1526-#2055 (PREREG_W4 par.1 (3), Startprompt Schritt 2).
Verfahren identisch zu r10c_make_cache.py / chain_lab.phase_zeros: mp.dps = 50, zetazero(k).imag,
mp.nstr(g, 45, strip_zeros=False). Basis: zeros_cache_1525.json (kanonisch, R10C-Fassung, sha256 a7a11053...).
WAECHTER W2: HARTE OBERGRENZE k <= 2055. Kein Index > 2055 wird je berechnet.
Fortsetzbar (Vordergrund-Bloecke, Lehre B8): Zwischenstand in zeros_ext_partial.json nach jeder Nullstelle.
Aufruf:  python3 w4_make_cache.py          (wiederholen, bis 'zeros_cache_2055.json geschrieben' erscheint)
"""
import json, os, time, hashlib, datetime
from mpmath import mp, zetazero

HARD_MAX = 2055
assert HARD_MAX == 2055
BASE, PART, OUTF = "zeros_cache_1525.json", "zeros_ext_partial.json", "zeros_cache_2055.json"
BUDGET = float(os.environ.get("BUDGET_S", "240"))
mp.dps = 50
src = json.load(open(BASE))
assert len(src) == 1525, len(src)
assert hashlib.sha256(open(BASE, "rb").read()).hexdigest().startswith("a7a11053b3726c94")

t0 = time.time()
if not os.path.exists(PART):
    print(f"=== OEFFNUNG W4 · {datetime.datetime.now(datetime.timezone.utc).isoformat()} ===", flush=True)
    # Herkunftsprobe: Verfahren muss vorhandene Cache-Eintraege zeichengenau reproduzieren
    for k in (1, 1000, 1499, 1500, 1525):
        assert k <= HARD_MAX
        s = mp.nstr(zetazero(k).imag, 45, strip_zeros=False)
        ok = (s == src[k - 1])
        print(f"  Herkunftsprobe #{k}: neu {s}  cache {src[k-1]}  identisch={ok}", flush=True)
        assert ok, "Cache-Herkunftsprobe fehlgeschlagen -> STOPP"
    json.dump([], open(PART, "w"))
ext = json.load(open(PART))
k = 1526 + len(ext)
while k <= HARD_MAX and time.time() - t0 < BUDGET:
    assert k <= HARD_MAX
    ext.append(mp.nstr(zetazero(k).imag, 45, strip_zeros=False))
    json.dump(ext, open(PART, "w"))
    if k % 25 == 0 or k in (1526, 1531, 2030, 2031, HARD_MAX):
        print(f"  zero #{k}: {ext[-1][:26]}  [{time.time()-t0:.0f}s]", flush=True)
    k += 1
print(f"  Stand: {1525 + len(ext)} / {HARD_MAX}", flush=True)
if 1525 + len(ext) == HARD_MAX:
    out = list(src) + ext
    assert len(out) == HARD_MAX
    v = [mp.mpf(s) for s in out]
    assert all(v[i] < v[i + 1] for i in range(len(v) - 1)), "Ordnung verletzt"
    json.dump(out, open(OUTF, "w"))
    print(f"{OUTF} geschrieben: {len(out)} Eintraege, hoechster Index #{len(out)}")
    print("sha256:", hashlib.sha256(open(OUTF, "rb").read()).hexdigest())
