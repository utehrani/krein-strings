#!/usr/bin/env python3
"""Sprint W4 -- gemeinsame Bausteine mit Index-Guard (Krein-Projekt, September 2026).

WAECHTER W2 (PREREG_W4 par.6, Startprompt par.0 Regel 2): KEIN Skript liest je einen
Ordinatenindex > 2055. Jede Ladefunktion prueft das per assert, BEVOR sie eine Datei oeffnet
(die Negativprobe feuert daher auch vor der Oeffnung). |zeta'|-Gewichte: hoechstens #2030.

Fenster (1-basiert, N = 500):  W3 = #501-#1000, W2 = #1001-#1500, W4 = #1531-#2030.
Puffer K = 25:  W4 liest #1506-#2055 (#2031-#2055 nur als Nachbarn, PREREG par.1).

Alle Feld-, Saiten- und Statistikfunktionen werden WOERTLICH aus w4prep_lib importiert
(sha256 52b7f952c1945f40, W4-PREP-Referenz); nur die Ladefunktionen sind neu (Guard 2055).
"""
import json, os
import numpy as np
from w4prep_lib import (BS, K, N, CUT, NPERM, blockcenter, blockmean, logdist_sum, eta_hat_from,
                        eta_hat_loop, eta_from_zprime, prime_terms, eta_prim_from, nbar_f, rhobar_f,
                        nbar_inv_f, ols, ols_multi, string_profiles_both_gauges, zstat, drift_profile,
                        block_permute, world_profiles, within_block_autocorr, dct_lowfrac,
                        excess_kurtosis, spectral_summary)

HARD_MAX_ZERO = 2055          # hoechster erlaubter Ordinatenindex (1-basiert) -- W4-Puffer-Ende
HARD_MAX_ZPRIME = 2030        # hoechster erlaubter |zeta'|-Index (W4-Kern-Ende)
HERE = os.path.dirname(os.path.abspath(__file__))
ZEROS_FILE = os.path.join(HERE, "zeros_cache_2055.json")
ZPRIME_FILE = os.path.join(HERE, "zprime_cache_2030.json")

WINDOWS = {"W3": (501, 1000), "W2": (1001, 1500), "W4": (1531, 2030)}
MAX_READ = {"zeros": 0, "zprime": 0}          # protokolliert den hoechsten tatsaechlich gelesenen Index

_ZC = None
_ZP = None


def _zeros_all():
    global _ZC
    if _ZC is None:
        zc = json.load(open(ZEROS_FILE))
        assert len(zc) <= HARD_MAX_ZERO, f"W2-WAECHTER: Cache hat {len(zc)} > {HARD_MAX_ZERO} Eintraege"
        _ZC = zc
    return _ZC


def load_zeros_str(lo, hi):
    """Ordinaten #lo..#hi (1-basiert, inklusiv) als 45-stellige Strings. WAECHTER W2 (assert vor Dateizugriff)."""
    assert 1 <= lo <= hi, (lo, hi)
    assert hi <= HARD_MAX_ZERO, f"W2-WAECHTER verletzt: Index #{hi} > #{HARD_MAX_ZERO}"
    zc = _zeros_all()
    assert hi <= len(zc)
    MAX_READ["zeros"] = max(MAX_READ["zeros"], hi)
    return zc[lo - 1:hi]


def load_zeros(lo, hi):
    return np.array([float(s) for s in load_zeros_str(lo, hi)])


def load_zprime_str(lo, hi):
    """|zeta'(rho_j)| fuer #lo..#hi als Strings. Harte Grenze #2030 (assert vor Dateizugriff)."""
    global _ZP
    assert 1 <= lo <= hi, (lo, hi)
    assert hi <= HARD_MAX_ZPRIME, f"zprime-WAECHTER verletzt: #{hi} > #{HARD_MAX_ZPRIME}"
    if _ZP is None:
        zp = json.load(open(ZPRIME_FILE))
        assert len(zp) <= HARD_MAX_ZPRIME, len(zp)
        _ZP = zp
    assert hi <= len(_ZP)
    MAX_READ["zprime"] = max(MAX_READ["zprime"], hi)
    return _ZP[lo - 1:hi]


def load_zprime(lo, hi):
    return np.array([float(s) for s in load_zprime_str(lo, hi)])


def window_ext(name):
    """(gext, g, zp, span): Fenster mit K Puffer je Seite (wie w4prep_lib.window_ext, Guard 2055)."""
    lo, hi = WINDOWS[name]
    assert lo - K >= 1 and hi + K <= HARD_MAX_ZERO, f"{name}: Puffer #{lo-K}..#{hi+K} ausserhalb"
    gext = load_zeros(lo - K, hi + K)
    zp = load_zprime(lo, hi)
    return gext, gext[K:K + N], zp, (lo - K, hi + K)


def guard_report():
    return f"hoechster gelesener Index: Ordinaten #{MAX_READ['zeros']} (Grenze #{HARD_MAX_ZERO}), |zeta'| #{MAX_READ['zprime']} (Grenze #{HARD_MAX_ZPRIME})"
