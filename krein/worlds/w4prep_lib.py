#!/usr/bin/env python3
"""Sprint W4-PREP -- gemeinsame Bausteine (Krein-Projekt, September 2026).

WAECHTER W1 (Praeregistrierungsgrenze): KEIN Skript liest einen Ordinatenindex > 1525.
Jede Ladefunktion prueft das per assert (HARD_MAX_ZERO = 1525, 1-basiert). Die
|zeta'|-Gewichte reichen bis #1500 (HARD_MAX_ZPRIME).

Fenster (1-basiert, N = 500):  W1 = #1-#500, W3 = #501-#1000, W2 = #1001-#1500.
Fuer eta_hat (K = 25 Nachbarn je Seite) braucht ein Fenster den Puffer #(lo-K)..#(hi+K);
W1 hat keinen linken Puffer -> Ersatzfenster W1' = #26-#525 (gekennzeichnet).

Definitionen (woertlich nach gue_fair.py / r10c_run.py / round7_window.py / README R8, R11):
  blockcenter(x): x minus Blockmittel, BS = 25
  eta_hat_j  = -2 * blockcenter( sum_{0<|k-j|<=K} log|gamma_j - gamma_k| )
  eta_j      = blockcenter( log w_j ),  w = 1/|zeta'(rho)|^2  (Normierung faellt in bc heraus)
  eta_prim_j = -2 * blockcenter( sum_{p^k<=200} cos(gamma_j log p^k)/(k p^{k/2}) )
  Saite: lam_i = (gamma_i/gamma_last)^2 (float-Ordinaten, dps 80, K3 aus R10C);
         total-mass-Gauge log m_r  UND  kanonische Gauge log(m_r/m_0)
  z: woertlich round7_window.phase_closure (d = std_r D, LOO-Null ueber permB-Seeds 700+s)
"""
import json, os
import numpy as np
from mpmath import mp, mpf

HARD_MAX_ZERO = 1525        # hoechster erlaubter Ordinatenindex (1-basiert)
HARD_MAX_ZPRIME = 1500
W4_FIRST = 1531             # erster W4-Index -- darf NIE gelesen werden
assert HARD_MAX_ZERO < W4_FIRST

BS, K, N = 25, 25, 500
CUT = int(0.85 * N)         # 425
NPERM = 32
HERE = os.path.dirname(os.path.abspath(__file__))
ZEROS_FILE = os.path.join(HERE, "zeros_cache_1525.json")
ZPRIME_FILE = os.path.join(HERE, "zprime_cache_1500.json")

WINDOWS = {"W1": (1, 500), "W3": (501, 1000), "W2": (1001, 1500), "W1s": (26, 525)}

_ZC = None
_ZP = None


def _zeros_all():
    global _ZC
    if _ZC is None:
        zc = json.load(open(ZEROS_FILE))
        assert len(zc) <= HARD_MAX_ZERO, f"W1-WAECHTER: Cache hat {len(zc)} > {HARD_MAX_ZERO} Eintraege"
        _ZC = zc
    return _ZC


def load_zeros_str(lo, hi):
    """Ordinaten #lo..#hi (1-basiert, inklusiv) als 45-stellige Strings. WAECHTER W1."""
    assert 1 <= lo <= hi, (lo, hi)
    assert hi <= HARD_MAX_ZERO, f"W1-WAECHTER verletzt: Index #{hi} > #{HARD_MAX_ZERO}"
    zc = _zeros_all()
    assert hi <= len(zc)
    return zc[lo - 1:hi]


def load_zeros(lo, hi):
    """Ordinaten #lo..#hi als float64. WAECHTER W1 (ueber load_zeros_str)."""
    return np.array([float(s) for s in load_zeros_str(lo, hi)])


def load_zprime(lo, hi):
    """|zeta'(rho_j)| fuer #lo..#hi (1-basiert). Harte Grenze #1500."""
    global _ZP
    assert 1 <= lo <= hi <= HARD_MAX_ZPRIME, f"zprime-Grenze verletzt: #{hi} > #{HARD_MAX_ZPRIME}"
    assert hi <= HARD_MAX_ZERO
    if _ZP is None:
        _ZP = json.load(open(ZPRIME_FILE))
        assert len(_ZP) == HARD_MAX_ZPRIME, len(_ZP)
    return np.array([float(s) for s in _ZP[lo - 1:hi]])


def window_ext(name):
    """(gext, g, zp, span): erweitertes Fenster mit K Puffer je Seite, Kern-Ordinaten, |zeta'| (Kern),
    1-basierte Spanne des gelesenen Bereichs."""
    lo, hi = WINDOWS[name]
    assert lo - K >= 1, f"{name}: kein linker Puffer (#{lo-K})"
    gext = load_zeros(lo - K, hi + K)
    zp = load_zprime(lo, hi)
    return gext, gext[K:K + N], zp, (lo - K, hi + K)


# ---------------------------------------------------------------- Felder
def blockcenter(x, bs=BS):
    x = np.asarray(x, float)
    o = x.copy()
    for b in range(0, len(x), bs):
        o[b:b + bs] -= x[b:b + bs].mean()
    return o


def blockmean(x, bs=BS):
    x = np.asarray(x, float)
    o = np.zeros_like(x)
    for b in range(0, len(x), bs):
        o[b:b + bs] = x[b:b + bs].mean()
    return o


def logdist_sum(gext, n=N, k=K):
    """S_j = sum_{d=1..k} log|g_j - g_{j-d}| + log|g_{j+d} - g_j|  fuer die mittleren n (vektorisiert)."""
    gext = np.asarray(gext, float)
    assert len(gext) == n + 2 * k
    s = np.zeros(n)
    for d in range(1, k + 1):
        s += np.log(np.abs(gext[k:k + n] - gext[k - d:k - d + n])) + \
             np.log(np.abs(gext[k + d:k + d + n] - gext[k:k + n]))
    return s


def eta_hat_from(gext, n=N, k=K):
    """WOERTLICH gue_fair.eta_hat_from (vektorisiert, identisch bis auf Summationsreihenfolge)."""
    return -2.0 * blockcenter(logdist_sum(gext, n, k))


def eta_hat_loop(gext, n=N, k=K):
    """Referenz: die Original-Schleife aus gue_fair.py (fuer den Identitaetsnachweis)."""
    s = np.zeros(n)
    for j in range(n):
        gj = gext[k + j]
        acc = 0.0
        for d in range(1, k + 1):
            acc += np.log(abs(gj - gext[k + j - d])) + np.log(abs(gj - gext[k + j + d]))
        s[j] = acc
    return -2.0 * blockcenter(s)


def eta_from_zprime(zp):
    w = 1.0 / np.asarray(zp, float) ** 2
    w = w / w.sum()
    return blockcenter(np.log(w))


def prime_terms(X=200):
    """[(k log p, 1/(k p^{k/2}))] fuer p^k <= X -- R11 inline-Code, 60 Terme bei X = 200."""
    from sympy import primerange
    terms = []
    for p in primerange(2, X + 1):
        kk = 1
        while p ** kk <= X:
            terms.append((kk * np.log(p), 1.0 / (kk * p ** (kk / 2))))
            kk += 1
    return terms


def eta_prim_from(g, terms=None, X=200):
    """eta_prim = -2 * bc( sum_terms amp * cos(gamma * omega) )  (R11)."""
    if terms is None:
        terms = prime_terms(X)
    g = np.asarray(g, float)
    s = np.zeros(len(g))
    for om, amp in terms:
        s += amp * np.cos(g * om)
    return -2.0 * blockcenter(s)


# ---------------------------------------------------------------- glatte Dichte
def nbar_f(T):
    T = np.asarray(T, float)
    return T / (2 * np.pi) * np.log(T / (2 * np.pi * np.e)) + 7.0 / 8.0


def rhobar_f(T):
    return np.log(np.asarray(T, float) / (2 * np.pi)) / (2 * np.pi)


def nbar_inv_f(c, T0=None):
    """float-Newton fuer nbar(T) = c (T > 2 pi e)."""
    c = float(c)
    T = 2 * np.pi * np.exp(1.0) * 2 if T0 is None else float(T0)
    for _ in range(60):
        dT = -(nbar_f(T) - c) / rhobar_f(T)
        T += dT
        if abs(dT) < 1e-12:
            break
    return T


# ---------------------------------------------------------------- Regression
def ols(y, x):
    """y ~ a + b x: (Steigung, Achse, corr, R2)."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    b, a = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    yhat = a + b * x
    R2 = 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return float(b), float(a), float(r), float(R2)


def ols_multi(y, X):
    """y ~ 1 + X (Spalten): (Koeffizienten, R2)."""
    X = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in X])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    yhat = X @ beta
    R2 = 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return beta, float(R2)


# ---------------------------------------------------------------- Saiten (dps 80)
def string_profiles_both_gauges(g, w, dps=80):
    """log m_r (total-mass) und log(m_r/m_0) (kanonisch) fuer Knoten lam=(g/g_last)^2, Gewichte w.
    K3 (R10C): lam aus float-Ordinaten bei mp.dps = 80. Rueckgabe zusaetzlich sum m (Kontrolle)."""
    from string_lab import measure_to_string
    mp.dps = dps
    g = np.asarray(g, float)
    n = len(g)
    lam = [(mpf(float(g[i])) / mpf(float(g[-1]))) ** 2 for i in range(n)]
    v = [mpf(float(x)) for x in w]
    t = mp.fsum(v)
    l, m, *_ = measure_to_string(lam, [x / t for x in v], dps=dps)
    tm = np.array([float(mp.log(x)) for x in m])
    can = np.array([float(mp.log(x / m[0])) for x in m])
    return tm, can, float(mp.fsum(m))


def zstat(x, B, cut=CUT):
    """WOERTLICH round7_window.phase_closure: d = std_r(D), LOO-Null ueber die permB-Seeds."""
    xz, Bc = x[:cut], B[:, :cut]
    n = Bc.shape[0]
    d = np.std(xz - Bc.mean(0))
    loo = np.array([np.std(Bc[j] - np.delete(Bc, j, 0).mean(0)) for j in range(n)])
    return (d - loo.mean()) / loo.std(ddof=1), d, loo, int((d > loo).sum())


def drift_profile(x, B, cut=CUT):
    return (x - B.mean(0))[:cut]


def block_permute(rng, n=N, bs=BS):
    """WOERTLICH round3_build.block_permute."""
    idx = np.arange(n)
    for s in range(0, n, bs):
        seg = idx[s:s + bs].copy()
        rng.shuffle(seg)
        idx[s:s + bs] = seg
    return idx


def world_profiles(g, w, nperm=NPERM, seed0=700, dps=80, log=None):
    """Echte Paarung + nperm Blockpermutationen (Seeds seed0+s), beide Gauges."""
    import time
    t0 = time.time()
    tm0, can0, s0 = string_profiles_both_gauges(g, w, dps)
    Btm, Bcan = [], []
    for s in range(nperm):
        rng = np.random.default_rng(seed0 + s)
        p = block_permute(rng, len(w), BS)
        a, b, _ = string_profiles_both_gauges(g, w[p], dps)
        Btm.append(a); Bcan.append(b)
        if log and (s + 1) % 8 == 0:
            print(f"    {log}: permB {s+1}/{nperm} [{time.time()-t0:.0f}s]", flush=True)
    return tm0, can0, np.array(Btm), np.array(Bcan), s0


# ---------------------------------------------------------------- Spektralkennzahlen (R10C D7, rekonstruiert)
def within_block_autocorr(x, lag, bs=BS):
    """Autokorrelation bei lag, nur Paare innerhalb eines Blocks, gepoolt ueber Bloecke:
    rho_k = mean_{Paare}(x_i x_{i+k}) / mean(x^2).  Reproduziert R10C D7 (zeta: 0.416/-0.265/-0.196/+0.214)."""
    x = np.asarray(x, float)
    num = 0.0; npair = 0; den = 0.0; npt = 0
    for b in range(0, len(x), bs):
        xb = x[b:b + bs]
        if lag < len(xb):
            num += (xb[:-lag] * xb[lag:]).sum(); npair += len(xb) - lag
        den += (xb * xb).sum(); npt += len(xb)
    return (num / npair) / (den / npt)


def dct_lowfrac(x, nmodes=3, bs=BS):
    """Varianzanteil der nmodes niedrigsten DCT-II-Moden (Mode 0 = Blockmittel ausgelassen), gepoolt."""
    from scipy.fft import dct
    x = np.asarray(x, float)
    low = 0.0; tot = 0.0
    for b in range(0, len(x), bs):
        xb = x[b:b + bs] - x[b:b + bs].mean()
        c = dct(xb, type=2, norm="ortho")
        low += (c[1:1 + nmodes] ** 2).sum()
        tot += (c[1:] ** 2).sum()
    return low / tot


def excess_kurtosis(x):
    x = np.asarray(x, float); x = x - x.mean()
    return float((x ** 4).mean() / (x ** 2).mean() ** 2 - 3.0)


def spectral_summary(eta):
    return dict(rho1=float(within_block_autocorr(eta, 1)), rho2=float(within_block_autocorr(eta, 2)),
                rho5=float(within_block_autocorr(eta, 5)), rho10=float(within_block_autocorr(eta, 10)),
                lowfrac=float(dct_lowfrac(eta)), kurt=excess_kurtosis(eta))
