#!/usr/bin/env python3
"""
chain_lab.py — Riemann-Nullstellen -> gekoppelte Feder-Masse-Kette (Jacobi-Matrix)

Pipeline (Route A):
  zeros     : erste N nichttriviale Nullstellen hochpraezise berechnen + cachen
  selftest  : RKPW gegen exakte Chebyshev-Gauss-Daten, Stieltjes-Gegenrechnung,
              Eigenwert-Roundtrip, Praezisions-Doppellauf
  build     : Jacobi-Koeffizienten (alpha_n, beta_n) fuer Ensembles:
              riemann | grid (starr, S=0) | poisson (seeds) | gue (seeds)
              Alle Ensembles teilen dieselbe glatte Dichte N̄(T) (Riemann-von-Mangoldt),
              unterscheiden sich nur in den Fluktuationen.
  analyze   : Trends, Residuen (gegen grid), FFT-Spektren, Primzahl-Sanity-Plot

Kern: inverses Eigenwertproblem fuer Jacobi-Matrizen via Gragg-Harrod RKPW
(Numer. Math. 44 (1984) 317-335; Portierung der OPQ-Routine lanczos.m).
Gewichte: uniform (TODO spaeter: w_i ~ 1/|zeta'(rho_i)|^2, de-Branges-motiviert).
"""
import argparse, json, os, time
import numpy as np
from mpmath import mp, mpf, zetazero

CACHE = "zeros_cache.json"
CHAINS = "chains.json"


# ---------------------------------------------------------------- zeros ----
def load_cache():
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            return json.load(f)
    return []


def phase_zeros(upto, dps=50):
    mp.dps = dps
    cache = load_cache()
    t0 = time.time()
    for k in range(len(cache) + 1, upto + 1):
        g = zetazero(k).imag
        cache.append(mp.nstr(g, 45, strip_zeros=False))
        if k % 25 == 0 or k == upto:
            with open(CACHE, "w") as f:
                json.dump(cache, f)
            print(f"  zero #{k}: {mp.nstr(g, 20)}  [{time.time()-t0:.1f}s]", flush=True)
    with open(CACHE, "w") as f:
        json.dump(cache, f)
    print(f"cached {len(cache)} zeros")


def get_zeros(n):
    cache = load_cache()
    assert len(cache) >= n, f"only {len(cache)} zeros cached, need {n} (run phase zeros)"
    return [mpf(s) for s in cache[:n]]


# ------------------------------------------------- smooth counting N̄ ------
def nbar(T):
    return T / (2 * mp.pi) * mp.log(T / (2 * mp.pi * mp.e)) + mpf(7) / 8


def nbar_inv(c, T0=None):
    """Loese nbar(T) = c fuer T > 2*pi*e (dort monoton wachsend).
    Optionaler Warmstart T0 (Newton); Fallback: Bisektion."""
    if T0 is not None and T0 > 20:
        T = mpf(T0)
        for _ in range(40):
            dT = -(nbar(T) - c) / (mp.log(T / (2 * mp.pi)) / (2 * mp.pi))
            Tn = T + dT
            if Tn < 20:
                break  # Newton laeuft aus dem Definitionsbereich -> Bisektion
            T = Tn
            if abs(dT) < mpf(10) ** (-mp.dps + 8):
                return T
    lo, hi = mpf(19), mpf(10) ** 6
    flo = nbar(lo) - c
    for _ in range(90):  # Bisektion als robuster Rahmen
        mid = (lo + hi) / 2
        if (nbar(mid) - c) * flo <= 0:
            hi = mid
        else:
            lo = mid
            flo = nbar(lo) - c
        if hi - lo < mpf(10) ** (-mp.dps + 8):
            break
    T = (lo + hi) / 2
    for _ in range(6):
        T = T - (nbar(T) - c) / (mp.log(T / (2 * mp.pi)) / (2 * mp.pi))
    return T


# ------------------------------------------------------------ RKPW ---------
def rkpw(nodes, weights):
    """Gragg-Harrod: Jacobi-Rekursionskoeffizienten aus diskretem Mass
    mu = sum_i weights[i] * delta(nodes[i]).
    Rueckgabe: alphas[0..M-1], betas[0..M-1]; betas[0] = Gesamtmasse.
    Jacobi-Matrix: Diagonale alphas, Nebendiagonale sqrt(betas[1:])."""
    M = len(nodes)
    p0 = [mpf(x) for x in nodes]
    p1 = [mpf(0)] * M
    p1[0] = mpf(weights[0])
    one, zero = mpf(1), mpf(0)
    for j in range(1, M):
        pn = mpf(weights[j])
        gam, sig, t = one, zero, zero
        xlam = mpf(nodes[j])
        for k in range(j + 1):
            rho = p1[k] + pn
            tmp = gam * rho
            tsig = sig
            if rho <= 0:
                gam, sig = one, zero
            else:
                gam = p1[k] / rho
                sig = pn / rho
            tk = sig * (p0[k] - xlam) - gam * t
            p0[k] = p0[k] - (tk - t)
            t = tk
            if sig <= 0:
                pn = tsig * p1[k]
            else:
                pn = t * t / sig
            p1[k] = tmp
    return p0, p1


def stieltjes(nodes, weights, N):
    """Unabhaengige Gegenrechnung: klassisches Stieltjes-Verfahren."""
    x = [mpf(v) for v in nodes]
    w = [mpf(v) for v in weights]
    M = len(x)
    beta0 = mp.fsum(w)
    alphas, betas = [], [beta0]
    p_prev = [mpf(0)] * M
    p_cur = [mpf(1)] * M
    s_prev = beta0
    for k in range(N):
        s0 = mp.fsum(w[i] * p_cur[i] ** 2 for i in range(M))
        s1 = mp.fsum(w[i] * x[i] * p_cur[i] ** 2 for i in range(M))
        a = s1 / s0
        alphas.append(a)
        if k >= 1:
            betas.append(s0 / s_prev)
        s_prev = s0
        if k < N - 1:
            b = betas[k] if k >= 1 else mpf(0)
            p_next = [(x[i] - a) * p_cur[i] - b * p_prev[i] for i in range(M)]
            p_prev, p_cur = p_cur, p_next
    return alphas, betas


# ------------------------------------------------------------ ensembles ----
def counts_to_nodes(counts):
    """Zaehlwerte c_i -> Knoten gamma_i = nbar^{-1}(c_i), affin auf [-1,1]."""
    gam = []
    prev = None
    for c in counts:
        prev = nbar_inv(c, T0=prev)
        gam.append(prev)
    lo, hi = gam[0], gam[-1]
    ctr, half = (hi + lo) / 2, (hi - lo) / 2
    x = [(g - ctr) / half for g in gam]
    return gam, x


def make_ensemble(name, N, seed=0):
    """Liefert Zaehlwerte c_1..c_N (alle mit glatter Dichte N̄)."""
    if name == "riemann":
        return None  # Knoten direkt aus echten Nullstellen
    if name == "grid":
        return [mpf(i) - mpf(1) / 2 for i in range(1, N + 1)]
    rng = np.random.default_rng(1000 + seed)
    if name == "poisson":
        u = np.sort(rng.uniform(0.0, float(N), size=N))
        return [mpf(float(v)) for v in u]
    if name == "gue":
        # Dumitriu-Edelman beta=2 Hermite-Tridiagonalensemble (exakt GUE-verteilt)
        from scipy.linalg import eigh_tridiagonal
        M = max(6 * N, 900)
        d = rng.normal(size=M) * np.sqrt(2.0)
        e = np.sqrt(rng.chisquare(2 * np.arange(M - 1, 0, -1)))
        ev = eigh_tridiagonal(d, e, eigvals_only=True)
        i0 = (M - N) // 2  # zentriertes Bulk-Fenster
        pad = 100
        win = ev[i0 - pad : i0 + N + pad]
        ranks = np.arange(i0 - pad, i0 + N + pad)
        coef = np.polyfit(win, ranks, 9)  # empirisches Unfolding
        unf = np.polyval(coef, ev[i0 : i0 + N])
        c = unf - unf[0] + 0.5  # Fensterlage -> c_1 ~ 1/2 wie beim Gitter
        return [mpf(float(v)) for v in c]
    raise ValueError(name)


def phase_build(N, dps=60, seeds=3):
    mp.dps = dps
    chains = {}
    t0 = time.time()

    def build_from_x(x):
        w = [mpf(1) / N] * N
        al, be = rkpw(x, w)
        b = [mp.sqrt(v) for v in be[1:]]
        return {
            "alpha": [mp.nstr(v, 30) for v in al],
            "b": [mp.nstr(v, 30) for v in b],
        }

    # Riemann
    gam = get_zeros(N)
    lo, hi = gam[0], gam[-1]
    ctr, half = (hi + lo) / 2, (hi - lo) / 2
    x = [(g - ctr) / half for g in gam]
    chains["riemann"] = build_from_x(x)
    chains["riemann"]["gamma_minmax"] = [mp.nstr(lo, 20), mp.nstr(hi, 20)]
    print(f"  riemann done [{time.time()-t0:.1f}s]", flush=True)

    # Kontrollen
    for name in ["grid", "poisson", "gue"]:
        nseeds = 1 if name == "grid" else seeds
        for s in range(nseeds):
            counts = make_ensemble(name, N, seed=s)
            _, x = counts_to_nodes(counts)
            key = name if name == "grid" else f"{name}_s{s}"
            chains[key] = build_from_x(x)
            print(f"  {key} done [{time.time()-t0:.1f}s]", flush=True)

    chains["_meta"] = {"N": N, "dps": dps, "weights": "uniform"}
    with open(f"chains_N{N}.json", "w") as f:
        json.dump(chains, f)
    print("chains written")


# ------------------------------------------------------------ analyze ------
def phase_analyze(N_req):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(f"chains_N{N_req}.json") as f:
        chains = json.load(f)
    N = chains["_meta"]["N"]
    sfx = f"_N{N}"

    def arr(key, field):
        return np.array([float(v) for v in chains[key][field]])

    cut = int(0.85 * N)  # oberes Ende: diskrete Randeffekte meiden
    b_grid = arr("grid", "b")
    a_grid = arr("grid", "alpha")

    ens_named = {
        "riemann": ["riemann"],
        "gue": [k for k in chains if k.startswith("gue_s")],
        "poisson": [k for k in chains if k.startswith("poisson_s")],
    }
    colors = {"riemann": "crimson", "gue": "steelblue", "poisson": "gray", "grid": "k"}

    # ---- Plot 1: Koeffizienten ----
    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    for grp, keys in ens_named.items():
        axes[0].plot(arr(keys[0], "b"), lw=0.9, color=colors[grp], label=grp, alpha=0.9)
        axes[1].plot(arr(keys[0], "alpha"), lw=0.9, color=colors[grp], alpha=0.9)
    axes[0].plot(b_grid, lw=1.2, color="k", ls="--", label="grid (S=0)")
    axes[1].plot(a_grid, lw=1.2, color="k", ls="--")
    axes[0].axhline(0.5, color="green", lw=0.6, ls=":")
    axes[0].set_ylabel(r"$b_n$ (Kopplung)")
    axes[1].set_ylabel(r"$\alpha_n$ (Eigenfrequenz$^2$-Shift)")
    axes[1].set_xlabel("n")
    axes[0].legend(fontsize=8)
    axes[0].set_title(f"Jacobi-Kette aus {N} Riemann-Nullstellen (uniforme Gewichte)")
    fig.tight_layout()
    fig.savefig(f"coefficients{sfx}.png", dpi=150)

    # ---- Residuen gegen Gitter ----
    res = {}
    for grp, keys in ens_named.items():
        res[grp] = [arr(k, "b") - b_grid for k in keys]

    fig, ax = plt.subplots(figsize=(9, 4))
    for grp in ["poisson", "gue", "riemann"]:
        for i, r in enumerate(res[grp]):
            ax.plot(
                r[:cut],
                lw=0.8,
                color=colors[grp],
                alpha=0.9 if grp == "riemann" else 0.45,
                label=grp if i == 0 else None,
            )
    ax.set_xlabel("n")
    ax.set_ylabel(r"$b_n - b_n^{\rm grid}$")
    ax.set_title("Fluktuationsanteil der Kopplungskonstanten")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"residuals{sfx}.png", dpi=150)

    # ---- FFT der Residuen ----
    fig, ax = plt.subplots(figsize=(9, 4.5))
    stats = {}
    for grp in ["poisson", "gue", "riemann"]:
        specs = []
        for r in res[grp]:
            r = r[:cut] - r[:cut].mean()
            win = np.hanning(len(r))
            P = np.abs(np.fft.rfft(r * win)) ** 2
            specs.append(P)
        P = np.mean(specs, axis=0)
        f = np.fft.rfftfreq(cut, d=1.0)
        ax.semilogy(f[1:], P[1:], lw=0.9, color=colors[grp], label=grp)
        stats[grp] = float(np.std(np.concatenate([r[:cut] for r in res[grp]])))
    ax.set_xlabel("Frequenz [Zyklen / Index n]")
    ax.set_ylabel(r"$|\widehat{\delta b}|^2$")
    ax.set_title("Leistungsspektren der Kopplungs-Fluktuationen")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(f"spectra{sfx}.png", dpi=150)

    # ---- Sanity: Primzahlen aus Nullstellen ----
    mp.dps = 30
    gam = np.array([float(g) for g in get_zeros(N)])
    xs = np.linspace(0.05, 3.2, 1600)
    F = np.abs(np.exp(1j * np.outer(xs, gam)).sum(axis=1))
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(xs, F, lw=0.9, color="navy")
    for m, lab in [(2, "2"), (3, "3"), (4, "4=2²"), (5, "5"), (7, "7"), (8, "8=2³"),
                   (9, "9=3²"), (11, "11"), (13, "13"), (16, "16"), (17, "17"), (19, "19"), (23, "23")]:
        ax.axvline(np.log(m), color="crimson", lw=0.6, ls=":")
        ax.text(np.log(m), ax.get_ylim()[1] * 0.95, lab, rotation=90,
                fontsize=7, ha="right", va="top", color="crimson")
    ax.set_xlabel(r"$x$")
    ax.set_ylabel(r"$|\sum_n e^{ix\gamma_n}|$")
    ax.set_title(f"Sanity-Check: Primzahlpotenzen als Resonanzen der {N} Nullstellen")
    fig.tight_layout()
    fig.savefig(f"primes_from_zeros{sfx}.png", dpi=150)

    # ---- CSV + Kennzahlen ----
    with open(f"chain_riemann{sfx}.csv", "w") as f:
        f.write("n,alpha_n,b_n\n")
        al = chains["riemann"]["alpha"]
        bb = chains["riemann"]["b"]
        for i in range(len(al)):
            f.write(f"{i},{al[i]},{bb[i] if i < len(bb) else ''}\n")

    print("std der b-Residuen (erste 85%):")
    for grp in ["riemann", "gue", "poisson"]:
        print(f"  {grp:8s}: {stats[grp]:.3e}")
    print(f"Verhaeltnis poisson/riemann: {stats['poisson']/stats['riemann']:.2f}")
    print(f"Verhaeltnis gue/riemann:     {stats['gue']/stats['riemann']:.2f}")


# ------------------------------------------------------------ selftest -----
def phase_selftest():
    print("== Test 1: Chebyshev-Gauss-Exaktheit (M=20, dps=50) ==")
    mp.dps = 50
    M = 20
    nodes = [mp.cos((2 * k - 1) * mp.pi / (2 * M)) for k in range(1, M + 1)]
    weights = [mp.pi / M] * M
    al, be = rkpw(nodes, weights)
    e_a = max(abs(a) for a in al)
    e_b0 = abs(be[0] - mp.pi)
    e_b1 = abs(be[1] - mpf(1) / 2)
    e_bk = max(abs(be[k] - mpf(1) / 4) for k in range(2, M))
    print(f"  max|alpha|={mp.nstr(e_a,3)}  |beta0-pi|={mp.nstr(e_b0,3)}  "
          f"|beta1-1/2|={mp.nstr(e_b1,3)}  max|betak-1/4|={mp.nstr(e_bk,3)}")

    print("== Test 2: RKPW vs. Stieltjes (Riemann N=60, dps=60) ==")
    mp.dps = 60
    gam = get_zeros(60)
    lo, hi = gam[0], gam[-1]
    x = [(g - (hi + lo) / 2) / ((hi - lo) / 2) for g in gam]
    w = [mpf(1) / 60] * 60
    al1, be1 = rkpw(x, w)
    al2, be2 = stieltjes(x, w, 60)
    d = max(max(abs(a - b) for a, b in zip(al1, al2)),
            max(abs(a - b) for a, b in zip(be1, be2)))
    print(f"  max diff = {mp.nstr(d, 3)}")

    print("== Test 3: Eigenwert-Roundtrip (N=40, dps=50) ==")
    mp.dps = 50
    gam = get_zeros(40)
    lo, hi = gam[0], gam[-1]
    x = [(g - (hi + lo) / 2) / ((hi - lo) / 2) for g in gam]
    al, be = rkpw(x, [mpf(1) / 40] * 40)
    J = mp.zeros(40)
    for i in range(40):
        J[i, i] = al[i]
        if i < 39:
            J[i, i + 1] = J[i + 1, i] = mp.sqrt(be[i + 1])
    ev = mp.eigsy(J, eigvals_only=True)
    ev = sorted(ev)
    d = max(abs(ev[i] - x[i]) for i in range(40))
    print(f"  max |eig - node| = {mp.nstr(d, 3)}")

    print("== Test 4: Praezisions-Doppellauf (N=60, dps=30 vs 90) ==")
    outs = []
    for dps in (30, 90):
        mp.dps = dps
        gam = get_zeros(60)
        lo, hi = gam[0], gam[-1]
        x = [(g - (hi + lo) / 2) / ((hi - lo) / 2) for g in gam]
        al, be = rkpw(x, [mpf(1) / 60] * 60)
        outs.append([mp.sqrt(v) for v in be[1:]])
    mp.dps = 90
    d = max(abs(mpf(mp.nstr(a, 25)) - b) for a, b in zip(outs[0], outs[1]))
    print(f"  max |b(30) - b(90)| = {mp.nstr(d, 3)}")


# ------------------------------------------------------------ main ---------
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["zeros", "selftest", "build", "analyze"])
    ap.add_argument("--upto", type=int, default=200)
    ap.add_argument("--N", type=int, default=200)
    ap.add_argument("--dps", type=int, default=60)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args()
    if args.phase == "zeros":
        phase_zeros(args.upto)
    elif args.phase == "selftest":
        phase_selftest()
    elif args.phase == "build":
        phase_build(args.N, dps=args.dps, seeds=args.seeds)
    elif args.phase == "analyze":
        phase_analyze(args.N)
