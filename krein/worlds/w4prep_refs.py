#!/usr/bin/env python3
"""Sprint W4-PREP -- Referenzimplementierungen A1 (Hadamard), A2 (GHK), A4 (theta) + Baender (B).

Definitionen: README R8 (Hadamard), R11 (GHK, inline-Code), R17 (theta) -- Auszuege W4PREP_README_Auszuege.md.
Fenster: W2 = #1001-#1500 (Anker), W3 = #501-#1000, W1' = #26-#525 (W1 ohne linken Puffer nicht definiert).
Bootstrap: Superbloecke zu SB = 2 Bloecken (50 Nullstellen, 10 Einheiten je Fenster), Ziehen mit
Zuruecklegen, NBOOT = 2000, Seed 4000 (PREP-Seedraum, siehe Report F).

Aufruf:  python3 w4prep_refs.py   -> Konsole + w4prep_refs.json
WAECHTER W1: alle Ordinaten ueber w4prep_lib (assert <= #1525).
"""
import json, time
import numpy as np
from scipy.optimize import brentq
from w4prep_lib import (BS, K, N, window_ext, load_zeros, load_zprime, eta_hat_from, eta_from_zprime,
                        eta_prim_from, prime_terms, blockcenter, ols, ols_multi, HARD_MAX_ZERO)

NBOOT, SEED_BOOT, SB = 2000, 4000, 2       # SB = Bloecke je Superblock
NFAKE, SEED_FAKE = 200, 5000
WINS = ["W2", "W3", "W1s"]
R = {}


def superblock_bootstrap(stat, arrays, nboot=NBOOT, seed=SEED_BOOT, sb=SB * BS):
    """stat(*resampled arrays) -> Zahl; Superbloecke der Laenge sb (alle arrays gleich lang, Laenge % sb == 0)."""
    n = len(arrays[0]); nb = n // sb
    rng = np.random.default_rng(seed)
    out = np.empty(nboot)
    idx_blocks = [np.arange(b * sb, (b + 1) * sb) for b in range(nb)]
    for i in range(nboot):
        pick = rng.integers(0, nb, size=nb)
        idx = np.concatenate([idx_blocks[p] for p in pick])
        out[i] = stat(*[a[idx] for a in arrays])
    return out


def summarize(name, vals_by_win, boot=None, anchor=None):
    ws = list(vals_by_win)
    v = np.array([vals_by_win[w] for w in ws])
    line = f"  {name:34s} " + "  ".join(f"{w}={vals_by_win[w]:+.4f}" for w in ws)
    line += f"  | 3-Fenster: mean {v.mean():+.4f} std(ddof1) {v.std(ddof=1):.4f}"
    if boot is not None:
        line += f"  | Boot(W2): std {boot.std(ddof=1):.4f} 2.5/97.5% [{np.percentile(boot,2.5):+.4f},{np.percentile(boot,97.5):+.4f}]"
    if anchor is not None:
        line += f"  | Anker {anchor}"
    print(line)
    d = dict(values={w: float(vals_by_win[w]) for w in ws}, win_mean=float(v.mean()), win_std=float(v.std(ddof=1)))
    if boot is not None:
        d.update(boot_std=float(boot.std(ddof=1)), boot_q=[float(np.percentile(boot, q)) for q in (2.5, 16, 50, 84, 97.5)])
    if anchor is not None:
        d["anchor"] = anchor
    return d


# ================================================================ A1 Hadamard
print("=" * 100)
print("A1 HADAMARD-LOKALFORMEL  eta = bc(log w), w = 1/|zeta'|^2;  eta_hat = -2 bc(sum_{0<|k-j|<=25} log|g_j-g_k|)")
t0 = time.time()
fields = {}
for win in WINS:
    gext, g, zp, span = window_ext(win)
    eta = eta_from_zprime(zp)
    eh = eta_hat_from(gext)
    fields[win] = dict(g=g, gext=gext, zp=zp, eta=eta, eh=eh)
    b, a, r, R2 = ols(eta, eh)
    print(f"  {win}: gelesen #{span[0]}-#{span[1]}  corr={r:.4f}  Steigung(eta~eta_hat)={b:.4f}  R2={R2:.4f}  "
          f"sigma(eta)={eta.std():.4f} sigma(eta_hat)={eh.std():.4f}")
    fields[win].update(corr=r, slope=b, R2=R2)
boot_c = superblock_bootstrap(lambda x, y: np.corrcoef(x, y)[0, 1], [fields["W2"]["eta"], fields["W2"]["eh"]])
boot_s = superblock_bootstrap(lambda x, y: np.polyfit(y, x, 1)[0], [fields["W2"]["eta"], fields["W2"]["eh"]])
R["A1_hadamard"] = dict(
    corr=summarize("corr(eta, eta_hat)", {w: fields[w]["corr"] for w in WINS}, boot_c, "hadamard_local_corr 0.996 (W2), 0.987 (W3)"),
    slope=summarize("Steigung eta ~ eta_hat", {w: fields[w]["slope"] for w in WINS}, boot_s, "1.014 (W2), 0.962 (W3)"),
    R2={w: fields[w]["R2"] for w in WINS},
    boot=dict(nboot=NBOOT, seed=SEED_BOOT, superblock=SB * BS))
# Fisher-z Skala fuer corr nahe 1
fz = lambda r: np.arctanh(r)
zc = {w: fz(fields[w]["corr"]) for w in WINS}
print(f"  Fisher-z: " + "  ".join(f"{w}={zc[w]:.3f}" for w in WINS) + f"  | Boot std(z) = {fz(boot_c).std(ddof=1):.4f}")
R["A1_hadamard"]["fisher_z"] = dict(values={w: float(zc[w]) for w in WINS}, boot_std=float(fz(boot_c).std(ddof=1)))
# Negativkontrolle R8: globale Permutation der eta_hat-Zuordnung -> corr ~ 0
rng = np.random.default_rng(1)
print(f"  Negativkontrolle (W2, eta_hat blockweise permutiert): corr = "
      f"{np.corrcoef(fields['W2']['eta'], fields['W2']['eh'][np.concatenate([b*BS+rng.permutation(BS) for b in range(N//BS)])])[0,1]:+.4f}")
print(f"  [{time.time()-t0:.1f}s]")

# ================================================================ A2 GHK
print("=" * 100)
print("A2 GHK-BRUECKE  eta_prim = -2 bc(sum_{p^k<=200} cos(g log p^k)/(k p^{k/2})), 60 Terme")
t0 = time.time()
terms = prime_terms(200)
assert len(terms) == 60, len(terms)
ghk = {}
for win in WINS:
    f = fields[win]
    ep = eta_prim_from(f["g"], terms)
    f["ep"] = ep
    b1, _, r1, R2_1 = ols(f["eta"], ep)            # eta ~ eta_prim allein
    b2, _, r2, R2_2 = ols(f["eh"], ep)             # eta_hat ~ eta_prim
    _, R2_gap = ols(f["eta"], f["eh"])[3], ols(f["eta"], f["eh"])[3]
    beta, R2_full = ols_multi(f["eta"], [f["eh"], ep])
    dR2 = R2_full - R2_gap
    ghk[win] = dict(corr_eta_prim=r1, slope_eta_prim=b1, corr_gap_prim=r2, slope_gap_prim=b2,
                    R2_gap=R2_gap, R2_full=R2_full, dR2=dR2, beta_prim_partial=float(beta[2]))
    print(f"  {win}: corr(eta,eta_prim)={r1:.4f} Steig.={b1:.4f} | corr(eta_hat,eta_prim)={r2:.4f} Steig.={b2:.4f} | "
          f"R2(eta~eta_hat)={R2_gap:.4f} R2(+eta_prim)={R2_full:.4f} dR2={dR2:.2e} beta_prim={beta[2]:+.4f}")
R["A2_ghk"] = dict(
    corr_eta_prim=summarize("corr(eta, eta_prim)", {w: ghk[w]["corr_eta_prim"] for w in WINS},
                            superblock_bootstrap(lambda x, y: np.corrcoef(x, y)[0, 1], [fields["W2"]["eta"], fields["W2"]["ep"]]),
                            "ghk_bridge_match 0.91"),
    slope_eta_prim=summarize("Steigung eta ~ eta_prim", {w: ghk[w]["slope_eta_prim"] for w in WINS},
                             superblock_bootstrap(lambda x, y: np.polyfit(y, x, 1)[0], [fields["W2"]["eta"], fields["W2"]["ep"]]),
                             "0.77 (W2) / 0.79 (W3)"),
    corr_gap_prim=summarize("corr(eta_hat, eta_prim)", {w: ghk[w]["corr_gap_prim"] for w in WINS},
                            superblock_bootstrap(lambda x, y: np.corrcoef(x, y)[0, 1], [fields["W2"]["eh"], fields["W2"]["ep"]]),
                            "0.915 (W2) / 0.913 (W3)"),
    slope_gap_prim=summarize("Steigung eta_hat ~ eta_prim", {w: ghk[w]["slope_gap_prim"] for w in WINS}, None, "0.75 (W2) / 0.81 (W3)"),
    dR2={w: ghk[w]["dR2"] for w in WINS}, R2_gap={w: ghk[w]["R2_gap"] for w in WINS})

# Fake-p-Kontrolle: zwei Definitionen (Original-Definition nicht im Auszug -> Holschuld, siehe Report)
from sympy import primerange
primes = list(primerange(2, 201))
nonprimes = np.array([q for q in range(2, 201) if q not in set(primes)])


def fake_terms_a(rng):
    """(F-a) Fake-Primzahlen: 46 verschiedene Nicht-Primzahlen aus 2..200, Potenzstruktur q^k<=200, Amplitude 1/(k q^{k/2})."""
    qs = rng.choice(nonprimes, size=len(primes), replace=False)
    t = []
    for q in qs:
        kk = 1
        while q ** kk <= 200:
            t.append((kk * np.log(q), 1.0 / (kk * q ** (kk / 2)))); kk += 1
    return t


def fake_terms_b(rng):
    """(F-b) Frequenz-Scramble: 60 Frequenzen U(log 2, log 200), Amplituden der echten Terme unveraendert."""
    om = rng.uniform(np.log(2), np.log(200), size=len(terms))
    return [(o, amp) for o, (_, amp) in zip(om, terms)]


rank = {}
for win in ("W2", "W3", "W1s"):
    f = fields[win]
    real = dict(corr=ghk[win]["corr_eta_prim"], dR2=ghk[win]["dR2"], corr_gap=ghk[win]["corr_gap_prim"])
    rank[win] = {}
    for fname, ffun in (("F-a fake-p", fake_terms_a), ("F-b scramble", fake_terms_b)):
        cs, ds, cg = [], [], []
        for s in range(NFAKE):
            rng = np.random.default_rng(SEED_FAKE + s)
            ft = ffun(rng)
            epf = eta_prim_from(f["g"], ft)
            cs.append(np.corrcoef(f["eta"], epf)[0, 1])
            cg.append(np.corrcoef(f["eh"], epf)[0, 1])
            ds.append(ols_multi(f["eta"], [f["eh"], epf])[1] - ghk[win]["R2_gap"])
        cs, ds, cg = np.array(cs), np.array(ds), np.array(cg)
        rk = dict(corr_above=int((cs >= real["corr"]).sum()), dR2_above=int((ds >= real["dR2"]).sum()),
                  corr_gap_above=int((cg >= real["corr_gap"]).sum()),
                  fake_corr_max=float(cs.max()), fake_corr_absmax=float(np.abs(cs).max()),
                  fake_dR2_max=float(ds.max()), fake_dR2_mean=float(ds.mean()), fake_corr_gap_max=float(cg.max()))
        rank[win][fname] = rk
        print(f"  {win} {fname:13s}: #Fakes >= echt -- corr(eta,.): {rk['corr_above']}/{NFAKE} (max {rk['fake_corr_max']:+.3f}, |max| {rk['fake_corr_absmax']:.3f})  "
              f"dR2: {rk['dR2_above']}/{NFAKE} (max {rk['fake_dR2_max']:.1e}, mean {rk['fake_dR2_mean']:.1e}; echt {real['dR2']:.1e})  "
              f"corr(eta_hat,.): {rk['corr_gap_above']}/{NFAKE} (max {rk['fake_corr_gap_max']:+.3f})")
R["A2_ghk"]["fake_rank"] = rank
R["A2_ghk"]["fake"] = dict(nfake=NFAKE, seed=SEED_FAKE, defs=["F-a: 46 Nicht-Primzahlen aus 2..200 mit Potenzstruktur",
                                                              "F-b: 60 Frequenzen U(log2, log200), Amplituden unveraendert"])
print(f"  [{time.time()-t0:.1f}s]")

# ================================================================ A4 theta
print("=" * 100)
print("A4 THETA  mu_j = Nullstellen von W(z) = sum w_i/(lam_i - z) in (lam_j, lam_{j+1}); theta_j = (mu_j-lam_j)/(lam_{j+1}-lam_j)")
t0 = time.time()


def weyl_zeros(lam, w):
    """Eine Nullstelle je Luecke (W monoton auf jeder Luecke), brentq in float64; eps relativ 1e-9 (double-Aufloesung)."""
    lam = np.asarray(lam, float); w = np.asarray(w, float)
    mus = np.empty(len(lam) - 1)
    for j in range(len(lam) - 1):
        a, b = lam[j], lam[j + 1]
        f = lambda z: np.sum(w / (lam - z))
        eps = (b - a) * 1e-9
        mus[j] = brentq(f, a + eps, b - eps, xtol=(b - a) * 1e-12, maxiter=500)
    return mus


def theta_of(lam, w):
    mu = weyl_zeros(lam, w)
    th = (mu - lam[:-1]) / (lam[1:] - lam[:-1])
    assert np.all((th > 0) & (th < 1))
    return th, mu


logit = lambda t: np.log(t / (1 - t))
CUT_INT = 100                                   # "Fensterinneres": Luecken CUT_INT .. 498-CUT_INT (Rekonstruktion, s. Report)
theta_res = {}
for win in WINS + ["W1"]:
    if win == "W1":
        g = load_zeros(1, 500); zp = load_zprime(1, 500)
    else:
        g, zp = fields[win]["g"], fields[win]["zp"]
    w_z = 1.0 / zp ** 2; w_z /= w_z.sum()
    dlogw = np.diff(np.log(w_z))
    out = {}
    for lamname, lam in (("gamma^2", g ** 2), ("gamma", g)):
        th_z, mu_z = theta_of(lam, w_z)
        th_1, mu_1 = theta_of(lam, np.ones(len(lam)) / len(lam))
        Lz, L1 = logit(th_z), logit(th_1)
        c1 = np.corrcoef(Lz, dlogw)[0, 1]
        c2 = np.corrcoef(Lz - L1, dlogw)[0, 1]
        sl = slice(CUT_INT, len(th_z) - CUT_INT)
        c1i = np.corrcoef(Lz[sl], dlogw[sl])[0, 1]
        c2i = np.corrcoef((Lz - L1)[sl], dlogw[sl])[0, 1]
        out[lamname] = dict(std_theta_z=float(th_z.std()), std_theta_1=float(th_1.std()), corr_logit=float(c1),
                            corr_logit_posadj=float(c2), corr_logit_interior=float(c1i), corr_logit_posadj_interior=float(c2i),
                            mean_theta_z=float(th_z.mean()), mean_theta_1=float(th_1.mean()),
                            std_theta_1_interior=float(th_1[sl].std()), slope_logit_dlogw=float(np.polyfit(dlogw, Lz, 1)[0]))
        print(f"  {win:3s} lam={lamname:7s}: std theta_z={th_z.std():.4f} std theta_1={th_1.std():.4f} | ganz: corr={c1:+.4f} posadj={c2:+.4f} "
              f"| innen (cut {CUT_INT}): corr={c1i:+.4f} posadj={c2i:+.4f} | Steigung logit~dlogw {np.polyfit(dlogw, Lz, 1)[0]:+.3f}")
        if win == "W2" and lamname == "gamma^2":
            theta_W2 = dict(th_z=th_z, th_1=th_1, dlogw=dlogw, mu_z=mu_z, mu_1=mu_1, lam=lam)
    theta_res[win] = out
R["A4_theta"] = theta_res
# Scan der Innenschnitte (W2, gamma^2): welche Einschraenkung liefert -0.77 / -0.74?
Lz, L1, d = logit(theta_W2["th_z"]), logit(theta_W2["th_1"]), theta_W2["dlogw"]
scan = {}
for c in (0, 25, 50, 75, 100, 125, 150, 175, 200):
    sl = slice(c, 499 - c)
    scan[c] = (float(np.corrcoef(Lz[sl], d[sl])[0, 1]), float(np.corrcoef((Lz - L1)[sl], d[sl])[0, 1]), int(499 - 2 * c))
print("  Innenschnitt-Scan W2 (cut: raw / posadj / n): " + "  ".join(f"{c}: {a:+.3f}/{b:+.3f}/{n}" for c, (a, b, n) in scan.items()))
R["A4_theta"]["interior_scan_W2"] = scan
# Verifikation der Weyl-Nullstellen: mpmath-Nachrechnung an 10 Luecken (dps 40)
from mpmath import mp, mpf
mp.dps = 40
lam_mp = [mpf(float(v)) for v in theta_W2["lam"]]; w_mp = [mpf(float(v)) for v in (1.0 / fields["W2"]["zp"] ** 2)]
worst = 0.0
for j in (0, 50, 100, 200, 250, 300, 400, 450, 490, 498):
    Wf = lambda z: mp.fsum(w_mp[i] / (lam_mp[i] - z) for i in range(N))
    a, b = lam_mp[j], lam_mp[j + 1]
    z = mp.findroot(Wf, (a + (b - a) * mpf("1e-6"), b - (b - a) * mpf("1e-6")), solver="bisect", tol=mpf("1e-30"))
    worst = max(worst, abs(float(z) - theta_W2["mu_z"][j]) / float(b - a))
print(f"  Verifikation mpmath (10 Luecken, dps 40): max |mu_float - mu_mp| / Luecke = {worst:.2e}")
R["A4_theta"]["mp_check_maxrel"] = float(worst)
# Bootstraps (W2, gamma^2): ganz (450 Paare, Superblock 50) und innen (cut 100: Luecken 100..349, 250 Paare, Superblock 25)
boot_full = superblock_bootstrap(lambda x, y: np.corrcoef(x, y)[0, 1], [Lz[:450], d[:450]])
boot_int = superblock_bootstrap(lambda x, y: np.corrcoef(x, y)[0, 1], [Lz[100:350], d[100:350]], sb=25)
R["A4_theta"]["band_full"] = summarize("corr(logit theta_z, dlog w) ganz", {w: theta_res[w]["gamma^2"]["corr_logit"] for w in WINS},
                                       boot_full, "theta_logit_corr -0.77 (Definition des Bereichs offen)")
R["A4_theta"]["band_interior"] = summarize(f"corr(logit theta_z, dlog w) innen{CUT_INT}", {w: theta_res[w]["gamma^2"]["corr_logit_interior"] for w in WINS},
                                           boot_int, "theta_logit_corr -0.77; posadj -0.74")
R["A4_theta"]["W1_full"] = theta_res["W1"]
print(f"  [{time.time()-t0:.1f}s]")

json.dump(R, open("w4prep_refs.json", "w"), indent=1)
np.savez("theta_W2.npz", **theta_W2)
print("w4prep_refs.json, theta_W2.npz geschrieben")
