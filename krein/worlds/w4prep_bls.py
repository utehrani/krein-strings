#!/usr/bin/env python3
"""Sprint W4-PREP -- Aufgabe D: Primsummen-Vorhersage (PREREG P6).

Quelle: O. Bohigas, P. Leboeuf, M.-J. Sanchez, Found. Phys. 31 (2001) 489-517, arXiv:nlin/0012049.
  Gl. (2.1)  C(n) = <s_m s_{m+n}> - 1 (entfaltete Abstaende s, mittlerer Abstand 1)
  Gl. (2.6)  C(n) = (1/2)[S2(n+1) - 2 S2(n) + S2(n-1)], n >= 2;  (2.7) C(1) = (1/2)[S2(2) - 2 S2(1) + 1/6]
             (S2 = Zahlvarianz Sigma^2; Gl. (2.5): Sigma^2(n) - sigma^2(n) ~ 1/6)
  Gl. (2.16) C_rm(n) asymptotisch (beta=2: lambda_2 = -3/(2pi^2), alpha_2 = -15/(6pi^2)+135/(6pi^4))
  Gl. (2.27) Sigma_*^2(n) = (1/pi^2)[Ci(2 pi n tau*) - log(2 pi n tau*) - gamma]  (beta = 2)
  Gl. (2.29) C_*(n) = (1/(2pi^2))[Ci(2pi(n+1)tau*) - 2Ci(2pi n tau*) + Ci(2pi(n-1)tau*) - log(1-1/n^2)]
  Gl. (3.1)  C_po(n) = (2/pi^2) sum_{p,r} sin^2(pi r tau_p)/(r^2 p^r) cos(2 pi n r tau_p),
             tau_p = log p / log(t/2pi)  (Tabelle I: T_H = log(t/2pi), |det(M_p^r-1)| = p^r, beta = 2)
  Fussnote 2: Summe bei r tau_p < tau* trunkieren und -C_* addieren; hier tau* = 1 (primaer), 0.5/0.75 Sensitivitaet.
  Vollstaendig: C(n) = C_rm(n) + C_po(n; tau*) + C_*(n; tau*).   n = 0: C(0) = Var(s) = S2_rm(1) - 1/6 + S2_po(1) + S2_*(1).
C_rm aus der EXAKTEN GUE-Zahlvarianz  Sigma^2(L) = L - 2 int_0^L (L-x) (sin(pi x)/(pi x))^2 dx  (Mehta), nicht aus (2.16).

Linearisierung von eta_hat (eigene Herleitung, im Report):
  eta_hat_j = 4K bc(log rhobar(t_j)) - 2 bc( sum_{m=1..K} h_m (delta_{J-m+1} + delta_{J+m}) ) + O(delta^2),
  h_m = sum_{d=m}^{K} 1/d,  delta_i = s_i - 1 (entfaltete Abstandsfluktuation), rhobar = log(t/2pi)/(2pi).
Kovarianz exakt per Linearer Algebra: Cov(eta_hat) = 4 B F Sigma_delta F^T B^T (+ Rampe), R(k) = Paarmittel innerhalb der Bloecke.

WAECHTER W1: Nullstellen nur ueber w4prep_lib (assert <= #1525). WAECHTER W4 (Startprompt): die W4-Kurven
benutzen NUR Primzahlen, die glatte Dichte (nbar, nbar_inv) an den Indizes #1506-#2055 und die GUE-Zahlvarianz.
Aufruf: python3 w4prep_bls.py [--nsurr 200] [--ngue_mc 200]   -> Konsole, w4prep_bls.json, w4_prediction_curves.json
"""
import json, sys, time, glob, os
import numpy as np
from scipy.integrate import quad
from scipy.special import sici
from sympy import primerange
from w4prep_lib import (BS, K, N, window_ext, load_zeros, eta_hat_from, blockcenter, nbar_f, rhobar_f, nbar_inv_f,
                        within_block_autocorr, spectral_summary, HARD_MAX_ZERO)

EULER = 0.5772156649015329
NSURR = int(sys.argv[sys.argv.index("--nsurr") + 1]) if "--nsurr" in sys.argv else 200
NGUE_MC = int(sys.argv[sys.argv.index("--ngue_mc") + 1]) if "--ngue_mc" in sys.argv else 200
SEED_SURR, SEED_GUEMC = 6000, 6500
NMAX = 100                               # C(n) bis n = NMAX (Filterbreite 2K + Block + k ~ 85 Lags in Cov)
KMAX = 10
R = {}


# ---------------------------------------------------------------- GUE exakt
def sigma2_gue(L):
    """Exakte GUE-Zahlvarianz: L - 2 int_0^L (L-x) sinc^2(x) dx."""
    if L <= 0:
        return 0.0
    f = lambda x: (L - x) * (np.sin(np.pi * x) / (np.pi * x)) ** 2 if x > 0 else (L - x)
    val, err = quad(f, 0, L, limit=400)
    return L - 2 * val


S2 = np.array([sigma2_gue(L) for L in range(0, NMAX + 3)])


def C_rm_exact(n):
    if n == 0:
        return S2[1] - 1.0 / 6.0                       # Var(s) = sigma^2(1) = Sigma^2(1) - 1/6
    if n == 1:
        return 0.5 * (S2[2] - 2 * S2[1] + 1.0 / 6.0)  # (2.7)
    return 0.5 * (S2[n + 1] - 2 * S2[n] + S2[n - 1])  # (2.6)


def C_rm_asym(n):
    """(2.16) fuer beta = 2 (n >= 2)."""
    lam2 = -3 / (2 * np.pi ** 2); al2 = -15 / (6 * np.pi ** 2) + 135 / (6 * np.pi ** 4)
    return np.log(1 - 1 / n ** 2) / (2 * np.pi ** 2) + (lam2 / n ** 4 + al2 / n ** 6) / (2 * np.pi ** 2)


C_RM = np.array([C_rm_exact(n) for n in range(0, NMAX + 1)])


# ---------------------------------------------------------------- Primsumme (BLS 3.1) + C_* (2.29)
def prime_powers(pmax):
    out = []
    for p in primerange(2, int(pmax) + 1):
        r = 1
        while p ** r <= 10 ** 12:
            out.append((p, r)); r += 1
            if r > 40:
                break
    return out


def Ci(x):
    return sici(x)[1]


def sigma2_star(n, tau):
    if n <= 0:
        return 0.0
    x = 2 * np.pi * n * tau
    return (Ci(x) - np.log(x) - EULER) / np.pi ** 2


def C_star(n, tau):
    if n == 0:
        return 0.5 * (sigma2_star(1, tau) - 2 * sigma2_star(0, tau) + sigma2_star(-1, tau)) * 0 + sigma2_star(1, tau)
    if n == 1:
        return 0.5 * (sigma2_star(2, tau) - 2 * sigma2_star(1, tau))
    return 0.5 * (sigma2_star(n + 1, tau) - 2 * sigma2_star(n, tau) + sigma2_star(n - 1, tau))


def C_po(nvec, t, tau_star):
    """(3.1) trunkiert bei r tau_p < tau*; Rueckgabe Array ueber nvec; n = 0 liefert Sigma_po^2(1) (Varianzbeitrag)."""
    L = np.log(t / (2 * np.pi))
    pmax = np.exp(tau_star * L)
    tot = np.zeros(len(nvec))
    nterms = 0
    for p, r in prime_powers(pmax):
        x = r * np.log(p) / L
        if x >= tau_star:
            continue
        amp = np.sin(np.pi * x) ** 2 / (r ** 2 * p ** r)
        tot += amp * np.cos(2 * np.pi * np.asarray(nvec) * x)
        nterms += 1
    return 2.0 / np.pi ** 2 * tot, nterms, pmax


def C_theory(nvec, t, tau_star):
    po, nterms, pmax = C_po(nvec, t, tau_star)
    star = np.array([C_star(n, tau_star) for n in nvec])
    rm = np.array([C_RM[n] for n in nvec])
    return rm + po + star, dict(nterms=nterms, pmax=float(pmax), L=float(np.log(t / (2 * np.pi))))


def C_theory_avg(nvec, tvec, tau_star):
    acc = np.zeros(len(nvec))
    for t in tvec:
        acc += C_theory(nvec, t, tau_star)[0]
    return acc / len(tvec)


# ---------------------------------------------------------------- Empirie
def unfolded_spacings(g):
    return np.diff(nbar_f(g))


def autocov(s, nmax):
    d = s - s.mean()
    return np.array([np.mean(d[:len(d) - n] * d[n:]) if n > 0 else np.mean(d * d) for n in range(0, nmax + 1)])


# ---------------------------------------------------------------- Linearisierung
H = np.array([sum(1.0 / d for d in range(m, K + 1)) for m in range(1, K + 1)])   # h_1..h_K


def filter_matrix(n=N, k=K):
    """F: (n x (n+2k-1)) auf delta_i (i = 1..n+2k-1 = Abstand zwischen erweiterten Niveaus i-1, i)."""
    F = np.zeros((n, n + 2 * k - 1))
    for j in range(n):
        J = j + k                                    # erweiterter Index des Kernniveaus
        for m in range(1, k + 1):
            F[j, J - m + 1 - 1] += H[m - 1]          # linker Abstand s_{J-m+1} -> Spaltenindex (J-m+1)-1
            F[j, J + m - 1] += H[m - 1]              # rechter Abstand s_{J+m}   -> Spaltenindex (J+m)-1
    return F


def bc_matrix(n=N, bs=BS):
    B = np.eye(n)
    for b in range(0, n, bs):
        B[b:b + bs, b:b + bs] -= 1.0 / bs
    return B


F_MAT, B_MAT = filter_matrix(), bc_matrix()


def eta_lin_from(gext):
    """Linearisiertes eta_hat aus den tatsaechlichen entfalteten Abstaenden (Test des Linearisierungsfehlers)."""
    x = nbar_f(gext)
    delta = np.diff(x) - 1.0
    ramp = 4 * K * blockcenter(np.log(rhobar_f(gext[K:K + N])))
    return ramp - 2.0 * (B_MAT @ (F_MAT @ delta)), ramp


def ramp_from_heights(t_core):
    return 4 * K * blockcenter(np.log(rhobar_f(t_core)))


def R_from_cov(Cov, kmax=KMAX):
    """Paar-gemitteltes Blockinnen-Lag-k-Mittel der Kovarianzmatrix (dieselbe Statistik wie within_block_autocorr, unnormiert)."""
    out = []
    for k in range(0, kmax + 1):
        num = 0.0; npair = 0
        for b in range(0, N, BS):
            for i in range(b, b + BS - k):
                num += Cov[i, i + k]; npair += 1
        out.append(num / npair)
    return np.array(out)


def R_pred_from_C(Cvec, t_core, kmax=KMAX):
    """Vorhersage R_eta(k) aus C(n) (n = 0..NMAX) und der glatten Dichte (Rampe)."""
    m = F_MAT.shape[1]
    idx = np.abs(np.subtract.outer(np.arange(m), np.arange(m)))
    Sig = Cvec[np.minimum(idx, NMAX)]
    Cov = 4.0 * B_MAT @ F_MAT @ Sig @ F_MAT.T @ B_MAT.T
    ramp = ramp_from_heights(t_core)
    Rr = np.array([within_block_autocorr(ramp, k) * np.mean(ramp ** 2) if k > 0 else np.mean(ramp ** 2) for k in range(0, kmax + 1)])
    return R_from_cov(Cov, kmax) + Rr, Cov


def R_meas(eta, kmax=KMAX):
    """Blockinnen-Autokovarianz (unnormiert) des gemessenen Felds, Paarmittel."""
    v = np.mean(eta ** 2)
    return np.array([v if k == 0 else within_block_autocorr(eta, k) * v for k in range(0, kmax + 1)])


def iaaft(x, rng, niter=200):
    """Iterative amplitude-adjusted Fourier transform surrogate (Schreiber-Schmitz 1996)."""
    n = len(x); xs = np.sort(x); amp = np.abs(np.fft.rfft(x))
    y = rng.permutation(x)
    for _ in range(niter):
        Y = np.fft.rfft(y)
        y = np.fft.irfft(amp * np.exp(1j * np.angle(Y)), n=n)
        ranks = np.argsort(np.argsort(y))
        y = xs[ranks]
    return y


def main():
    t0 = time.time()
    print("=" * 100)
    print("D1  BLS-Formel: C(n) = C_rm(n) + C_po(n; tau*) + C_*(n; tau*)   [Gl. (2.6)/(2.7), (3.1), (2.29); Tabelle I]")
    print(f"    GUE exakt: Sigma^2(1)={S2[1]:.5f} Sigma^2(2)={S2[2]:.5f} -> Var(s)_GUE = {C_RM[0]:.5f}, C_rm(1)={C_RM[1]:.5f}, C_rm(2)={C_RM[2]:.5f}")
    print("    Kontrolle (2.16) asymptotisch: " + " ".join(f"n={n}: exakt {C_RM[n]:+.5f} / (2.16) {C_rm_asym(n):+.5f}" for n in (2, 3, 5, 10)))
    R["gue_exact"] = dict(Sigma2_1=float(S2[1]), Sigma2_2=float(S2[2]), Var_s=float(C_RM[0]),
                          C_rm=[float(v) for v in C_RM[:31]])

    # ---- Fenster W2, W3 (Empirie)
    nvec = np.arange(0, NMAX + 1)
    emp = {}
    for win in ("W2", "W3", "W1s"):
        gext, g, zp, span = window_ext(win)
        s = unfolded_spacings(gext)                      # 549 Abstaende der erweiterten Niveaus
        s_core = unfolded_spacings(g)                    # 499 im Kern
        emp[win] = dict(gext=gext, g=g, s=s, s_core=s_core, C=autocov(s, 30), Ccore=autocov(s_core, 30))
        print(f"    {win}: gelesen #{span[0]}-#{span[1]}; <s>={s.mean():.4f} Var(s)={s.var():.4f} (Kern: {s_core.var():.4f})")
    g23 = load_zeros(476, 1525)                          # W3+W2 samt Puffer (#476-#1525): 1049 Abstaende
    s23 = unfolded_spacings(g23)
    emp["W23"] = dict(s=s23, C=autocov(s23, 30), t=g23)
    print(f"    W23 (#476-#1525): <s>={s23.mean():.4f} Var(s)={s23.var():.4f}")

    # ---- Theorie je Fenster (hoehen-gemittelt ueber die Niveaus des Fensters) fuer tau* in (0.5, 0.75, 1.0)
    print("-" * 100)
    print("D2  Validierung auf W2/W3/W23: empirische C(n), n=1..30, gegen Formel (hoehengemittelt); RMS-Abweichung")
    TAUS = (0.5, 0.75, 1.0)
    val = {}
    for win in ("W2", "W3", "W1s", "W23"):
        tvec = emp[win]["gext"] if "gext" in emp[win] else emp[win]["t"]
        tvec = tvec[K:-K] if win != "W23" else tvec
        Ce = emp[win]["C"]
        row = {}
        for tau in TAUS:
            Ct = C_theory_avg(nvec[:31], tvec, tau)
            rms_prim = float(np.sqrt(np.mean((Ce[1:31] - Ct[1:31]) ** 2)))
            rms_rm = float(np.sqrt(np.mean((Ce[1:31] - C_RM[1:31]) ** 2)))
            rms_zero = float(np.sqrt(np.mean(Ce[1:31] ** 2)))
            corr_prim = float(np.corrcoef(Ce[1:31], Ct[1:31])[0, 1])
            row[tau] = dict(C_theory=[float(v) for v in Ct], rms_prim=rms_prim, rms_rm=rms_rm, rms_zero=rms_zero, corr_prim=corr_prim,
                            var_s_pred=float(Ct[0]), var_s_emp=float(Ce[0]))
            print(f"    {win:3s} tau*={tau:4.2f}: RMS(emp - BLS)={rms_prim:.4f}  RMS(emp - RMT)={rms_rm:.4f}  RMS(emp)={rms_zero:.4f}  "
                  f"corr(emp,BLS)={corr_prim:+.3f} | Var(s): emp {Ce[0]:.4f} BLS {Ct[0]:.4f} RMT {C_RM[0]:.4f}")
        val[win] = dict(C_emp=[float(v) for v in Ce], theory={str(t): v for t, v in row.items()}, n_spacings=int(len(emp[win]["s"])))
    R["D2_validation"] = val
    info = C_theory(nvec[:3], float(np.mean(emp["W2"]["g"])), 1.0)[1]
    print(f"    Trunkation bei tau*=1 (W2-Mitte t={np.mean(emp['W2']['g']):.1f}): Primzahlen p^r <= t/2pi = {info['pmax']:.1f}, {info['nterms']} Terme, L = log(t/2pi) = {info['L']:.4f}")
    R["D2_validation"]["truncation_W2_tau1"] = info
    # Tabelle n = 1..12 fuer W2
    Ct1 = np.array(val["W2"]["theory"]["1.0"]["C_theory"])
    print("    n   :  " + " ".join(f"{n:7d}" for n in range(1, 13)))
    print("    emp :  " + " ".join(f"{val['W2']['C_emp'][n]:+7.4f}" for n in range(1, 13)))
    print("    BLS :  " + " ".join(f"{Ct1[n]:+7.4f}" for n in range(1, 13)))
    print("    RMT :  " + " ".join(f"{C_RM[n]:+7.4f}" for n in range(1, 13)))

    # ---- GUE Monte Carlo (Halbkreis-Entfaltung): C(n) und Var(s) exakt-empirisch; Streuung von C(n) bei N=550
    print("-" * 100)
    print(f"D2b GUE-Monte-Carlo (M=3000, Halbkreis, {NGUE_MC} Matrizen, Seed {SEED_GUEMC}): C(n) und Fenster-Streuung (549 Abstaende)")
    from scipy.linalg import eigh_tridiagonal
    from w4prep_worlds import semicircle_count
    Cmc, Cwin = [], []
    for i in range(NGUE_MC):
        rng = np.random.default_rng(SEED_GUEMC + i)
        M = 3000
        d = rng.normal(size=M) * np.sqrt(2.0); e = np.sqrt(rng.chisquare(2 * np.arange(M - 1, 0, -1)))
        ev = eigh_tridiagonal(d, e, eigvals_only=True)
        x = semicircle_count(ev[500:2500]); s = np.diff(x)
        Cmc.append(autocov(s, 30))
        i0 = (M - 550) // 2
        Cwin.append(autocov(np.diff(semicircle_count(ev[i0:i0 + 550])), 30))
    Cmc, Cwin = np.array(Cmc), np.array(Cwin)
    print(f"    GUE-MC Var(s) = {Cmc[:,0].mean():.4f} +- {Cmc[:,0].std(ddof=1)/np.sqrt(NGUE_MC):.4f} (exakt {C_RM[0]:.4f});  "
          f"C(1) = {Cmc[:,1].mean():+.4f} (exakt {C_RM[1]:+.4f});  C(2) = {Cmc[:,2].mean():+.4f} ({C_RM[2]:+.4f})")
    print(f"    Fenster-Streuung (549 Abst.): std C(n): n=1 {Cwin[:,1].std():.4f}, n=5 {Cwin[:,5].std():.4f}, n=10 {Cwin[:,10].std():.4f}, n=30 {Cwin[:,30].std():.4f}; std Var(s) {Cwin[:,0].std():.4f}")
    floor = np.sqrt(np.mean((Cwin[:, 1:31] - C_RM[1:31]) ** 2, axis=1))     # RMS(C_win - C_rm), n=1..30, je GUE-Fenster
    print(f"    Rauschboden RMS(C_win - C_rm), n=1..30, GUE-Fenster 549 Abst.: mean {floor.mean():.4f} median {np.median(floor):.4f} "
          f"5% {np.percentile(floor,5):.4f} 95% {np.percentile(floor,95):.4f}")
    R["D2b_gue_mc"] = dict(n=NGUE_MC, seed=SEED_GUEMC, C_mean=[float(v) for v in Cmc.mean(0)], C_sem=[float(v) for v in Cmc.std(0, ddof=1) / np.sqrt(NGUE_MC)],
                          window_std=[float(v) for v in Cwin.std(0, ddof=1)],
                          rms_floor=dict(mean=float(floor.mean()), median=float(np.median(floor)), q05=float(np.percentile(floor, 5)),
                                         q95=float(np.percentile(floor, 95))))

    # ---- Linearisierung auf W2 (und W3)
    print("-" * 100)
    print("D3  Linearisierung eta_hat = Rampe - 2 bc(F delta);  h_m = sum_{d>=m} 1/d:  " + " ".join(f"{h:.3f}" for h in H[:6]) + " ... " + f"{H[-1]:.3f}")
    lin = {}
    for win in ("W2", "W3", "W1s"):
        gext, g = emp[win]["gext"], emp[win]["g"]
        eh = eta_hat_from(gext)
        el, ramp = eta_lin_from(gext)
        resid = eh - el
        c = np.corrcoef(eh, el)[0, 1]
        Rm, Rl = R_meas(eh), R_meas(el)
        tvec = g
        Rp, _ = R_pred_from_C(C_theory_avg(nvec, tvec, 1.0), tvec)
        Rg, _ = R_pred_from_C(C_RM, tvec)
        # Autokorrelationen (normiert)
        rho_m, rho_l, rho_p, rho_g = Rm / Rm[0], Rl / Rl[0], Rp / Rp[0], Rg / Rg[0]
        d_lin = float(np.linalg.norm(Rm[1:] - Rl[1:])); d_prim = float(np.linalg.norm(Rm[1:] - Rp[1:])); d_gue = float(np.linalg.norm(Rm[1:] - Rg[1:]))
        lin[win] = dict(corr_field=float(c), rms_resid=float(resid.std()), rel_resid=float(resid.std() / eh.std()),
                        var_meas=float(Rm[0]), var_lin=float(Rl[0]), var_prim=float(Rp[0]), var_gue=float(Rg[0]), var_ramp=float(np.mean(ramp ** 2)),
                        R_meas=[float(v) for v in Rm], R_lin=[float(v) for v in Rl], R_prim=[float(v) for v in Rp], R_gue=[float(v) for v in Rg],
                        d_lin=d_lin, d_prim=d_prim, d_gue=d_gue,
                        d_prim_rho=float(np.linalg.norm(rho_m[1:] - rho_p[1:])), d_gue_rho=float(np.linalg.norm(rho_m[1:] - rho_g[1:])),
                        d_lin_rho=float(np.linalg.norm(rho_m[1:] - rho_l[1:])), spectral_meas=spectral_summary(eh), spectral_lin=spectral_summary(el))
        print(f"    {win}: corr(eta_hat, eta_lin) = {c:.4f}; RMS Rest = {resid.std():.4f} ({100*resid.std()/eh.std():.1f} % von sigma); "
              f"Var: gemessen {Rm[0]:.4f} linearisiert {Rl[0]:.4f} BLS-Vorhersage {Rp[0]:.4f} RMT-Vorhersage {Rg[0]:.4f} (Rampe {np.mean(ramp**2):.4f})")
        print(f"        k    :  " + " ".join(f"{k:7d}" for k in range(0, KMAX + 1)))
        print(f"        R_meas:  " + " ".join(f"{v:+7.4f}" for v in Rm))
        print(f"        R_lin :  " + " ".join(f"{v:+7.4f}" for v in Rl))
        print(f"        R_prim:  " + " ".join(f"{v:+7.4f}" for v in Rp))
        print(f"        R_gue :  " + " ".join(f"{v:+7.4f}" for v in Rg))
        print(f"        rho_meas: " + " ".join(f"{v:+6.3f}" for v in rho_m[1:]) + f"  |  rho_prim: " + " ".join(f"{v:+6.3f}" for v in rho_p[1:]))
        nrm = float(np.linalg.norm(Rm[1:])); nrm_rho = float(np.linalg.norm(rho_m[1:]))
        lin[win]["norm_R_meas"] = nrm; lin[win]["norm_rho_meas"] = nrm_rho
        lin[win]["rel_d_lin"] = d_lin / nrm; lin[win]["rel_d_prim"] = d_prim / nrm; lin[win]["rel_d_gue"] = d_gue / nrm
        lin[win]["d_lin_prim"] = float(np.linalg.norm(Rl[1:] - Rp[1:]))
        print(f"        d_lin={d_lin:.4f} d_prim={d_prim:.4f} d_gue={d_gue:.4f} (k=1..10, Autokovarianz; ||R_meas||={nrm:.4f} -> relativ {100*d_lin/nrm:.1f} % / {100*d_prim/nrm:.1f} % / {100*d_gue/nrm:.0f} %) "
              f"| normiert: d_lin {lin[win]['d_lin_rho']:.3f} d_prim {lin[win]['d_prim_rho']:.3f} d_gue {lin[win]['d_gue_rho']:.3f} (||rho_meas||={nrm_rho:.3f}) | d(R_lin,R_prim)={lin[win]['d_lin_prim']:.4f}")
    R["D3_linearization"] = lin
    R["D3_linearization"]["h"] = [float(v) for v in H]

    # ---- Eingefrorene W4-Kurven: NUR Dichte + Primzahlen (Indizes #1531-#2030, Puffer #1506-#2055 fuer die Rampe)
    print("-" * 100)
    print("D4  Eingefrorene Vorhersagekurven fuer W4 (Hoehe aus nbar^-1 an den Indizes, keine Nullstelle)")
    idx_core = np.arange(1531, 2031)
    t_core = np.array([nbar_inv_f(j - 0.5) for j in idx_core])
    curves = {}
    for tau in TAUS:
        Cw4 = C_theory_avg(nvec, t_core, tau)
        Rp_w4, _ = R_pred_from_C(Cw4, t_core)
        curves[str(tau)] = dict(C=[float(v) for v in Cw4[:31]], R_prim=[float(v) for v in Rp_w4], rho_prim=[float(v) for v in Rp_w4 / Rp_w4[0]])
    Rg_w4, _ = R_pred_from_C(C_RM, t_core)
    print(f"    W4-Hoehen: t(#1531)={t_core[0]:.2f} ... t(#2030)={t_core[-1]:.2f}; L = log(t/2pi) in [{np.log(t_core[0]/2/np.pi):.3f}, {np.log(t_core[-1]/2/np.pi):.3f}]")
    print(f"    Var-Vorhersage eta_hat auf W4: BLS(tau*=1) {curves['1.0']['R_prim'][0]:.4f}  RMT {Rg_w4[0]:.4f}  (W2 gemessen {lin['W2']['var_meas']:.4f}, BLS-W2 {lin['W2']['var_prim']:.4f})")
    print("    k     :  " + " ".join(f"{k:7d}" for k in range(0, KMAX + 1)))
    print("    R_prim:  " + " ".join(f"{v:+7.4f}" for v in curves['1.0']['R_prim']))
    print("    R_gue :  " + " ".join(f"{v:+7.4f}" for v in Rg_w4))
    inputs = dict(primes_upto=f"p^r <= (t/2pi)^tau* je Hoehe; bei tau*=1 und t(#2030): {C_theory(np.arange(3), t_core[-1], 1.0)[1]['pmax']:.1f}",
                  heights="t_j = nbar^-1(j - 1/2), j = 1531..2030 (glatte Zaehlfunktion, KEINE Nullstelle)",
                  ramp="4K*bc(log rhobar(t_j)) an denselben glatten Hoehen",
                  gue="exakte GUE-Zahlvarianz (Mehta) -> C_rm(n) via BLS (2.6)/(2.7)", K=K, BS=BS, tau_star_primary=1.0,
                  filter_h=[float(v) for v in H], NMAX=NMAX, formula="BLS 2001 Gl. (3.1)+(2.29)+(2.6/2.7)", zeros_read_max=int(HARD_MAX_ZERO))
    frozen = dict(R_prim=curves['1.0']['R_prim'], R_gue=[float(v) for v in Rg_w4], rho_prim=curves['1.0']['rho_prim'],
                  rho_gue=[float(v) for v in Rg_w4 / Rg_w4[0]], k=list(range(0, KMAX + 1)), C_prim_W4=curves['1.0']['C'],
                  C_gue=[float(v) for v in C_RM[:31]], sensitivity_tau_star={t: c["R_prim"] for t, c in curves.items()}, inputs=inputs)
    json.dump(frozen, open("w4_prediction_curves.json", "w"), indent=1)
    R["D4_frozen"] = frozen

    # ---- Surrogat-Null: IAAFT der W2-Abstandsfolge (549 erweiterte Abstaende) -> eta_hat* -> d_prim*
    print("-" * 100)
    print(f"D5  IAAFT-Surrogate der W2-Abstandsfolge ({NSURR}, Seeds {SEED_SURR}+s): Verteilung von d_prim, d_gue (gegen R_prim/R_gue bei W2-Hoehe)")
    gext = emp["W2"]["gext"]; s = emp["W2"]["s"]; x0 = nbar_f(gext[0])
    Rp_w2 = np.array(lin["W2"]["R_prim"]); Rg_w2 = np.array(lin["W2"]["R_gue"])
    dsp, dsg, dspr, dsgr, corr1 = [], [], [], [], []
    for i in range(NSURR):
        rng = np.random.default_rng(SEED_SURR + i)
        ss = iaaft(s, rng)
        xs = x0 + np.concatenate([[0.0], np.cumsum(ss)])
        gs = np.array([nbar_inv_f(v, T0=gext[0]) for v in xs])
        ehs = eta_hat_from(gs)
        Rs = R_meas(ehs)
        dsp.append(np.linalg.norm(Rs[1:] - Rp_w2[1:])); dsg.append(np.linalg.norm(Rs[1:] - Rg_w2[1:]))
        dspr.append(np.linalg.norm(Rs[1:] / Rs[0] - Rp_w2[1:] / Rp_w2[0])); dsgr.append(np.linalg.norm(Rs[1:] / Rs[0] - Rg_w2[1:] / Rg_w2[0]))
        corr1.append(np.corrcoef(ss[:-1], ss[1:])[0, 1])
    dsp, dsg, dspr, dsgr = map(np.array, (dsp, dsg, dspr, dsgr))
    print(f"    Surrogat d_prim: mean {dsp.mean():.4f} 5% {np.percentile(dsp,5):.4f} 50% {np.percentile(dsp,50):.4f} 95% {np.percentile(dsp,95):.4f} | W2 echt {lin['W2']['d_prim']:.4f}")
    print(f"    Surrogat d_gue : mean {dsg.mean():.4f} 5% {np.percentile(dsg,5):.4f} | W2 echt {lin['W2']['d_gue']:.4f} ; d_prim < d_gue in {int((dsp<dsg).sum())}/{NSURR} Surrogaten")
    print(f"    normiert: d_prim_rho 5% {np.percentile(dspr,5):.4f} 50% {np.percentile(dspr,50):.4f} (echt {lin['W2']['d_prim_rho']:.4f}); d_gue_rho 50% {np.percentile(dsgr,50):.4f} (echt {lin['W2']['d_gue_rho']:.4f})")
    R["D5_surrogates_vectors"] = dict(d_prim=[float(v) for v in dsp], d_gue=[float(v) for v in dsg], d_prim_rho=[float(v) for v in dspr], d_gue_rho=[float(v) for v in dsgr],
                                      corr1_spacings=[float(v) for v in corr1])
    R["D5_surrogates"] = dict(n=NSURR, seed=SEED_SURR, d_prim=dict(mean=float(dsp.mean()), q05=float(np.percentile(dsp, 5)), q50=float(np.percentile(dsp, 50)), q95=float(np.percentile(dsp, 95))),
                              d_gue=dict(mean=float(dsg.mean()), q05=float(np.percentile(dsg, 5)), q50=float(np.percentile(dsg, 50))),
                              d_prim_rho=dict(q05=float(np.percentile(dspr, 5)), q50=float(np.percentile(dspr, 50)), q95=float(np.percentile(dspr, 95))),
                              d_gue_rho=dict(q05=float(np.percentile(dsgr, 5)), q50=float(np.percentile(dsgr, 50))),
                              frac_prim_lt_gue=float((dsp < dsg).mean()), real_W2=dict(d_prim=lin["W2"]["d_prim"], d_gue=lin["W2"]["d_gue"]))

    # ---- GUE-Welten-Null (falls Welten vorhanden): d_prim, d_gue fuer eta_hat_raw der semi-Welten
    files = sorted(glob.glob("worlds/gue_semi_matched_sd*.npz"))
    if files:
        R["D5_gue_world_null"] = {}
        for key in ("eta_raw", "eta"):
            dg_p, dg_g, dg_pr, dg_gr = [], [], [], []
            for f in files:
                Wd = np.load(f)
                Rs = R_meas(Wd[key])
                dg_p.append(np.linalg.norm(Rs[1:] - Rp_w2[1:])); dg_g.append(np.linalg.norm(Rs[1:] - Rg_w2[1:]))
                dg_pr.append(np.linalg.norm(Rs[1:] / Rs[0] - Rp_w2[1:] / Rp_w2[0])); dg_gr.append(np.linalg.norm(Rs[1:] / Rs[0] - Rg_w2[1:] / Rg_w2[0]))
            dg_p, dg_g, dg_pr, dg_gr = map(np.array, (dg_p, dg_g, dg_pr, dg_gr))
            tag = "roh" if key == "eta_raw" else "varianzgematcht"
            print(f"    GUE-Welten ({len(files)}, semi, eta_hat {tag}): d_prim 5% {np.percentile(dg_p,5):.4f} 50% {np.percentile(dg_p,50):.4f} min {dg_p.min():.4f}; "
                  f"d_gue 50% {np.percentile(dg_g,50):.4f}; d_prim<d_gue in {int((dg_p<dg_g).sum())}/{len(files)} | normiert: d_prim_rho 5% {np.percentile(dg_pr,5):.4f} "
                  f"50% {np.percentile(dg_pr,50):.4f} min {dg_pr.min():.4f}, d_gue_rho 50% {np.percentile(dg_gr,50):.4f}, d_prim_rho<d_gue_rho in {int((dg_pr<dg_gr).sum())}/{len(files)}")
            R["D5_gue_world_null"][key] = dict(n=len(files), d_prim=[float(v) for v in dg_p], d_gue=[float(v) for v in dg_g],
                                               d_prim_rho=[float(v) for v in dg_pr], d_gue_rho=[float(v) for v in dg_gr],
                                               d_prim_q05=float(np.percentile(dg_p, 5)), d_prim_q50=float(np.percentile(dg_p, 50)), d_prim_min=float(dg_p.min()),
                                               d_gue_q50=float(np.percentile(dg_g, 50)), frac_prim_lt_gue=float((dg_p < dg_g).mean()),
                                               d_prim_rho_q05=float(np.percentile(dg_pr, 5)), d_prim_rho_q50=float(np.percentile(dg_pr, 50)), d_prim_rho_min=float(dg_pr.min()),
                                               d_gue_rho_q50=float(np.percentile(dg_gr, 50)), frac_rho_prim_lt_gue=float((dg_pr < dg_gr).mean()))

    # ---- N6c: Zahlvarianz Sigma^2(L) auf W2 gegen GUE und BLS-Theorie (konventionelles Langreichweitenmass)
    print("-" * 100)
    print("N6c Zahlvarianz Sigma^2(L) auf W2 (Kern+Puffer, 550 Niveaus), L = 1..30: empirisch / GUE exakt / BLS (RMT+Prim, tau*=1)")
    x = nbar_f(emp["W2"]["gext"])
    def number_variance(x, L, nstart=400):
        starts = np.linspace(x[0], x[-1] - L, nstart)
        counts = np.array([np.sum((x >= a) & (x < a + L)) for a in starts])
        return counts.var()
    Ls = [1, 2, 3, 5, 8, 10, 15, 20, 30]
    tvec = emp["W2"]["g"]
    sig_emp = [number_variance(x, L) for L in Ls]
    sig_bls = []
    for L in Ls:
        po = np.mean([C_po([0], t, 1.0)[0][0] for t in tvec[::25]]) * 0  # Platzhalter
        s2po = np.mean([2 / np.pi ** 2 * sum(np.sin(np.pi * L * r * np.log(p) / np.log(t / 2 / np.pi)) ** 2 / (r ** 2 * p ** r)
                                             for p, r in prime_powers(np.exp(np.log(t / 2 / np.pi))) if r * np.log(p) / np.log(t / 2 / np.pi) < 1.0)
                        for t in tvec[::25]])
        sig_bls.append(sigma2_gue(L) + s2po + sigma2_star(L, 1.0))
    print("    L      :  " + " ".join(f"{L:7d}" for L in Ls))
    print("    emp W2 :  " + " ".join(f"{v:7.4f}" for v in sig_emp))
    print("    GUE ex.:  " + " ".join(f"{sigma2_gue(L):7.4f}" for L in Ls))
    print("    BLS    :  " + " ".join(f"{v:7.4f}" for v in sig_bls))
    R["N6c_number_variance_W2"] = dict(L=Ls, emp=[float(v) for v in sig_emp], gue=[float(sigma2_gue(L)) for L in Ls], bls=[float(v) for v in sig_bls])

    json.dump(R, open("w4prep_bls.json", "w"), indent=1)
    print(f"w4prep_bls.json, w4_prediction_curves.json geschrieben [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
