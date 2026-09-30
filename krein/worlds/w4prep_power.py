#!/usr/bin/env python3
"""Sprint W4-PREP -- Aufgabe E: Poweranalyse S3 (Verschiebung der Primperiode p = 2 von W2 nach W4).

Modell (explizite Formel, konsistent mit BLS 2001 Gl. (3.1)): die entfalteten Abstaende tragen Primlinien
  s_j = 1 + delta_j^GUE + sum_{p^r} a_{p,r}(t_j) cos(t_j r log p),   a_{p,r} = 2 sin(pi r tau_p)/(pi r p^{r/2}),
  tau_p = log p / log(t/2pi);  Periode der Linie (p, r) in Niveaus: log(t/2pi)/(r log p)  (p = 2: 8.08 in W2-Mitte).
Die Linie ist innerhalb eines Fensters gechirpt (t_j waechst), die Periode wandert mit der Hoehe.
Simulation: Abstandsfolgen der 32 GUE-Welten (R10C-Original, poly9; optional semi) + synthetische Modulation bei
  W2-Hoehe (Index 1000+x) und W4-Hoehe (Index 1530+x); Phasen durch zufaelligen Hoehenversatz u ~ U(0,1) Niveaus
  (Seeds 7000+). Schaetzer: Periodogramm-Peak der Abstandsfluktuation (und von eta_hat) im p=2-Band, parabolisch
  interpoliert. Trennbarkeit: d' = (mean P4 - mean P2)/sqrt((var P2 + var P4)/2), Fehlklassifikation am Mittelwert-
  Schwellenwert, sowie ein Chirp-Template-Test (LS-Amplitude bei W2- gegen W4-Template).
Kalibrierung: echte Abstandsfolgen W1s/W3/W2 (nur #<=1525) -> Periodogramm-Peak gegen die vorhergesagte Periode.
Aufruf: python3 w4prep_power.py [--nphase 10]   -> Konsole + w4prep_power.json
"""
import glob, json, sys, time
import numpy as np
from sympy import primerange
from w4prep_lib import (N, K, BS, window_ext, load_zeros, nbar_f, nbar_inv_f, eta_hat_from, HARD_MAX_ZERO)

NPHASE = int(sys.argv[sys.argv.index("--nphase") + 1]) if "--nphase" in sys.argv else 10
SEED0 = 7000
LOG2 = np.log(2.0)
NFFT = 1 << 15
R = {}


def prime_lines(X=200):
    out = []
    for p in primerange(2, X + 1):
        r = 1
        while p ** r <= X:
            out.append((int(p), r)); r += 1
    return out


LINES = prime_lines(200)


def modulation(t, lines=LINES, only2=False, fmax=0.5):
    """Synthetische Primlinien an den Hoehen t. Nur Linien mit Frequenz r*tau_p < fmax (Nyquist der Niveau-
    Abtastung): Linien oberhalb wuerden in das p=2-Band aliasen; in der Simulation stellt das GUE-Kontinuum
    den Beitrag der dichten langen Bahnen (BLS: Diagonalnaeherung) bereits -- konservativ, siehe Report."""
    L = np.log(t / (2 * np.pi))
    Lm = float(np.mean(L))
    m = np.zeros_like(t)
    for p, r in lines:
        if only2 and not (p == 2 and r == 1):
            continue
        if r * np.log(p) / Lm >= fmax:
            continue
        tau = np.log(p) / L
        a = 2 * np.sin(np.pi * r * tau) / (np.pi * r * p ** (r / 2))
        m += a * np.cos(t * r * np.log(p))
    return m


def periodogram_peak(x, fband, nfft=NFFT):
    """Peak des Periodogramms (Hann) in fband, parabolisch interpoliert; Rueckgabe (f_peak, Peakhoehe, Rauschmedian im Band)."""
    x = np.asarray(x, float); x = x - x.mean()
    w = np.hanning(len(x))
    X = np.abs(np.fft.rfft(x * w, n=nfft)) ** 2
    f = np.fft.rfftfreq(nfft, d=1.0)
    sel = (f >= fband[0]) & (f <= fband[1])
    idx = np.where(sel)[0]
    i = idx[np.argmax(X[idx])]
    # parabolische Interpolation
    if 0 < i < len(X) - 1:
        y0, y1, y2 = X[i - 1], X[i], X[i + 1]
        den = (y0 - 2 * y1 + y2)
        shift = 0.5 * (y0 - y2) / den if den != 0 else 0.0
    else:
        shift = 0.0
    fp = f[i] + shift * (f[1] - f[0])
    return float(fp), float(X[i]), float(np.median(X[idx]))


def template_stat(delta, t):
    """LS-Amplitude^2 der p=2-Linie fuer Chirp-Templates cos(t' log 2), sin(t' log 2) mit t' = Hoehen des
    Hypothesenfensters (t bereits die Hoehen der Hypothese); Rueckgabe max ueber Phase = A^2 (Amplitudenquadrat)."""
    c, s = np.cos(t * LOG2), np.sin(t * LOG2)
    M = np.column_stack([c, s])
    beta, *_ = np.linalg.lstsq(M, delta - delta.mean(), rcond=None)
    return float(beta @ beta)


def main():
    t0 = time.time()
    files = sorted(glob.glob("worlds_r10c/gue_matched_sd*.npz"))
    base = []
    for f in files:
        W = np.load(f)
        base.append(np.asarray(W["counts"], float))            # 550 entfaltete Positionen (Mittel-Abstand 1)
    print(f"E  Poweranalyse S3: {len(base)} GUE-Abstandsfolgen (R10C-Welten), {NPHASE} Hoehenversaetze je Welt und Hypothese, Seeds {SEED0}+")
    # Hypothesen: Index-Offset j0 (Kern beginnt bei #j0+1)
    HYP = {"W2": 1000, "W4": 1530}
    band = (1.0 / 9.8, 1.0 / 6.8)
    # vorhergesagte mittlere Periode je Hypothese (glatte Hoehen)
    pred = {}
    for h, j0 in HYP.items():
        tt = np.array([nbar_inv_f(j0 + j + 0.5) for j in range(N)])
        Lh = np.log(tt / (2 * np.pi))
        pred[h] = dict(P_mean=float(np.mean(Lh / LOG2)), P_lo=float(Lh[0] / LOG2), P_hi=float(Lh[-1] / LOG2),
                       f_mean=float(np.mean(LOG2 / Lh)), t_lo=float(tt[0]), t_hi=float(tt[-1]),
                       a2_mean=float(np.mean(2 * np.sin(np.pi * LOG2 / Lh) / (np.pi * np.sqrt(2.0)))))
        print(f"    {h}: Hoehen {tt[0]:.1f}..{tt[-1]:.1f}; p=2-Periode {pred[h]['P_lo']:.2f}..{pred[h]['P_hi']:.2f} (Mittel {pred[h]['P_mean']:.3f} Niveaus); "
              f"Amplitude a_2 im Mittel {pred[h]['a2_mean']:.4f}")
    R["prediction"] = pred
    dP_pred = pred["W4"]["P_mean"] - pred["W2"]["P_mean"]
    print(f"    Vorhergesagte Verschiebung der mittleren Periode: {dP_pred:+.3f} Niveaus (Startprompt: 8.1 -> 8.6)")

    res = {}
    def heights(j0, u, x):
        tl, prev = [], None
        for xi in x:
            prev = nbar_inv_f(j0 + u + xi, T0=prev)
            tl.append(prev)
        return np.array(tl)
    for only2 in (False, True):
        tag = "nur p=2" if only2 else "alle Linien mit f<0.5 (p^r<exp(L/2))"
        out = {h: dict(P_delta=[], P_eta=[], snr=[], T2=[], T4=[]) for h in HYP}
        for bi, x in enumerate(base):
            s = np.diff(x)                                             # GUE-Abstaende (549)
            for ph in range(NPHASE):
                rng = np.random.default_rng(SEED0 + 32 * ph + bi + (500 if only2 else 0))
                u = rng.uniform(0.0, 1.0)                              # Hoehenversatz -> Phasen aller Linien
                th = {hh: heights(jj, u, x) for hh, jj in HYP.items()}  # Hoehen der unmodulierten Positionen je Hypothese
                for h, j0 in HYP.items():
                    mod = modulation(th[h], only2=only2)                # an den 550 Niveaus
                    s_mod = s + 0.5 * (mod[1:] + mod[:-1])             # Modulation am Abstand (Mittel der Randniveaus)
                    delta = s_mod - s_mod.mean()
                    fp, pk, med = periodogram_peak(delta, band)
                    out[h]["P_delta"].append(1.0 / fp); out[h]["snr"].append(pk / med)
                    xm = x[0] + np.concatenate([[0.0], np.cumsum(s_mod)])
                    eh = eta_hat_from(heights(j0, u, xm))
                    fpe, _, _ = periodogram_peak(eh, band)
                    out[h]["P_eta"].append(1.0 / fpe)
                    for hh in HYP:
                        tmid = 0.5 * (th[hh][1:] + th[hh][:-1])
                        out[h]["T2" if hh == "W2" else "T4"].append(template_stat(delta, tmid))
        # Auswertung
        P2, P4 = np.array(out["W2"]["P_delta"]), np.array(out["W4"]["P_delta"])
        E2, E4 = np.array(out["W2"]["P_eta"]), np.array(out["W4"]["P_eta"])
        dprime = (P4.mean() - P2.mean()) / np.sqrt(0.5 * (P2.var(ddof=1) + P4.var(ddof=1)))
        dprime_e = (E4.mean() - E2.mean()) / np.sqrt(0.5 * (E2.var(ddof=1) + E4.var(ddof=1)))
        thr = 0.5 * (pred["W2"]["P_mean"] + pred["W4"]["P_mean"])
        err = 0.5 * ((P2 > thr).mean() + (P4 <= thr).mean())
        err_e = 0.5 * ((E2 > thr).mean() + (E4 <= thr).mean())
        # Template-Klassifikation: waehle Hypothese mit groesserer Amplitude
        T2_2, T4_2 = np.array(out["W2"]["T2"]), np.array(out["W2"]["T4"])
        T2_4, T4_4 = np.array(out["W4"]["T2"]), np.array(out["W4"]["T4"])
        err_t = 0.5 * ((T4_2 > T2_2).mean() + (T2_4 >= T4_4).mean())
        snr = np.concatenate([out["W2"]["snr"], out["W4"]["snr"]])
        n = len(P2)
        print("-" * 100)
        print(f"  Modulation: {tag}; n = {n} Realisierungen je Hypothese")
        print(f"    Periodogramm-Peak (Abstandsfolge): W2 {P2.mean():.3f} +- {P2.std(ddof=1):.3f}   W4 {P4.mean():.3f} +- {P4.std(ddof=1):.3f}   "
              f"(Vorhersage {pred['W2']['P_mean']:.3f} / {pred['W4']['P_mean']:.3f}); Peak/Median-Rauschen im Band: median {np.median(snr):.1f}")
        print(f"    Trennmass d' = {dprime:.2f};  Fehlklassifikation am Schwellenwert {thr:.3f}: {100*err:.1f} %;  Differenz der Mittel = "
              f"{P4.mean()-P2.mean():+.3f} Niveaus = {(P4.mean()-P2.mean())/np.sqrt(P2.var(ddof=1)+P4.var(ddof=1)):.2f} sigma (Einzelfensterpaar)")
        print(f"    Periodogramm-Peak (eta_hat):        W2 {E2.mean():.3f} +- {E2.std(ddof=1):.3f}   W4 {E4.mean():.3f} +- {E4.std(ddof=1):.3f}   d' = {dprime_e:.2f}, Fehlklassifikation {100*err_e:.1f} %")
        print(f"    Chirp-Template-Test (LS-Amplitude p=2, W2- vs W4-Template): Fehlklassifikation {100*err_t:.1f} %")
        res[tag] = dict(n=n, P2_mean=float(P2.mean()), P2_std=float(P2.std(ddof=1)), P4_mean=float(P4.mean()), P4_std=float(P4.std(ddof=1)),
                        dprime=float(dprime), err_threshold=float(err), threshold=float(thr), snr_median=float(np.median(snr)),
                        E2_mean=float(E2.mean()), E2_std=float(E2.std(ddof=1)), E4_mean=float(E4.mean()), E4_std=float(E4.std(ddof=1)),
                        dprime_eta=float(dprime_e), err_eta=float(err_e), err_template=float(err_t),
                        pair_sigma=float((P4.mean() - P2.mean()) / np.sqrt(P2.var(ddof=1) + P4.var(ddof=1))))
    R["simulation"] = res
    # Null ohne Modulation: Peakverteilung im Band bei reinem GUE (Falsch-Positiv-Kontrolle)
    P0, snr0 = [], []
    for x in base:
        s = np.diff(x); fp, pk, med = periodogram_peak(s - s.mean(), band)
        P0.append(1 / fp); snr0.append(pk / med)
    print(f"  Null (reines GUE, ohne Modulation): Peak im Band bei {np.mean(P0):.2f} +- {np.std(P0, ddof=1):.2f} Niveaus, Peak/Median {np.median(snr0):.1f} (Vergleich: mit Modulation s.o.)")
    R["null_no_modulation"] = dict(P_mean=float(np.mean(P0)), P_std=float(np.std(P0, ddof=1)), snr_median=float(np.median(snr0)))

    # Kalibrierung an echten Daten (nur konsumierte Fenster, #<=1525)
    print("-" * 100)
    print("  Kalibrierung an echten Abstandsfolgen (Periodogramm-Peak im p=2-Band; Band an die Fensterhoehe angepasst):")
    cal = {}
    for win in ("W1s", "W3", "W2"):
        gext, g, zp, span = window_ext(win)
        x = nbar_f(gext); s = np.diff(x)
        L = np.log(g / (2 * np.pi))
        Pp = np.mean(L / LOG2)
        bw = (1.0 / (Pp * 1.25), 1.0 / (Pp * 0.8))
        fp, pk, med = periodogram_peak(s - s.mean(), bw)
        eh = eta_hat_from(gext)
        fpe, pke, mede = periodogram_peak(eh, bw)
        cal[win] = dict(span=list(span), P_pred=float(Pp), P_pred_range=[float(L[0] / LOG2), float(L[-1] / LOG2)], P_peak_spacings=float(1 / fp),
                        snr_spacings=float(pk / med), P_peak_eta=float(1 / fpe), snr_eta=float(pke / mede))
        print(f"    {win:3s} (#{span[0]}-#{span[1]}): vorhergesagt {L[0]/LOG2:.2f}..{L[-1]/LOG2:.2f} (Mittel {Pp:.2f});  Peak Abstandsfolge {1/fp:.2f} (Peak/Median {pk/med:.1f});  "
              f"Peak eta_hat {1/fpe:.2f} (Peak/Median {pke/mede:.1f})")
    R["calibration_real"] = cal
    # Linienspektrum der echten Abstandsfolgen: Periodogramm-Maxima an den vorhergesagten Primlinien (f < 0.5)
    print("  Linienspektrum echt (Periodogramm der Abstandsfolge; Peakhoehe am vorhergesagten Ort / Bandmedian; GUE-Vergleich sd00 im p=2-Band):")
    lines_tab = {}
    for win in ("W3", "W2"):
        gext, g, zp, span = window_ext(win)
        x = nbar_f(gext); s = np.diff(x); d = s - s.mean()
        w = np.hanning(len(d)); X = np.abs(np.fft.rfft(d * w, n=NFFT)) ** 2; f = np.fft.rfftfreq(NFFT)
        Lm = float(np.mean(np.log(g / (2 * np.pi))))
        rows = []
        for p, r in LINES:
            fl = r * np.log(p) / Lm
            if fl >= 0.5:
                continue
            i = np.argmin(np.abs(f - fl)); lo, hi = max(0, i - 120), i + 120
            j = lo + int(np.argmax(X[lo:hi]))
            rows.append(dict(pr=p ** r, f_pred=float(fl), P_pred=float(1 / fl), P_peak=float(1 / f[j]), power=float(X[j])))
        sel = (f > 0.09) & (f < 0.5)
        med = float(np.median(X[sel]))
        lines_tab[win] = dict(rows=rows, median_0p09_0p5=med, whole_median=float(np.median(X)))
        print(f"    {win}: Median des Periodogramms (0.09<f<0.5) = {med:.2f}; " + ", ".join(f"{r['pr']}:{r['P_peak']:.2f}/{r['P_pred']:.2f}({r['power']/med:.0f}x)" for r in rows))
    xg = np.load("worlds_r10c/gue_matched_sd00.npz")["counts"].astype(float); sg = np.diff(xg); dg = sg - sg.mean()
    w = np.hanning(len(dg)); Xg = np.abs(np.fft.rfft(dg * w, n=NFFT)) ** 2; f = np.fft.rfftfreq(NFFT)
    sel = (f > 0.09) & (f < 0.5)
    print(f"    GUE sd00 (kein Linienspektrum): Median (0.09<f<0.5) = {np.median(Xg[sel]):.2f}, Maximum im p=2-Band {Xg[(f>=1/9.8)&(f<=1/6.8)].max():.1f}")
    lines_tab["gue_sd00_median"] = float(np.median(Xg[sel]))
    R["line_spectrum_real"] = lines_tab
    json.dump(R, open("w4prep_power.json", "w"), indent=1)
    print(f"w4prep_power.json geschrieben [{time.time()-t0:.0f}s]")


if __name__ == "__main__":
    main()
