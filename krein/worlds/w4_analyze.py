#!/usr/bin/env python3
"""Sprint W4 -- Auswertung und Entscheidungen nach PREREG_W4 v1.0 par.3 (liest nur Dateien; baut keine Saiten).

Auswertekette WOERTLICH: z = round7_window.phase_closure (w4prep_lib.zstat), A = (z_zeta - mean z_GUE)/std(ddof=1)
(w4prep_analyze), rho(k) = w4prep_lib.within_block_autocorr (Paare innerhalb der 25er-Bloecke), R_meas/iaaft aus
w4prep_bls, Periodogramm aus w4prep_power. Vorhersagekurven werden aus w4_prediction_curves.json GELESEN (W7).

Teile (argv[1]):  P5  -- Drift gegen die GUE-Klasse, Variante (i) primaer, (ii) Robustheit; W4/W5/W6-Kontrollen
                  P3  -- Blindvorhersage (gauge-invariant)
                  P6  -- P6a Form / P6b Saettigung (i), Surrogat-Kalibrierband (200, Seeds 10000+s)
                  S   -- S1 (Var GUE/zeta), S3 (Primperiode, Abstandsfolge), S4 (R10C-Deskriptiva), S5 (P6 unter (ii))
                  TAB -- Entscheidungstabelle aller Aeste (liest w4_analyze.json + w4_refs_W4_*.json)
Ergebnis: w4_analyze.json (wird je Teil ergaenzt).
"""
import glob, json, os, sys, hashlib
import numpy as np
from w4prep_lib import (zstat, drift_profile, spectral_summary, within_block_autocorr, blockcenter, nbar_f,
                        eta_hat_from, CUT, NPERM, N, K, BS)
import w4_lib as L

PART = sys.argv[1] if len(sys.argv) > 1 else "TAB"
OUT = "w4_analyze.json"
RES = json.load(open(OUT)) if os.path.exists(OUT) else {}
WD = "worlds_w4"
VAR = {"semi": dict(zeta=f"{WD}/zeta_etahat.npz", gue=f"{WD}/gue_semi_matched_sd*.npz", note="(i) PRIMAER: analytisch beidseitig"),
       "poly9a": dict(zeta=f"{WD}/zeta_poly9a.npz", gue=f"{WD}/gue_poly9a_matched_sd*.npz", note="(ii) Robustheit: Polynom Grad 9 beidseitig, Pad 200/0")}
CURVES_SHA = "37ea571f5335514a81e99900e2981974b901f1754f927a09bb0a0a1d1441151b"


def curves():
    """W7: Vorhersagekurven GELESEN, Hash geprueft (nie neu erzeugt)."""
    h = hashlib.sha256(open("w4_prediction_curves.json", "rb").read()).hexdigest()
    assert h == CURVES_SHA, "W7: Kurven-Hash falsch -> STOPP"
    C = json.load(open("w4_prediction_curves.json"))
    return C, h


def world(path):
    W = np.load(path)
    z_tm, d_tm, loo, k_tm = zstat(W["tm"], W["Btm"])
    z_cn, d_cn, loo_c, k_cn = zstat(W["can"], W["Bcan"])
    Dtm = drift_profile(W["tm"], W["Btm"]); Dcn = drift_profile(W["can"], W["Bcan"])
    delta = Dtm - Dcn
    eta = W["eta"] if "eta" in W.files else blockcenter(np.log(W["w"]))
    if "counts" in W.files and W["counts"].size > 0:
        s = np.diff(W["counts"])
    else:
        s = np.diff(nbar_f(W["gext"]))
    out = dict(z=float(z_tm), z_can=float(z_cn), over=int(k_tm), over_can=int(k_cn), below_null=int((d_tm < loo).sum()),
               D_tm_cut=float(Dtm[-1]), D_L_cut=float(Dcn[-1]), delta=float(delta[-1]),
               delta_spread=float(delta.max() - delta.min()), sigma_eta=float(np.std(eta)),
               PR=float(1.0 / (W["w"] ** 2).sum()), summ=float(W["summ"]), var_s=float(s.var()), mean_s=float(s.mean()),
               spec=spectral_summary(eta))
    for k in ("sig_raw", "scale", "seed"):
        if k in W.files:
            out[k] = float(W[k])
    return out, W


def rho_vec(eta):
    return np.array([within_block_autocorr(eta, k) for k in range(1, 11)])


def load_variant(var):
    cfg = VAR[var]
    files = sorted(glob.glob(cfg["gue"]))
    if not os.path.exists(cfg["zeta"]) or not files:
        return None
    zeta, Wz = world(cfg["zeta"])
    G, GW = {}, {}
    for f in files:
        sd = int(f.split("_sd")[1][:2])
        G[sd], GW[sd] = world(f)
    return zeta, Wz, G, GW


# ======================================================================================== P5
def part_P5():
    from scipy.stats import norm
    out = {}
    for var in ("semi", "poly9a"):
        lv = load_variant(var)
        if lv is None:
            print(f"P5 Variante {var}: FEHLT (noch nicht gebaut)"); out[var] = dict(complete=False); continue
        zeta, Wz, G, GW = lv
        sds = sorted(G); n = len(sds)
        zs = np.array([G[s]["z"] for s in sds]); zc = np.array([G[s]["z_can"] for s in sds])
        A = float((zeta["z"] - zs.mean()) / zs.std(ddof=1)); A_can = float((zeta["z_can"] - zc.mean()) / zc.std(ddof=1))
        below, above = int((zs < zeta["z"]).sum()), int((zs > zeta["z"]).sum())
        outside = (below == n) or (above == n)
        crit = (abs(A) >= 3) and outside
        DL = np.array([G[s]["D_L_cut"] for s in sds]); A_level = float((zeta["D_L_cut"] - DL.mean()) / DL.std(ddof=1))
        rng = np.random.default_rng(11400)                     # Bootstrap-Seedraum 11000+ (PREREG par.4), nur Bericht
        bs = []
        for _ in range(20000):
            s_ = rng.choice(zs, size=n, replace=True)
            if s_.std(ddof=1) > 0:
                bs.append((zeta["z"] - s_.mean()) / s_.std(ddof=1))
        blo, bhi = np.percentile(bs, [2.5, 97.5])
        sr = np.array([G[s]["sig_raw"] for s in sds]); vr = float((sr ** 2).mean() / zeta["sigma_eta"] ** 2)
        seeds_ok = all(int(G[s]["seed"]) == 8000 + s for s in sds)
        p_gauss = float(2 * (1 - norm.cdf(abs(A))))
        p_rank = float(min(1.0, 2 * (min(below, above) + 1) / (n + 1)))
        print("-" * 110)
        print(f"P5 VARIANTE {var} -- {VAR[var]['note']} | n_GUE = {n}{'' if n == 32 else ' (UNVOLLSTAENDIG)'} | W6 Seeds 8000+sd: {seeds_ok}")
        print(f"  zeta: z = {zeta['z']:.4f} ({zeta['over']}/32)  z_can = {zeta['z_can']:.4f}  sigma(eta_hat) = {zeta['sigma_eta']:.6f}  "
              f"D_tm(cut) {zeta['D_tm_cut']:+.4f}  D^L(cut) {zeta['D_L_cut']:+.4f}  Var(s) {zeta['var_s']:.4f}")
        print(f"  GUE : z mean {zs.mean():.4f} std(ddof1) {zs.std(ddof=1):.4f} [min {zs.min():.3f} median {np.median(zs):.3f} max {zs.max():.3f}]")
        print(f"  A = {A:+.4f} (kanonisch {A_can:+.4f})   z_zeta > {below}/{n}, < {above}/{n}   |A| >= 3: {abs(A) >= 3}   ausserhalb aller: {outside}")
        print(f"  ENTSCHEIDUNG (PREREG P5): {'AUSSERHALB der Klasse' if crit else 'INNERHALB der Klasse'}")
        print(f"  Bootstrap (20000, Seed 11400) ueber die GUE-Welten: A in [{blo:+.3f}, {bhi:+.3f}]  | p (Gauss, zweiseitig) {p_gauss:.3g}, p (Rang, zweiseitig) {p_rank:.3g}")
        print(f"  Sekundaer D^L(cut): zeta {zeta['D_L_cut']:+.4f} vs GUE {DL.mean():+.4f} +- {DL.std(ddof=1):.4f}  A_level {A_level:+.3f}")
        print(f"  S1 Var GUE/zeta (mittlere Var, roh) = {vr:.3f}  [Anker W2 4.39; parameterfreie Vorhersage W4 4.36]")
        out[var] = dict(complete=(n == 32), n_gue=n, zeta=zeta, z_gue=[float(v) for v in zs], z_gue_can=[float(v) for v in zc],
                        mean_z=float(zs.mean()), std_z=float(zs.std(ddof=1)), A=A, A_can=A_can, below=below, above=above,
                        outside_all=bool(outside), criterion_outside=bool(crit), A_bootstrap95=[float(blo), float(bhi)],
                        p_gauss_two_sided=p_gauss, p_rank_two_sided=p_rank, A_level_DL=A_level, DL_gue_mean=float(DL.mean()),
                        DL_gue_std=float(DL.std(ddof=1)), var_ratio_gue_over_zeta=vr, seeds_ok=bool(seeds_ok),
                        gue={str(s): G[s] for s in sds})
        # W5 Gauge-Probe je Welt
        allw = [zeta] + [G[s] for s in sds]
        mx = max(abs(v["z"] - v["z_can"]) for v in allw); mnd = min(abs(v["delta"]) for v in allw)
        spr = max(v["delta_spread"] for v in allw); sm = max(abs(v["summ"] - 1) for v in allw)
        w5 = bool(mx < 1e-6 and mnd > 1e-3 and spr < 1e-9)
        print(f"  W5 Gauge ({len(allw)} Welten): max|z_tm - z_can| = {mx:.2e}; min|delta(cut)| = {mnd:.4f} (Niveaus verschieden); "
              f"max Spannweite delta ueber r = {spr:.2e}; max|sum m - 1| = {sm:.1e}  => {'PASS' if w5 else 'FAIL'}")
        out[var]["W5"] = dict(max_dz=float(mx), min_abs_delta=float(mnd), max_delta_spread=float(spr), passed=w5)
    # W4 identische Entfaltung: Kontrollausgabe beidseitig
    print("-" * 110)
    print("W4 IDENTISCHE ENTFALTUNG -- Kontrollausgabe beidseitig (Kernabstaende, Mittel und Var der entfalteten Abstaende)")
    ctrl = {}
    for var in ("semi", "poly9a"):
        lv = load_variant(var)
        if lv is None:
            continue
        zeta, Wz, G, GW = lv
        gz = Wz["gext"]
        if var == "semi":
            uz = nbar_f(gz)
            how_z, how_g = "zeta: N(T) (glatte Zaehlfunktion) an den rohen Ordinaten", "GUE: Halbkreis-Zaehlfunktion M(1/2 + x sqrt(R^2-x^2)/(pi R^2) + arcsin(x/R)/pi), R = 2 sqrt(2M)"
        else:
            uz = np.asarray(Wz["counts"], float)
            how_z, how_g = "zeta: polyfit Grad 9 ueber #1306-#2055 (750 Niveaus; Pad 200 unten / 0 oben)", "GUE: polyfit Grad 9 ueber Raenge i0-200 .. i0+549 (750 Niveaus; Pad 200 / 0)"
        sz = np.diff(uz)[K:K + N - 1]
        sg = np.concatenate([np.diff(np.asarray(GW[s]["counts"], float))[K:K + N - 1] for s in sorted(GW)])
        rt = max(float(np.max(np.abs(nbar_f(GW[s]["gext"]) - (np.asarray(GW[s]["counts"], float) + 1530)))) for s in sorted(GW))
        print(f"  ({'i' if var == 'semi' else 'ii'}) {how_z}\n       {how_g}")
        print(f"       Kern-Abstaende: zeta <s> {sz.mean():.4f} Var {sz.var():.4f} | GUE (alle Welten) <s> {sg.mean():.4f} Var {sg.var():.4f}"
              f" | Rueckabbildung GUE: max|N(gext) - (counts + 1530)| = {rt:.1e} (beide Seiten im selben N(T)-Koordinatensystem)")
        ctrl[var] = dict(zeta_mean_s=float(sz.mean()), zeta_var_s=float(sz.var()), gue_mean_s=float(sg.mean()), gue_var_s=float(sg.var()),
                         roundtrip_gue=rt, zeta=how_z, gue=how_g)
    out["W4_unfolding_control"] = ctrl
    RES["P5"] = out


# ======================================================================================== P3
def part_P3():
    fm, fp = f"{WD}/blind_W4_meas.npz", f"{WD}/blind_W4_pred.npz"
    if not (os.path.exists(fm) and os.path.exists(fp)):
        print("P3: Blind-Welten FEHLEN"); return
    m, p = np.load(fm), np.load(fp)
    wm, _ = world(fm); wp, _ = world(fp)
    row = dict(z_meas=wm["z"], over_meas=wm["over"], z_pred=wp["z"], over_pred=wp["over"], span=[int(v) for v in m["span"]])
    for g, B in (("tm", "Btm"), ("can", "Bcan")):
        Dm = (m[g] - m[B].mean(0))[:CUT]; Dp = (p[g] - p[B].mean(0))[:CUT]
        subs = []
        for sel in (slice(0, 8), slice(8, 16), slice(16, 24), slice(24, 32)):
            Dm_ = (m[g] - m[B][sel].mean(0))[:CUT]; Dp_ = (p[g] - p[B][sel].mean(0))[:CUT]
            subs.append(dict(ratio=float(Dp_[-1] / Dm_[-1]), corr=float(np.corrcoef(Dm_, Dp_)[0, 1])))
        row[g] = dict(D_meas_cut=float(Dm[-1]), D_pred_cut=float(Dp[-1]), ratio=float(Dp[-1] / Dm[-1]),
                      corr=float(np.corrcoef(Dm, Dp)[0, 1]), subsets=subs, sem_null=float(m[B][:, CUT - 1].std(ddof=1) / np.sqrt(NPERM)),
                      profile_meas=[float(v) for v in Dm], profile_pred=[float(v) for v in Dp])
    corr, ratio = row["can"]["corr"], row["can"]["ratio"]
    ok_c, ok_r = corr >= 0.970, 0.85 <= ratio <= 1.15
    dec = "BESTAETIGT" if (ok_c and ok_r) else "FALSIFIED-on-W4"
    print("-" * 110)
    print(f"P3 BLINDVORHERSAGE W4 (#{row['span'][0]}-#{row['span'][1]}): w_pred = (log(g/2pi))^-2 exp(eta_hat) vs w_meas = 1/|zeta'|^2, permB 700+s")
    for g in ("tm", "can"):
        r = row[g]
        print(f"  [{g:3s}] D_meas(cut) {r['D_meas_cut']:+.4f}  D_pred(cut) {r['D_pred_cut']:+.4f}  Verhaeltnis {r['ratio']:.4f}  Profil-corr {r['corr']:.4f}"
              f"  | 4x8 permB: Verh. {min(s['ratio'] for s in r['subsets']):.3f}..{max(s['ratio'] for s in r['subsets']):.3f}; SEM Null {r['sem_null']:.3f}")
    print(f"  z_meas {wm['z']:.3f} ({wm['over']}/32)  z_pred {wp['z']:.3f} ({wp['over']}/32)  | W5: |dz| meas {abs(wm['z']-wm['z_can']):.1e}, pred {abs(wp['z']-wp['z_can']):.1e}")
    print(f"  KRITERIUM (gauge-invariant, kanonisch): corr {corr:.4f} >= 0.970: {ok_c} | D^L_pred/D^L_meas {ratio:.4f} in [0.85, 1.15]: {ok_r}  => P3 {dec}")
    row.update(decision=dec, corr_ok=bool(ok_c), ratio_ok=bool(ok_r))
    RES["P3"] = row


# ======================================================================================== P6
def p6_for(var, C, with_surr):
    lv = load_variant(var)
    if lv is None:
        return None
    zeta, Wz, G, GW = lv
    rp, rg = np.array(C["rho_prim"][1:11]), np.array(C["rho_gue"][1:11])
    eta = np.asarray(Wz["eta"], float)
    rh = rho_vec(eta)
    d_prim, d_gue = float(np.linalg.norm(rh - rp)), float(np.linalg.norm(rh - rg))
    dg = {s: float(np.linalg.norm(rho_vec(np.asarray(GW[s]["eta_raw"], float)) - rp)) for s in sorted(GW)}
    dgg = {s: float(np.linalg.norm(rho_vec(np.asarray(GW[s]["eta_raw"], float)) - rg)) for s in sorted(GW)}
    dmin = min(dg.values())
    trifft = (d_prim < d_gue) and (d_prim < dmin) and (d_prim <= 0.84)
    verfehlt = d_prim >= d_gue
    dec = "TRIFFT" if trifft else ("VERFEHLT" if verfehlt else "UNENTSCHIEDEN")
    var_eta = float(np.mean(eta ** 2))
    sat = var_eta < 1.96
    sr = np.array([GW[s]["sig_raw"] for s in sorted(GW)]); vr = float((sr ** 2).mean() / np.std(eta) ** 2)
    res = dict(rho_hat=[float(v) for v in rh], rho_prim=[float(v) for v in rp], rho_gue=[float(v) for v in rg],
               d_prim=d_prim, d_gue=d_gue, d_prim_gue_worlds=dg, d_gue_gue_worlds=dgg, d_prim_gue_min=dmin,
               d_prim_gue_q05=float(np.percentile(list(dg.values()), 5)), d_prim_gue_q50=float(np.median(list(dg.values()))),
               d_prim_gue_mean=float(np.mean(list(dg.values()))), d_prim_gue_std=float(np.std(list(dg.values()), ddof=1)),
               n_gue=len(dg), P6a=dec, var_eta_hat=var_eta, P6b_saturation=bool(sat), var_ratio_gue_over_zeta=vr,
               rho_gue_worlds={str(s): [float(v) for v in rho_vec(np.asarray(GW[s]["eta_raw"], float))] for s in sorted(GW)})
    if with_surr:
        from w4prep_lib import nbar_inv_f
        from w4prep_bls import iaaft
        gext = np.asarray(Wz["gext"], float); s = np.diff(nbar_f(gext)); x0 = nbar_f(gext[0])
        dsp, dsg, rho1 = [], [], []
        for i in range(200):
            rng = np.random.default_rng(10000 + i)
            ss = iaaft(s, rng)
            xs = x0 + np.concatenate([[0.0], np.cumsum(ss)])
            gs = np.array([nbar_inv_f(v, T0=gext[0]) for v in xs])
            r_ = rho_vec(eta_hat_from(gs))
            dsp.append(float(np.linalg.norm(r_ - rp))); dsg.append(float(np.linalg.norm(r_ - rg))); rho1.append(float(r_[0]))
        res["surrogates"] = dict(n=200, seeds="10000+s", d_prim=dsp, d_gue=dsg, rho1=rho1,
                                 d_prim_q=[float(np.percentile(dsp, q)) for q in (5, 50, 95)],
                                 d_gue_q=[float(np.percentile(dsg, q)) for q in (5, 50, 95)],
                                 frac_d_prim_le_real=float(np.mean(np.array(dsp) <= d_prim)))
    return res


def part_P6(variants=("semi",), with_surr=True):
    from scipy.stats import norm
    C, h = curves()
    print("-" * 110)
    print(f"W7: w4_prediction_curves.json GELESEN, sha256 {h} (nicht neu erzeugt); rho_prim(1) {C['rho_prim'][1]:.4f}, rho_gue(1) {C['rho_gue'][1]:.4f}, "
          f"R_prim(0) {C['R_prim'][0]:.4f}, R_gue(0) {C['R_gue'][0]:.4f}")
    for var in variants:
        r = p6_for(var, C, with_surr and var == "semi")
        if r is None:
            print(f"P6 ({var}): Welten FEHLEN"); continue
        key = "P6" if var == "semi" else "S5_P6_poly9a"
        tag = "(i) PRIMAER" if var == "semi" else "(ii) S5, explorativ"
        print(f"P6 {tag}: n_GUE = {r['n_gue']}")
        print("  k        : " + " ".join(f"{k:7d}" for k in range(1, 11)))
        print("  rho_hat  : " + " ".join(f"{v:+7.3f}" for v in r["rho_hat"]))
        print("  rho_prim : " + " ".join(f"{v:+7.3f}" for v in r["rho_prim"]))
        print("  rho_gue  : " + " ".join(f"{v:+7.3f}" for v in r["rho_gue"]))
        print(f"  P6a: d_prim = {r['d_prim']:.4f}  d_gue = {r['d_gue']:.4f}  | GUE-Welten d_prim: min {r['d_prim_gue_min']:.4f} "
              f"median {r['d_prim_gue_q50']:.4f} (mean {r['d_prim_gue_mean']:.3f} +- {r['d_prim_gue_std']:.3f})")
        print(f"       d_prim < d_gue: {r['d_prim'] < r['d_gue']} | d_prim < min(GUE): {r['d_prim'] < r['d_prim_gue_min']} | d_prim <= 0.84: {r['d_prim'] <= 0.84}"
              f"  => P6a {r['P6a']}")
        print(f"  P6b: Var(eta_hat_W4) = {r['var_eta_hat']:.4f}  (Vorhersage 0.939, RMT 4.09, Schwelle 1.96)  => "
              f"{'SAETTIGUNG WIE VORHERGESAGT' if r['P6b_saturation'] else 'KEINE Saettigung wie vorhergesagt'}")
        print(f"       Var_GUE(W4-Welten)/Var_zeta(W4) = {r['var_ratio_gue_over_zeta']:.3f}  gegen parameterfreie Vorhersage 4.36 (W2-Messung 4.39)")
        if "surrogates" in r:
            s = r["surrogates"]
            print(f"  Kalibrierband IAAFT (200, Seeds 10000+s; NICHT Kriterium): d_prim 5/50/95 % = {s['d_prim_q'][0]:.3f}/{s['d_prim_q'][1]:.3f}/{s['d_prim_q'][2]:.3f}"
                  f"  (echt {r['d_prim']:.3f}; Anteil Surrogate <= echt {s['frac_d_prim_le_real']:.2f});  d_gue 50 % {s['d_gue_q'][1]:.3f}")
        # Holm-Vorbereitung: p-Werte der 'trifft'-Richtung unter zwei deklarierten Konventionen
        dgv = np.array(list(r["d_prim_gue_worlds"].values()))
        z6 = (r["d_prim"] - dgv.mean()) / dgv.std(ddof=1)
        r["p_gauss_one_sided"] = float(norm.cdf(z6)); r["z_d_prim_vs_gue"] = float(z6)
        r["p_rank_one_sided"] = float((1 + int((dgv <= r["d_prim"]).sum())) / (len(dgv) + 1))
        print(f"  (Holm-Vorbereitung) z(d_prim gegen GUE-Welten) = {z6:+.2f}: p Gauss (einseitig) {r['p_gauss_one_sided']:.3g}, p Rang {r['p_rank_one_sided']:.3g}")
        RES[key] = r


# ======================================================================================== S
def part_S():
    from w4prep_power import periodogram_peak, template_stat, LOG2
    print("-" * 110)
    # S3 Primperiode auf der entfalteten Abstandsfolge (w4prep_power-Kalibrierblock, woertlich)
    gext, g, zp, span = L.window_ext("W4")
    x = nbar_f(gext); s = np.diff(x)
    Lg = np.log(g / (2 * np.pi)); Pp = float(np.mean(Lg / LOG2))
    bw = (1.0 / (Pp * 1.25), 1.0 / (Pp * 0.8))
    fp, pk, med = periodogram_peak(s - s.mean(), bw)
    eh = eta_hat_from(gext); fpe, pke, mede = periodogram_peak(eh, bw)
    d = s - s.mean()
    tW4 = gext[1:]                                              # Hoehe der Abstaende (rechtes Niveau), echte W4-Hoehen
    tW2 = L.load_zeros(976, 1525)[1:]                           # W2-Hoehen (konsumiert) als Gegenhypothese des Templates
    A4, A2 = template_stat(d, tW4), template_stat(d, tW2)
    print(f"S3 (explorativ) Primperiode p = 2 auf der entfalteten Abstandsfolge W4 (#{span[0]}-#{span[1]}, 549 Abstaende):")
    print(f"  vorhergesagt log(t/2pi)/log 2: {Lg[0]/LOG2:.3f}..{Lg[-1]/LOG2:.3f}, Mittel {Pp:.3f}  [PREP: 8.502; W2 8.076 -> gemessen 8.08]")
    print(f"  Periodogramm-Peak (Hann, NFFT 32768): {1/fp:.3f} Niveaus (Peak/Median {pk/med:.1f});  Abweichung {1/fp - Pp:+.3f};  Verschiebung gegen W2-Peak 8.08: {1/fp - 8.08:+.3f} (vorhergesagt +0.425)")
    print(f"  eta_hat (Nebenwert): {1/fpe:.3f} (Peak/Median {pke/mede:.1f});  Chirp-Template LS-Amplitude^2: W4-Hoehen {A4:.2e} vs W2-Hoehen {A2:.2e}")
    RES["S3"] = dict(P_pred_mean=Pp, P_pred_range=[float(Lg[0] / LOG2), float(Lg[-1] / LOG2)], P_peak_spacings=float(1 / fp), snr=float(pk / med),
                     P_peak_etahat=float(1 / fpe), template_W4=A4, template_W2=A2, shift_vs_W2_peak=float(1 / fp - 8.08))
    # S4 R10C-Deskriptiva auf W4 (D6, D7, Drift der zeta'-Welt)
    lv = load_variant("semi")
    if lv is not None:
        zeta, Wz, G, GW = lv
        d7 = {}
        print("S4 (explorativ) R10C-Deskriptiva auf W4, Variante (i):  D7 (zeta - mean GUE)/std")
        for key in ("rho1", "rho2", "rho5", "rho10", "lowfrac", "kurt"):
            gv = np.array([G[sd]["spec"][key] for sd in sorted(G)])
            zsc = float((zeta["spec"][key] - gv.mean()) / gv.std(ddof=1))
            d7[key] = dict(zeta=zeta["spec"][key], gue_mean=float(gv.mean()), gue_std=float(gv.std(ddof=1)), zscore=zsc)
            print(f"    {key:8s}: zeta {zeta['spec'][key]:+.3f}   GUE {gv.mean():+.3f} +- {gv.std(ddof=1):.3f}   z {zsc:+.1f}   [W2: zeta 0.416/-0.265/-0.196/+0.214/0.087/-0.27]")
        vs = np.array([G[sd]["var_s"] for sd in sorted(G)])
        print(f"    D6 Var(entfaltete Abstaende): zeta {zeta['var_s']:.4f}  GUE {vs.mean():.4f} +- {vs.std(ddof=1):.4f}  [W2: 0.1513 / 0.1832]")
        S4 = dict(D7=d7, D6=dict(zeta=zeta["var_s"], gue_mean=float(vs.mean()), gue_std=float(vs.std(ddof=1))))
        if os.path.exists(f"{WD}/blind_W4_meas.npz"):
            wm, _ = world(f"{WD}/blind_W4_meas.npz")
            print(f"    Drift der zeta'-Welt (1/|zeta'|^2) auf W4: z = {wm['z']:.4f} ({wm['over']}/32), D_tm(cut) {wm['D_tm_cut']:+.4f}, D^L(cut) {wm['D_L_cut']:+.4f}  [W2: 14.62, +0.8745/-0.2149]")
            S4["zprime_world"] = dict(z=wm["z"], over=wm["over"], D_tm_cut=wm["D_tm_cut"], D_L_cut=wm["D_L_cut"], sigma_eta=wm["sigma_eta"])
        RES["S4"] = S4
    if "P5" in RES and RES["P5"].get("semi", {}).get("complete"):
        RES["S1"] = dict(var_ratio_semi=RES["P5"]["semi"]["var_ratio_gue_over_zeta"],
                         var_ratio_poly9a=RES["P5"].get("poly9a", {}).get("var_ratio_gue_over_zeta"))
        print(f"S1 (explorativ) Var GUE/zeta auf W4: (i) {RES['S1']['var_ratio_semi']:.3f}, (ii) {RES['S1']['var_ratio_poly9a']}  [Anker W2 4.39; Vorhersage 4.36]")
    part_P6(variants=("poly9a",), with_surr=False)            # S5


if __name__ == "__main__":
    if PART == "P5":
        part_P5()
    elif PART == "P3":
        part_P3()
    elif PART == "P6":
        part_P6(("semi",), True)
    elif PART == "S":
        part_S()
    json.dump(RES, open(OUT, "w"), indent=1)
    print(f"{OUT} aktualisiert ({PART}) | " + L.guard_report())
