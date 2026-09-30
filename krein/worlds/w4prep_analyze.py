#!/usr/bin/env python3
"""Sprint W4-PREP -- Auswertung (liest worlds/*.npz und worlds_r10c/*.npz; rechnet NICHTS an Saiten neu).

Aufgabe C (identische Entfaltung, PREREG par.4 / DR-Nachlese N6a):
  Baseline  = R10C-Originaldateien (GUE poly9, zeta roh)          -> A_R10C (Anker -1.83) mit DIESER Auswertekette
  Variante (i)  semi   = GUE Halbkreis-Zaehlfunktion, zeta roh (analytische Dichte beidseitig)
  Variante (ii) poly9a = polyfit Grad 9 beidseitig (Pad 200/0), zeta entfaltet + rueckgefaltet
  Je Variante: z je Welt WOERTLICH nach round7_window (zstat), A = (z_zeta - mean z_GUE)/std(ddof=1), Rang,
  Kriterium R10C (A >= 3 UND z_zeta > alle), D^L(cut)-Niveau (gauge-invariant), D6 Var(entfaltete Abstaende),
  D7 Formkennzahlen (rho_1, rho_2, rho_5, rho_10, lowfrac, kurt) zeta vs GUE mit (zeta - mean)/std.
  Robustheit: |A_var - A_R10C| / |A_R10C| (Startprompt: 20 %) und Erhalt der Entscheidung + der D7-Defizite.
Waechter W2 (Anker): Bit-Identitaet der zeta-Welten mit den R10C-Dateien; poly9-Entfaltung sd00 bitgleich.
Waechter W3 (Gauge): max |z_tm - z_can| ueber alle Welten; delta = D_tm - D^L konstant in r.
Aufgabe A3 (Blind): D_pred/D_meas und Profil-corr (beide Gauges) auf W3 (Anker 1.077 / 0.987), W2, W1s;
  permB-Teilmengen-Sensitivitaet des Niveauverhaeltnisses.
P6-Null: d_prim, d_gue der GUE-Welten gegen R_prim/R_gue (W2-Hoehe, aus w4prep_bls.json), roh + gematcht + normiert.

Aufruf: python3 w4prep_analyze.py   -> Konsole + w4prep_analyze.json
"""
import glob, json, os, sys
import numpy as np
from w4prep_lib import (N, K, BS, CUT, NPERM, zstat, drift_profile, nbar_f, spectral_summary, within_block_autocorr, blockcenter)

R = {}
VARIANTS = {
    "poly9_R10C": dict(gue="worlds_r10c/gue_matched_sd*.npz", zeta="worlds/zeta_etahat.npz", note="R10C-Original (nicht identisch)"),
    "semi":       dict(gue="worlds/gue_semi_matched_sd*.npz", zeta="worlds/zeta_etahat.npz", note="Variante (i): analytische Dichte beidseitig"),
    "poly9a":     dict(gue="worlds/gue_poly9a_matched_sd*.npz", zeta="worlds/zeta_poly9a.npz", note="Variante (ii): Polynom Grad 9 beidseitig"),
}
A_ANCHOR = -1.83
D7_R10C = dict(rho1=(0.776, 0.025), rho2=(0.467, 0.055), rho5=(0.058, 0.056), rho10=(-0.257, 0.063), lowfrac=(0.626, 0.044), kurt=(0.09, 0.29))


def world(path):
    W = np.load(path)
    z_tm, d_tm, loo, k_tm = zstat(W["tm"], W["Btm"])
    z_cn, d_cn, loo_c, k_cn = zstat(W["can"], W["Bcan"])
    Dtm = drift_profile(W["tm"], W["Btm"]); Dcn = drift_profile(W["can"], W["Bcan"])
    delta = Dtm - Dcn
    eta = W["eta"] if "eta" in W.files else blockcenter(np.log(W["w"]))     # Blind-Welten speichern eta_hat + w
    if "counts" in W.files and W["counts"].size > 0:
        s = np.diff(W["counts"])
    else:
        s = np.diff(nbar_f(W["gext"]))
    out = dict(z=float(z_tm), z_can=float(z_cn), over=int(k_tm), over_can=int(k_cn), d=float(d_tm),
               loo_mean=float(loo.mean()), loo_std=float(loo.std(ddof=1)),
               D_tm_cut=float(Dtm[-1]), D_L_cut=float(Dcn[-1]), delta=float(delta[-1]),
               delta_spread=float(delta.max() - delta.min()), sigma_eta=float(np.std(eta)),
               PR=float(1.0 / (W["w"] ** 2).sum()), summ=float(W["summ"]),
               var_s=float(s.var()), mean_s=float(s.mean()), n_s=int(len(s)),
               spec=spectral_summary(eta))
    for k in ("sig_raw", "scale", "seed"):
        if k in W.files:
            out[k] = float(W[k])
    return out, W


def A_rank(zz, zg, ddof=1):
    zg = np.asarray(zg, float)
    return float((zz - zg.mean()) / zg.std(ddof=ddof)), int((zg < zz).sum()), len(zg), float(zg.mean()), float(zg.std(ddof=ddof))


def maxdiff(a, b):
    return float(np.max(np.abs(np.asarray(a, float) - np.asarray(b, float))))


def main():
    print("=" * 110)
    print("WAECHTER W2 -- Bit-Identitaet mit den R10C-Originaldateien (worlds_r10c/)")
    ident = {}
    for name in ("zeta_etahat", "zeta_zprime"):
        a, b = f"worlds/{name}.npz", f"worlds_r10c/{name}.npz"
        if os.path.exists(a) and os.path.exists(b):
            A_, B_ = np.load(a), np.load(b)
            d = {k: maxdiff(A_[k], B_[k]) for k in ("gext", "eta", "w", "tm", "can", "Btm", "Bcan")}
            ident[name] = d
            print(f"  {name}: max|Diff| " + ", ".join(f"{k} {v:.1e}" for k, v in d.items()))
    # poly9-Entfaltung sd00 bitgleich?
    try:
        from w4prep_worlds import gue_gext
        gext_p9, counts_p9, _ = gue_gext(0, "poly9")
        B0 = np.load("worlds_r10c/gue_matched_sd00.npz")
        d_g, d_c = maxdiff(gext_p9, B0["gext"]), maxdiff(counts_p9, B0["counts"])
        ident["gue_sd00_poly9"] = dict(gext=d_g, counts=d_c, sig_raw_r10c=float(B0["sig_raw"]))
        print(f"  gue sd00, eigene poly9-Entfaltung vs R10C: max|Diff gext| = {d_g:.1e}, max|Diff counts| = {d_c:.1e}, "
              f"sigma_raw(R10C) = {float(B0['sig_raw']):.6f}")
        # Wie weit liegen semi / poly9a von poly9 entfernt (in Einheiten des mittleren Abstands)?
        for var in ("semi", "poly9a"):
            f = f"worlds/gue_{var}_matched_sd00.npz"
            if os.path.exists(f):
                S0 = np.load(f)
                dc = S0["counts"] - B0["counts"]
                ident[f"gue_sd00_{var}_vs_poly9"] = dict(counts_maxabs=float(np.max(np.abs(dc))), counts_std=float(dc.std()),
                                                         sig_raw=float(S0["sig_raw"]))
                print(f"  gue sd00, {var:6s} vs poly9: Entfaltungsdifferenz (Niveaus) max {np.max(np.abs(dc)):.3f}, std {dc.std():.3f}; "
                      f"sigma_raw {float(S0['sig_raw']):.6f} vs {float(B0['sig_raw']):.6f}")
    except Exception as e:
        print("  (poly9-Nachbau uebersprungen:", e, ")")
    R["W2_identity"] = ident

    # ---------------- Varianten
    allw = []
    VR = {}
    for var, cfg in VARIANTS.items():
        files = sorted(glob.glob(cfg["gue"]))
        if not os.path.exists(cfg["zeta"]) or not files:
            print("-" * 110); print(f"{var}: FEHLT (zeta {os.path.exists(cfg['zeta'])}, GUE-Welten {len(files)})")
            VR[var] = dict(n_gue=len(files), complete=False)
            continue
        zeta, _ = world(cfg["zeta"])
        G = {}
        for f in files:
            sd = int(f.split("_sd")[1][:2])
            G[sd], _ = world(f)
        allw += [zeta] + list(G.values())
        sds = sorted(G)
        zs = np.array([G[s]["z"] for s in sds]); zc = np.array([G[s]["z_can"] for s in sds])
        A, below, n, mu, sd_ = A_rank(zeta["z"], zs)
        Ac = A_rank(zeta["z_can"], zc)
        DL = np.array([G[s]["D_L_cut"] for s in sds]); AL = A_rank(zeta["D_L_cut"], DL)
        Dt = np.array([G[s]["D_tm_cut"] for s in sds]); At = A_rank(zeta["D_tm_cut"], Dt)
        crit = (A >= 3) and (below == n)
        sr = np.array([G[s]["sig_raw"] for s in sds])
        vr_gue_over_zeta = (sr ** 2).mean() / zeta["sigma_eta"] ** 2
        vs = np.array([G[s]["var_s"] for s in sds])
        complete = len(sds) == 32
        print("-" * 110)
        print(f"VARIANTE {var}: {cfg['note']}  | n_GUE = {n}{'' if complete else '  (UNVOLLSTAENDIG)'}")
        print(f"  zeta: z = {zeta['z']:.4f} ({zeta['over']}/{NPERM})  z_can = {zeta['z_can']:.4f}  sigma(eta_hat) = {zeta['sigma_eta']:.6f}  "
              f"D_tm(cut) = {zeta['D_tm_cut']:+.4f}  D^L(cut) = {zeta['D_L_cut']:+.4f}  Var(s) = {zeta['var_s']:.4f} (<s> = {zeta['mean_s']:.4f})")
        print(f"  GUE : z mean {mu:.4f} std {sd_:.4f} [min {zs.min():.3f}, median {np.median(zs):.3f}, max {zs.max():.3f}]  "
              f"sigma_raw mean {sr.mean():.4f}  Var GUE/zeta (mittl. Var) {vr_gue_over_zeta:.3f}  Var(s) {vs.mean():.4f} +- {vs.std(ddof=1):.4f}")
        print(f"  PRIMAER: A = {A:+.4f}  (kanonische Gauge {Ac[0]:+.4f})   z_zeta > {below}/{n}   "
              f"KRITERIUM: {'UEBERSCHUSS' if crit else 'KEIN UEBERSCHUSS jenseits der GUE-Klasse'}")
        print(f"  SEKUNDAER (ii) D^L(cut): zeta {zeta['D_L_cut']:+.4f} vs GUE {AL[3]:+.4f} +- {AL[4]:.4f}  A_level = {AL[0]:+.3f}  (D^L_zeta > {AL[1]}/{n})"
              f"   [Kontrast total-mass, gauge-abh.: A = {At[0]:+.3f}]")
        # Bootstrap A ueber die Welten (R10C: 20000, Seed 12345)
        rng = np.random.default_rng(12345)
        bs = []
        for _ in range(20000):
            s_ = rng.choice(zs, size=len(zs), replace=True)
            if s_.std(ddof=1) > 0:
                bs.append((zeta["z"] - s_.mean()) / s_.std(ddof=1))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  Bootstrap (20000, Seed 12345) ueber GUE-Welten: A in [{lo:+.3f}, {hi:+.3f}] (95 %)")
        # D7
        print("  D7 Formkennzahlen (innerhalb der 25er-Bloecke), skaleninvariant:")
        d7 = {}
        for key in ("rho1", "rho2", "rho5", "rho10", "lowfrac", "kurt"):
            g = np.array([G[s]["spec"][key] for s in sds])
            zsc = (zeta["spec"][key] - g.mean()) / g.std(ddof=1)
            ref = D7_R10C[key]
            d7[key] = dict(zeta=float(zeta["spec"][key]), gue_mean=float(g.mean()), gue_std=float(g.std(ddof=1)), zscore=float(zsc),
                           r10c_report=list(ref))
            print(f"    {key:8s}: zeta {zeta['spec'][key]:+.3f}   GUE {g.mean():+.3f} +- {g.std(ddof=1):.3f}   (zeta - mean)/std = {zsc:+.1f}"
                  f"   [R10C-Report GUE poly9: {ref[0]:+.3f} +- {ref[1]:.3f}]")
        # D6
        d6 = dict(zeta=zeta["var_s"], gue_mean=float(vs.mean()), gue_std=float(vs.std(ddof=1)),
                  zscore=float((zeta["var_s"] - vs.mean()) / vs.std(ddof=1)))
        print(f"  D6 Var(entfaltete Abstaende): zeta {zeta['var_s']:.4f}  GUE {vs.mean():.4f} +- {vs.std(ddof=1):.4f}  "
              f"(zeta - mean)/std = {d6['zscore']:+.1f}   [R10C-Report: 0.151 / 0.185 (sd0)]")
        # W3 innerhalb der Variante
        mx = max(abs(v["z"] - v["z_can"]) for v in [zeta] + list(G.values()))
        VR[var] = dict(n_gue=n, complete=complete, zeta=zeta, gue={str(s): G[s] for s in sds},
                       A=A, A_can=Ac[0], below=below, mean_z=mu, std_z=sd_, criterion_excess=bool(crit),
                       A_bootstrap95=[float(lo), float(hi)], A_level_DL=AL[0], DL_gue_mean=AL[3], DL_gue_std=AL[4], DL_below=AL[1],
                       A_contrast_Dtm=At[0], var_ratio_gue_over_zeta=float(vr_gue_over_zeta), sig_raw_mean=float(sr.mean()),
                       D7=d7, D6=d6, max_dz_gauge=float(mx))
    R["variants"] = VR

    # ---------------- Robustheit
    print("=" * 110)
    print("ROBUSTHEIT ueber die Entfaltungen (Startprompt C: 20 %-Kriterium fuer A; PREREG: 'Effekt muss beide Varianten ueberleben')")
    base = VR.get("poly9_R10C", {})
    rob = {}
    if base.get("A") is not None:
        print(f"  Baseline R10C (Originaldateien, eigene Auswertekette): A = {base['A']:+.4f}  (Anker {A_ANCHOR:+.2f}; Diff {base['A']-A_ANCHOR:+.4f})")
        rob["A_baseline"] = base["A"]; rob["A_anchor"] = A_ANCHOR
        for var in ("semi", "poly9a"):
            v = VR.get(var, {})
            if v.get("A") is None:
                continue
            rel = abs(v["A"] - base["A"]) / abs(base["A"])
            same_dec = (v["criterion_excess"] == base["criterion_excess"])
            d7ok = all(np.sign(v["D7"][k]["zscore"]) == np.sign(base["D7"][k]["zscore"]) and abs(v["D7"][k]["zscore"]) > 3
                       for k in ("rho1", "rho2", "lowfrac"))
            rob[var] = dict(A=v["A"], rel_dev=float(rel), within_20pct=bool(rel <= 0.20), decision_same=bool(same_dec),
                            rank=f"{v['below']}/{v['n_gue']}", D7_deficit_preserved=bool(d7ok), complete=v["complete"])
            print(f"  {var:7s}: A = {v['A']:+.4f}  rel. Abweichung {100*rel:.1f} % {'<=' if rel <= 0.2 else '>'} 20 %  | Entscheidung gleich: {same_dec}  "
                  f"| Rang {v['below']}/{v['n_gue']}  | D7-Defizit (rho1, rho2, lowfrac, |z|>3, gleiches Vorzeichen): {d7ok}"
                  f"{'' if v['complete'] else '  (UNVOLLSTAENDIG)'}")
    R["robustness"] = rob

    # ---------------- W3 Gauge ueber alle Welten
    if allw:
        mx = max(abs(v["z"] - v["z_can"]) for v in allw)
        mnd = min(abs(v["delta"]) for v in allw); spr = max(v["delta_spread"] for v in allw); sm = max(abs(v["summ"] - 1) for v in allw)
        print("-" * 110)
        print(f"WAECHTER W3 (Gauge) ueber alle {len(allw)} Welten: max |z_tm - z_can| = {mx:.2e};  min |delta| = {mnd:.4f};  "
              f"max Spannweite delta ueber r = {spr:.2e};  max |sum m - 1| = {sm:.2e}  => {'PASS' if mx < 1e-6 and mnd > 1e-3 else 'FAIL'}")
        R["W3_gauge_all"] = dict(n=len(allw), max_dz=float(mx), min_abs_delta=float(mnd), max_delta_spread=float(spr), max_summ_dev=float(sm),
                                 passed=bool(mx < 1e-6 and mnd > 1e-3))

    # ---------------- Blindvorhersage
    print("=" * 110)
    print("AUFGABE A3 -- Blindvorhersage (zeta'-frei): w_pred = (log(g/2pi))^-2 exp(eta_hat) vs w_meas = 1/|zeta'|^2")
    BL = {}
    for win in ("W3", "W2", "W1s"):
        fm, fp = f"worlds/blind_{win}_meas.npz", f"worlds/blind_{win}_pred.npz"
        if not (os.path.exists(fm) and os.path.exists(fp)):
            print(f"  {win}: FEHLT"); BL[win] = dict(complete=False); continue
        m, p = np.load(fm), np.load(fp)
        wm, _ = world(fm); wp, _ = world(fp)
        row = dict(z_meas=wm["z"], over_meas=wm["over"], z_pred=wp["z"], over_pred=wp["over"], span=[int(v) for v in m["span"]])
        for g, B in (("tm", "Btm"), ("can", "Bcan")):
            Dm = (m[g] - m[B].mean(0))[:CUT]; Dp = (p[g] - p[B].mean(0))[:CUT]
            ratio = Dp[-1] / Dm[-1]; corr = float(np.corrcoef(Dm, Dp)[0, 1])
            subs = []
            for sel in (slice(0, 8), slice(8, 16), slice(16, 24), slice(24, 32)):
                Dm_ = (m[g] - m[B][sel].mean(0))[:CUT]; Dp_ = (p[g] - p[B][sel].mean(0))[:CUT]
                subs.append(dict(ratio=float(Dp_[-1] / Dm_[-1]), corr=float(np.corrcoef(Dm_, Dp_)[0, 1]), D_meas=float(Dm_[-1]), D_pred=float(Dp_[-1])))
            sd_null = float(m[B][:, CUT - 1].std(ddof=1) / np.sqrt(NPERM))
            row[g] = dict(D_meas_cut=float(Dm[-1]), D_pred_cut=float(Dp[-1]), ratio=float(ratio), corr=corr,
                          permB_subsets_8=subs, D_null_sem_32=sd_null,
                          ratio_subset_range=[min(s["ratio"] for s in subs), max(s["ratio"] for s in subs)])
            print(f"  {win} [{g:3s}]: D_meas(cut) = {Dm[-1]:+.4f}  D_pred(cut) = {Dp[-1]:+.4f}  Verhaeltnis = {ratio:.4f}  Profil-corr = {corr:.4f}   "
                  f"| permB-Teilmengen (4x8 Seeds): Verhaeltnis {min(s['ratio'] for s in subs):.3f}..{max(s['ratio'] for s in subs):.3f}, "
                  f"corr {min(s['corr'] for s in subs):.4f}..{max(s['corr'] for s in subs):.4f}; SEM des Nullniveaus (32 Seeds) {sd_null:.3f}")
        print(f"       z_meas = {wm['z']:.3f} ({wm['over']}/32)  z_pred = {wp['z']:.3f} ({wp['over']}/32)  | Anker (W3): Verhaeltnis 1.077, Profil-corr 0.987")
        BL[win] = row
    R["blind"] = BL

    # ---------------- P6-Null aus GUE-Welten (R_prim/R_gue bei W2-Hoehe aus w4prep_bls.json)
    if os.path.exists("w4prep_bls.json"):
        Bj = json.load(open("w4prep_bls.json"))
        Rp = np.array(Bj["D3_linearization"]["W2"]["R_prim"]); Rg = np.array(Bj["D3_linearization"]["W2"]["R_gue"])
        real = Bj["D3_linearization"]["W2"]
        print("=" * 110)
        print("P6-NULL aus GUE-Welten: d_prim = ||R_meas(k) - R_prim(k)||, d_gue = ||R_meas - R_gue||, k = 1..10 (W2-Hoehe)")
        print(f"  zeta W2 (echt): d_prim {real['d_prim']:.4f}  d_gue {real['d_gue']:.4f}  | normiert d_prim_rho {real['d_prim_rho']:.4f}  d_gue_rho {real['d_gue_rho']:.4f}")
        def Rm(eta):
            v = np.mean(eta ** 2)
            return np.array([v if k == 0 else within_block_autocorr(eta, k) * v for k in range(0, 11)])
        P6 = {}
        for var, cfg in VARIANTS.items():
            files = sorted(glob.glob(cfg["gue"]))
            if not files:
                continue
            res = {}
            for key in ("eta_raw", "eta"):
                dp, dg, dpr, dgr = [], [], [], []
                for f in files:
                    W = np.load(f)
                    Rs = Rm(W[key])
                    dp.append(np.linalg.norm(Rs[1:] - Rp[1:])); dg.append(np.linalg.norm(Rs[1:] - Rg[1:]))
                    dpr.append(np.linalg.norm(Rs[1:] / Rs[0] - Rp[1:] / Rp[0])); dgr.append(np.linalg.norm(Rs[1:] / Rs[0] - Rg[1:] / Rg[0]))
                dp, dg, dpr, dgr = map(np.array, (dp, dg, dpr, dgr))
                res[key] = dict(n=len(files), d_prim_min=float(dp.min()), d_prim_q05=float(np.percentile(dp, 5)), d_prim_q50=float(np.percentile(dp, 50)),
                                d_gue_q50=float(np.percentile(dg, 50)), frac_prim_lt_gue=float((dp < dg).mean()),
                                d_prim_rho_min=float(dpr.min()), d_prim_rho_q05=float(np.percentile(dpr, 5)), d_prim_rho_q50=float(np.percentile(dpr, 50)),
                                d_gue_rho_q50=float(np.percentile(dgr, 50)), frac_rho_prim_lt_gue=float((dpr < dgr).mean()),
                                d_prim=[float(v) for v in dp], d_gue=[float(v) for v in dg], d_prim_rho=[float(v) for v in dpr], d_gue_rho=[float(v) for v in dgr])
                tag = "roh" if key == "eta_raw" else "gematcht"
                print(f"  {var:10s} ({len(files):2d} Welten, eta_hat {tag:8s}): d_prim min {dp.min():.3f} 5% {np.percentile(dp,5):.3f} 50% {np.percentile(dp,50):.3f} | "
                      f"d_gue 50% {np.percentile(dg,50):.3f} | d_prim<d_gue {int((dp<dg).sum())}/{len(files)} || normiert: d_prim_rho min {dpr.min():.3f} "
                      f"5% {np.percentile(dpr,5):.3f} 50% {np.percentile(dpr,50):.3f}, d_gue_rho 50% {np.percentile(dgr,50):.3f}, d_prim_rho<d_gue_rho {int((dpr<dgr).sum())}/{len(files)}")
            P6[var] = res
        R["P6_gue_null"] = P6

    json.dump(R, open("w4prep_analyze.json", "w"), indent=1)
    print("w4prep_analyze.json geschrieben")


if __name__ == "__main__":
    main()
