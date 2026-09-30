#!/usr/bin/env python3
"""krein_figures.py -- the three figures of the paper, regenerated from the sprint artefacts.

fig1_closure.pdf   closure curve: measured drift at cut for the scaled fields t*delta (t = 0.3, 0.6, 1.0)
                   against the FULL sample polynomial of Corollary 3.3 (sample means in all three orders) for the
                   same 32 permutations (log of the corrected drift_closure_check.py + drift_hesse_probe3_W2.npz);
fig2_worlds.pdf    drift profiles e = 1..424, measured vs Proposition A (second order exact; full sample polynomial
                   through third order), for the three worlds (worlds/*_satz1.npz from drift_satz1_apply.py --sample3,
                   executed in chunks by krein_sample3_run.py);
fig3_rho.pdf       normalized within-block autocorrelation rho(k) of the local log-spacing field on window IV
                   against the frozen prime-sum and random-matrix predictions (krein_refs.json,
                   w4_prediction_curves.json).
Each figure exports its plotted data as JSON next to the PDF (fig*_.json); the JSONs are hashed in
krein_checks_MANIFEST.md (series template v2.4, figure rule (2)). Window naming of the paper:
III = zeros #1001-#1500, IV = #1531-#2030.
Usage: python3 krein_figures.py   (writes the three PDFs into ./figures/)
"""
import json, os, re, numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.linewidth": 0.6, "lines.linewidth": 1.0})

# ---------------------------------------------------------------- Fig. 1: closure curve
# v0.3: Main's corrected closure check (full sample polynomial, Corollary 3.3); it prints the offset -g.delta_bar_S
log = open("logs/closure_s3_W2.log").read()
E1 = -float(re.search(r"Offset -g\.delta_bar_S bei cut: ([+-]?[0-9.]+)", log).group(1))   # E1 = g.delta_bar_S
D3s = float(re.search(r"Stichprobe ([+-]?[0-9.]+)", log).group(1))                       # cubic SAMPLE mean
D2s = float(re.search(r"D2 \(mit Seeds\) ([+-]?[0-9.]+)", log).group(1))
rows = re.findall(r"t=([0-9.]+): gemischt \(alt\) [+-]?[0-9.]+ \| VOLLES Stichprobenpolynom ([+-]?[0-9.]+)\s+gemessen ([+-]?[0-9.]+)\s+Rest ([+-]?[0-9.]+)", log)
tt = np.array([float(r[0]) for r in rows]); pred = np.array([float(r[1]) for r in rows])
meas = np.array([float(r[2]) for r in rows]); rest = np.array([float(r[3]) for r in rows])
R = np.load("drift_hesse_probe3_W2.npz"); CUT = 425; e = CUT - 1
D1e, D3e = float(R["D1"][e]), float(R["D3"][e])
t = np.linspace(0, 1, 201)
p1 = t * (D1e - E1); p2 = p1 + t ** 2 * D2s; p3 = p2 + t ** 3 * D3s
fig, ax = plt.subplots(1, 2, figsize=(6.4, 2.2))
ax[0].plot(t, p1, ":", color="0.55", label="order 1")
ax[0].plot(t, p2, "--", color="0.35", label="orders 1--2")
ax[0].plot(t, p3, "-", color="k", label="orders 1--3")
ax[0].plot(tt, meas, "o", color="tab:red", ms=5, label="measured (same 32 permutations)")
ax[0].set_xlabel(r"amplitude $t$ of the field $t\,\delta$"); ax[0].set_ylabel(r"drift at the cut, $D_{424}$")
ax[0].legend(frameon=False, fontsize=7, loc="lower left")
ax[1].plot(tt, rest, "s-", color="k", ms=4)
ax[1].axhline(0, color="0.7", lw=0.6)
ax[1].set_xlabel(r"$t$"); ax[1].set_ylabel("residual (measured minus order 3)")
for x, y in zip(tt, rest):
    ax[1].annotate(f"{y:+.5f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
ax[1].set_xlim(0.2, 1.1)
fig.tight_layout(); fig.savefig("figures/fig1_closure.pdf"); plt.close(fig)
json.dump(dict(t=tt.tolist(), pred=pred.tolist(), meas=meas.tolist(), rest=rest.tolist(), E1=E1, D2s=D2s, D1=D1e, D3_exact=D3e, D3_sample=D3s),
          open("figures/fig1_closure.json", "w"), indent=1)

# ---------------------------------------------------------------- Fig. 2: three worlds
worlds = [("zeta_etahat_satz1.npz", "window III, local log-spacing weights"),
          ("zeta_zprime_satz1.npz", "window III, reciprocal squared-derivative weights"),
          ("zeta_etahat_W4_satz1.npz", "window IV, local log-spacing weights")]
fig, ax = plt.subplots(3, 1, figsize=(6.4, 3.6), sharex=True)
summary = {}
for a, (fn, title) in zip(ax, worlds):
    W = np.load(os.path.join("worlds", fn))
    D1, E1w, D2, D2s_w, D3, D3s_w, Dm = W["D1"], W["E1"], W["D2"], W["D2s"], W["D3"], W["D3s"], W["Dmeas"]
    assert not np.isnan(D3s_w[1:]).any(), "world file lacks the cubic sample mean (run with --sample3)"
    ee = np.arange(1, CUT)
    o2 = (D1 + D2)[1:]; o3s = (D1 - E1w + D2s_w + D3s_w)[1:]; m = Dm[1:CUT]
    a.plot(ee, m, color="tab:red", lw=1.2, label="measured")
    a.plot(ee, o2, "--", color="0.45", lw=0.9, label="orders 1--2, exact permutation mean")
    a.plot(ee, o3s, "-", color="k", lw=0.8, label="orders 1--3, sampled permutations")
    a.set_ylabel(r"$D_e$"); a.set_title(title, fontsize=8, loc="left")
    c2 = np.corrcoef(o2, m)[0, 1]; c3 = np.corrcoef(o3s, m)[0, 1]
    summary[fn] = dict(corr_o2=float(c2), corr_o3_sample=float(c3), D_cut_meas=float(Dm[CUT - 1]),
                       D_cut_o3_sample=float((D1 - E1w + D2s_w + D3s_w)[CUT - 1]), offset=float(-E1w[CUT - 1]))
    a.text(0.99, 0.05, f"corr {c2:.4f} / {c3:.4f}", transform=a.transAxes, ha="right", fontsize=7)
ax[0].legend(frameon=False, fontsize=7, loc="lower left")
ax[-1].set_xlabel(r"string index $e$")
fig.tight_layout(); fig.savefig("figures/fig2_worlds.pdf"); plt.close(fig)
json.dump(summary, open("figures/fig2_worlds.json", "w"), indent=1)

# ---------------------------------------------------------------- Fig. 3: rho(k) form test on window IV
refs = json.load(open("krein_refs.json"))["IV"]
k = np.arange(1, 11)
fig, ax = plt.subplots(figsize=(4.2, 2.6))
ax.plot(k, refs["rho_gue"], "s--", color="0.5", ms=4, label="random-matrix prediction")
ax.plot(k, refs["rho_prim"], "^-", color="k", ms=4, label="prime-sum prediction (frozen)")
ax.plot(k, refs["rho_k"], "o", color="tab:red", ms=5, label="zeros, window IV")
ax.axhline(0, color="0.8", lw=0.6)
ax.set_xlabel(r"lag $k$"); ax.set_ylabel(r"$\rho(k)$"); ax.set_xticks(k)
ax.legend(frameon=False, fontsize=7)
ax.text(0.02, 0.05, f"distance to prime-sum {refs['d_prim_rho']:.3f}, to random-matrix {refs['d_gue_rho']:.3f}",
        transform=ax.transAxes, fontsize=7)
fig.tight_layout(); fig.savefig("figures/fig3_rho.pdf"); plt.close(fig)
json.dump(dict(k=k.tolist(), rho_zeros_IV=refs["rho_k"], rho_prim=refs["rho_prim"], rho_gue=refs["rho_gue"],
               d_prim_rho=refs["d_prim_rho"], d_gue_rho=refs["d_gue_rho"], var_eta_hat_IV=refs["var_eta_hat"]),
          open("figures/fig3_rho.json", "w"), indent=1)
print("figures written:", sorted(os.listdir("figures")))
print("fig2 summary:", json.dumps(summary, indent=1))
