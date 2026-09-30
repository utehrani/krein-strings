#!/usr/bin/env bash
# run_all.sh -- reproduces every number of krein_v1_0 from the cached ordinates (krein-strings, release v2.0.0).
# Order: guard -> seal -> worlds -> drift -> case study -> certificates (with negative probes) -> figures -> gates.
# Needs the repository root (lib/chain_lab.py, lib/string_lab.py, data/*_1500.json; release v1.0.0).
# All outputs go to krein/run_output/ (git-ignored). Runtime on one core: about 1.5 h; --full adds about 5 h;
# --full-only runs guard, seal check and the --full part without the main part.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(cd "$HERE/.." && pwd); MODE=${1:-}
cd "$HERE"
python3 checks/verify_krein.py prepush paper/krein_v1_0.tex README.md       # FIRST, aborting (paper and README)
sha256sum -c --quiet SHA256SUMS                                               # sealed tree unchanged
W="$HERE/run_output"; rm -rf "$W"; mkdir -p "$W"
for d in worlds drift casestudy certify certify/reference checks lib paper; do cp "$HERE"/$d/*.py "$W"/; done
cp "$ROOT"/lib/*.py "$ROOT"/data/*.json "$HERE"/data/*.json "$HERE"/casestudy/*.json "$HERE"/checks/*.json "$W"/
cp "$HERE"/prereg/prereg_window_IV.md "$W"/PREREG_W4.md
cd "$W"; mkdir -p worlds logs figures
if [ "$MODE" != "--full-only" ]; then
  python3 r10c_run.py zeta; python3 r10c_run.py zprime; python3 krein_world_w4.py                 # windows III, IV
  for w in zeta_etahat zeta_zprime zeta_etahat_W4; do python3 drift_satz1_apply.py worlds/$w.npz --sample3; done
  python3 drift_hesse_probe3.py worlds/zeta_etahat.npz
  python3 drift_closure_check.py worlds/zeta_etahat.npz drift_hesse_probe3_W2.npz | tee logs/closure_s3_W2.log
  python3 krein_refs.py; python3 krein_gue_spacing.py
  python3 xi_prime_bias_R17.py zeros_cache_2055.json; python3 hadamard_slope_R8A.py zeros_cache_2055.json zprime_cache_2030.json
  python3 krein_prop_A_exact.py --part abcd,u1,u2,c5,c1,toda,toda_cf
  python3 krein_prop_A_exact.py --part bound worlds/zeta_etahat.npz worlds/zeta_zprime.npz worlds/zeta_etahat_W4.npz
  for pr in cyclic:bcd moment3:bcd u1:u1 u2:u2 c5:c5 c1:c1 toda:toda toda_cf:toda_cf toda_v05:toda_cf; do
    if python3 krein_prop_A_exact.py --probe "${pr%%:*}" --part "${pr##*:}" > /dev/null; then echo "probe ${pr%%:*} did NOT fire"; exit 1; fi
  done
  for f in toda_cfrac_check.py toda_boundary_check.py z3_exact_checks.py; do python3 "$f"; done             # reference checks
  python3 krein_figures.py
  python3 verify_krein.py paper "$HERE/paper/krein_v1_0.tex" --require 0.9753 0.9775 0.9772 0.99805 0.92583 0.3653 \
    1.103 14.62 21.1454 -1.83 -0.17 0.9991 -0.7667 1.001 4.39 4.36
  python3 verify_krein.py notation; python3 verify_krein.py selftest
fi
if [ "$MODE" = "--full" ] || [ "$MODE" = "--full-only" ]; then      # control worlds, blind predictions, calibration
  S=$(seq 0 31)
  [ -f worlds/zeta_etahat.npz ] || python3 r10c_run.py zeta
  python3 r10c_run.py gue matched $S                                           # window III, class-test construction
  mkdir -p worlds_r10c && cp worlds/gue_matched_sd*.npz worlds_r10c/            # layout read by w4prep_analyze/_power
  python3 w4prep_worlds.py gue semi $S                                         # unfolding variant (i)
  python3 w4prep_worlds.py zeta poly9a; python3 w4prep_worlds.py gue poly9a $S  # unfolding variant (ii)
  python3 w4prep_worlds.py blind W3                                            # blind prediction, window II
  python3 w4prep_analyze.py        # window III: A = -1.83 (R10C construction), variants, 4.39; blind 1.001 / 0.987
  python3 w4prep_refs.py           # preregistered bands on the consumed windows
  python3 w4prep_power.py          # prime period on the consumed windows (8.08 against 8.076)
  mkdir -p bls && (cd bls && cp ../*.py ../*.json . && python3 w4prep_bls.py > ../logs/bls.log)
  python3 - <<'PY'
import json
def flat(x):
    if isinstance(x, dict): return [v for k in sorted(x) for v in flat(x[k])]
    if isinstance(x, list): return [v for e in x for v in flat(e)]
    return [x] if isinstance(x, (int, float)) and not isinstance(x, bool) else []
a, b = (json.load(open(p)) for p in ("w4_prediction_curves.json", "bls/w4_prediction_curves.json"))
fa, fb = flat(a), flat(b)
same = open("w4_prediction_curves.json", "rb").read() == open("bls/w4_prediction_curves.json", "rb").read()
d = max(abs(u - v) for u, v in zip(fa, fb)) if len(fa) == len(fb) else float("nan")
print(f"prediction curves regenerated: byte-identical {same}; max |difference| {d:.2e} over {len(fa)} numbers "
      "(the paper reads the sealed file; last digits may depend on the numpy/BLAS build)")
PY
  python3 w4_worlds.py W4 zeta raw; python3 w4_worlds.py W4 zeta poly9a; python3 w4_worlds.py W4 zprime
  python3 w4_worlds.py W4 gue semi $S; python3 w4_worlds.py W4 gue poly9a $S; python3 w4_worlds.py W4 blind
  for p in P5 P3 P6 S; do python3 w4_analyze.py $p; done   # window IV: -0.17 / -0.22, 0.971 / 0.9991, 1.4961, 8.503
fi
echo "run_all: complete (outputs in $W)"
