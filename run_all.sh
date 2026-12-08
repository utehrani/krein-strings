#!/usr/bin/env bash
# run_all.sh -- runs every verification script and checks its output
# against the expected result from satz1/satz1_checks_MANIFEST.md.
#
#   ./run_all.sh          exact certificates + provenance scripts
#   ./run_all.sh --full   additionally the benchmark and the precision probe
#                         (about 7 extra minutes)
#
# Exit code 0 only if every check passes. Output of each script goes to
# runlogs/<script>.log (not committed; the reference logs are satz1/logs/).
# Most scripts report success in text, not in their exit code, so every
# criterion below is a text criterion -- and some require an expected
# FAILURE (negative controls), which is why "no False anywhere" is not used.

set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-python3}"
LOG="$ROOT/runlogs"; mkdir -p "$LOG"
FULL=0; [ "${1:-}" = "--full" ] && FULL=1
PASS=0; FAIL=0

run() {  # run <script> -> writes log, prints nothing
    timeout 1800 "$PY" "$ROOT/satz1/$1" > "$LOG/$1.log" 2>&1
}
has()   { grep -qF -- "$2" "$LOG/$1.log"; }
count() { grep -cF -- "$2" "$LOG/$1.log"; }
report() {  # report <script> <ok 0|1> <detail>
    if [ "$2" -eq 0 ]; then printf "  PASS  %-26s %s\n" "$1" "$3"; PASS=$((PASS+1))
    else                    printf "  FAIL  %-26s %s\n" "$1" "$3"; FAIL=$((FAIL+1)); fi
}
summary() {  # summary <script> <required fixed string>
    run "$1"; has "$1" "$2"; report "$1" $? "$2"
}

echo "krein-strings verification  --  $("$PY" --version 2>&1)"
"$PY" -c "import sympy,mpmath; print('  sympy', sympy.__version__, '| mpmath', mpmath.__version__)" \
    || { echo "  sympy/mpmath missing -- pip install sympy mpmath"; exit 2; }
echo

echo "Exact certificates (difference must be exactly zero):"
summary satz1_check.py   "56 checks, 56 exact zeros, 0 FAILURES"
summary satz1_check2.py  "9 checks, 9 exact zeros, 0 FAILURES"
summary satz1_check3.py  "ALL EXACT"
summary satz1_check4.py  "19 checks, 19 exact zeros, 0 FAILURES"
summary satz1_check5.py  "12 checks, 12 exact zeros, 0 FAILURES"

run satz1_check6.py
ok=1; has satz1_check6.py "J positive definite: True" && ! has satz1_check6.py "False" && ok=0
report satz1_check6.py $ok "all four Cholesky steps True"

run satz1_check7.py      # negative control: the relation WITHOUT S must fail
ok=1
has satz1_check7.py "- J      == 0 ? False" \
 && has satz1_check7.py "- S J S  == 0 ? True" \
 && has satz1_check7.py "s_0^{-1/2} ? True" && ok=0
report satz1_check7.py $ok "without S fails, with S exact"

summary node_deriv_check.py  "16/16 exakt null"
summary two_spectra_check.py "17/17 exakt"
summary node_calculus_check.py        "ALL EXACT"
summary two_spectra_collapse_check.py "ALL EXACT"

run satz1_w1probe.py     # falsification: exactly one candidate may vanish
ok=1
[ "$(count satz1_w1probe.py 'EXACT ZERO')" -eq 1 ] \
 && [ "$(count satz1_w1probe.py 'NONZERO')" -eq 3 ] && ok=0
report satz1_w1probe.py $ok "only the full softmax form vanishes"

echo
echo "Provenance scripts (project register):"
run lemma1_exact.py
ok=1; has lemma1_exact.py "identisch" && ! has lemma1_exact.py "False" && ok=0
report lemma1_exact.py $ok "series identity and ratio recursion"

run schrittA_exakt.py
ok=1
[ "$(count schrittA_exakt.py 'PASS')" -eq 3 ] && ! has schrittA_exakt.py "FAIL" && ok=0
report schrittA_exakt.py $ok "three levels PASS"

if [ "$FULL" -eq 1 ]; then
    echo
    echo "Numerical validation (mpmath 120 digits; about 7 minutes):"
    "$PY" -c "import numpy" 2>/dev/null || { echo "  numpy missing -- pip install --only-binary=:all: numpy"; exit 2; }

    run satz1_benchmark.py
    hv="$(sed -n 's/.*max\. rel\. Abweichung: *\([0-9.e+-]*\).*/\1/p' "$LOG/satz1_benchmark.py.log")"
    ok=1; has satz1_benchmark.py "RMS-Residuum=3.002e-07" && [ -n "$hv" ] \
        && awk -v v="$hv" 'BEGIN{exit !(v<1e-13)}' && ok=0
    note="gradient 3.002e-07, Hessian $hv"
    # The gradient runs in mpmath and must match exactly. The Hessian is
    # assembled in double precision, so its last digit may differ with the
    # numpy/BLAS build -- the effect paper par.5 describes. Not a failure.
    [ "$ok" -eq 0 ] && [ "$hv" != "5.860e-14" ] && note="$note (last digit is float64/BLAS-dependent; anchor 5.860e-14)"
    report satz1_benchmark.py $ok "$note"

    summary hesse_precision_probe.py "Formel in mpmath  : 3.078e-14"
fi

echo
echo "Result: $PASS passed, $FAIL failed   (logs: runlogs/)"
[ "$FAIL" -eq 0 ]
