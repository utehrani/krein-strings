# Verification scripts for the Satz-I paper (v1.1) — manifest

All scripts are run with `python3 <script>` and print an explicit summary.
All exact scripts are self-contained (sympy only). **`satz1_benchmark.py`
is not**: it has four hard dependencies, listed in its row below, and does
not start without them. For the exact scripts the
standard is that every reported difference is exactly zero in rational
arithmetic; for the benchmark the numbers must match §5 of the paper.

Statement numbers refer to `satz1_v1_1`; they are those of `satz1_v1_0`. Docstrings inside some scripts
still use the working names *Lemma 0 / Lemma 1 / Theorems A, B / scale fix*
from earlier drafts; the mapping below is authoritative.

| Script | Certifies (paper v1.1) | Method | Expected output | Runtime | Needs |
|---|---|---|---|---|---|
| `satz1_check.py` | Lemma 3.1 (series identity), contraction (11), Lemma 3.2 both ratios, the two invariants of the induction, Lemma 4.1 (leverage identity, sum rule, second-derivative kernel) | exact, N = 7 | `56 checks, 56 exact zeros` | long | sympy only |
| `satz1_check2.py` | Theorems 4.2 and 4.3 in the **total-mass gauge** (assembled gradient and Hessian, incl. softmax term) | symbolic differentiation vs. closed formulas, N = 5, e = 3 | `9 checks, 9 exact zeros` | long | sympy only |
| `satz1_check3.py` | Corollary 4.4 anchor `l_0 m_0 = Δ_0/Δ'_0` and (L_r) on an independent build | exact, N = 5 | `ALL EXACT` | short | sympy only |
| `satz1_check4.py` | Proposition 2.5 (canonical gauge: W(z) = ∫(λ−z)⁻¹dν; gauge factor 1/(m₀s₀); gauge invariance of the telescopes) and Theorems 4.2/4.3 + Corollary 4.4 in the **canonical gauge** | exact, N = 3, 4; z symbolic | `19 checks, 19 exact zeros` | medium | sympy only |
| `satz1_check5.py` | Corollary 4.4: length gradient and length Hessian, **both gauges** | symbolic differentiation, N = 4 | `12 checks, 12 exact zeros` | medium | sympy only |
| `satz1_check6.py` | The four steps of the proof of Lemma 3.1 (Cholesky route): J = BBᵀ, det Jₙ = Δ'ₙ/Δₙ, ∏c₂ᵣ₊₁, ‖Pₙ‖² = Δₙ/Δₙ₋₁ | exact, N = 6 | all `True` | short | sympy only |
| `satz1_check7.py` | Eq. (6): M⁻¹ᐟ²KM⁻¹ᐟ² = SJS (and ≠ J); Proposition 2.5 with **m₀ free**; p₀ = s₀⁻¹ᐟ² and the spectral-measure step | exact, N = 4; m₀, z symbolic | `−J ≠ 0`, `−SJS == 0`, differences `0` | short | sympy only |
| `node_deriv_check.py` | Open Problem 7.1, eq. (32): the two first node-derivative formulas | exact, N = 4, n = 1 and 2, both families, all nodes | `16/16 exakt null` | short | sympy only |
| `node_calculus_check.py` | Note added in v1.1 to Open Problem 7.1: the first node derivatives as derivatives of the leverage profile, and the second node derivatives and the mixed node–weight derivatives of both Hankel families | direct differentiation of the determinant vs. the kernel formulas; exact, N = 4, matrix sizes 2 and 3, both families, all node pairs | `ALL EXACT` | short | sympy only |
| `hesse_precision_probe.py` | §5 *Precision of the comparison*: the figure 3.1e-14 (closed Hessian rebuilt in 120-digit arithmetic) | mpmath 120 digits vs. the delivered float64 assembly | `max rel float64 5.859e-14 / mpmath 3.078e-14` — the 5.859e-14 is the benchmark's own maximum with the deviation quotient formed in 120-digit arithmetic; the benchmark forms it in double precision and reports 5.860e-14 (the certified anchor). Same measurement, two evaluations of the quotient. | ≈ 3 min | imports `satz1_benchmark.py` from its own directory, hence the same four files |
| `two_spectra_check.py` | Open Problem 7.2, eq. (33): the two-spectra weight formula (as a polynomial identity), the Cramer form of $W$, and $\partial\eta_j/\partial\mu_k$ | exact, N = 4, with interlacing control | `17/17 exakt` | short | sympy only |
| `two_spectra_collapse_check.py` | Note added in v1.1 to Open Problem 7.2: the Cauchy-weighted leverage sum as $\sum_{i\le n} p_i q_i$ and as the two-term Christoffel–Darboux expression, with the Wronskian identity, for $\nu$ and for $\lambda\,d\nu$; the second spectrum as the zero set of the Weyl function (no gauge term in the canonical gauge) | exact, N = 5, n = 0..3, three rational values of z | `ALL EXACT` | short | sympy only |
| `satz1_w1probe.py` | §5 *Falsification check*: of four candidate gradients only the full total-mass form vanishes | exact, N = 5 | `FULL → EXACT ZERO`, three `NONZERO` | medium | sympy only |
| `satz1_benchmark.py` **needs `lib/chain_lab.py`, `lib/string_lab.py` (imports) and `data/zeros_cache_1500.json`, `data/zprime_cache_1500.json` (caches); paths are resolved relative to the repository root, so it runs from any working directory** | §5 *Analytic validation*: sum-rule self-test, gradient residual RMS 3.002e-07 (canonical) / 8.821e-07 (total-mass), O(h) scaling 1.987e-07 / 1.988e-08 / 1.988e-09, Hessian max. rel. dev. 5.860e-14 | mpmath, 120 digits, N = 200, e = 169 | numbers as in §5 | ≈ 190 s | mpmath, numpy + the four files named |

**Provenance scripts (project register, R27).** Two earlier scripts are the
cited source of the register entry for Lemma 3.2 and are kept for that
reason; `satz1_check.py` reproduces their content in the paper's notation.

| Script | Certifies | Notation caveat | Needs |
|---|---|---|---|
| `lemma1_exact.py` | Lemma 3.1 series identity; equivalence of the recursions (12) with the closed ratios of Lemma 3.2 | writes ζ_k for the coefficients the paper calls c_k; "Lemma 0/1" = Lemma 3.1/3.2 | sympy only |
| `schrittA_exakt.py` | the invariant induction of Lemma 3.2 ((b′) contraction, (c′) invariants, (e′) end to end), in the convention of `string_lab.py` | masses indexed 1..N there, 0..N−1 in the paper: its m_{r+1} is the paper's m_r | standard library only |

Coverage: every PROVED row of the status table in §5 has at least one exact
script; the two VERIFIED-NUM anchors (3.002e-07, 5.860e-14) have the
benchmark. Nothing in §§2–4 depends on the benchmark.

Status on 18 Sep 2026: all exact scripts run to completion with the expected output
in a fresh environment (logs alongside this file); the two provenance
scripts were certified in R27 and are not re-run here.

Version 1.1 (December 2026) adds `node_calculus_check.py` and
`two_spectra_collapse_check.py`; both ran to completion with the expected
output on 7 Dec 2026 (logs alongside this file). No other script of
`satz1/` is changed.

Repository layout (`krein-strings`): this file and all scripts in `satz1/`,
run logs in `satz1/logs/`, shared tools in `lib/`, cached lists in
`data/`. The benchmark was re-run once from this layout, started from an
unrelated working directory: maximum relative Hessian deviation 5.860e-14,
identical to the flat-directory run (`logs/satz1_benchmark.py.repo.log`).
