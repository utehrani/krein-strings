#!/usr/bin/env python3
"""krein_prop_A_exact.py -- exact certification of Proposition A in rational arithmetic.

Setting: N = 6 atoms, block size B = 3, two blocks; rational nodes and weights.
Everything below is computed in Q (fractions.Fraction); "difference == 0" is the standard.

(a) Third derivative of log det H_n(eta), H_n = sum_j e^{eta_j} v_j v_j^T, in logarithmic
    weight coordinates eta_j = log w_j, for both Hankel families (Delta_n and Delta'_n) and
    all n = 0..N-1: closed formula with the cyclic three-kernel term
        T_ijk = d_ijk l_i - (d_jk w_i w_j K_ij^2 + d_ij w_j w_k K_jk^2 + d_ik w_j w_k K_jk^2)
                + 2 w_i w_j w_k K_ij K_jk K_ki
    against the symbolic derivative D_k D_j D_i log det (sympy, D_i = w_i d/dw_i), ALL triples.
(b) Taylor coefficients of order 1, 2, 3 of the mass and length telescopes
    L^m_e = log(m_e/m_0), L^l_e = log(l_e/l_0) along eta = eta0 + t*delta, from the closed
    leverage expressions (gradient telescope, kernel-square Hessian, cyclic cubic form)
    against the DIRECT string route: exact discrete Stieltjes procedure (Jacobi data, no
    Hankel determinants) in the ring Q[t]/(t^4) -> continued-fraction coefficients c_k by the
    even contraction -> string ratios m_r/m_{r-1} = c_{2r-1}/c_{2r}, l_r/l_{r-1} = c_{2r}/c_{2r+1}.
(c) Block-permutation means of the quadratic and cubic forms: closed block moments
    (1/B, -1/(B(B-1)), 2/(B(B-1)(B-2))) against the mean over ALL (B!)^2 = 36 block permutations.
(d) The drift itself: D_e(t) = L^m_e(eta0 + t delta) - mean_pi L^m_e(eta0 + t delta_pi),
    exact series over all 36 permutations, against the three Proposition-A coefficients.

Negative probes (--probe cyclic | --probe moment3): a flipped sign in the cyclic term, resp. a
wrong third block moment, must make the corresponding checks FAIL.

(u1) Corollary 3.4 (leverage bounds), exact: K W K = K (i.e. P^2 = P for P = W^{1/2} K W^{1/2}), row sums of
    P o P equal the leverages, trace = n+1, A := diag(l) - P o P = diag(1-l) - Q o Q with Q = I - P, A 1 = 0,
    x^T A x = 1/2 sum P_jk^2 (x_j - x_k)^2, and A, diag(l) - A, diag(1-l) - A positive semidefinite by an exact
    LDL^T test; both Hankel families, all n, two base points; the two drift-coefficient bounds on the drift
    example of (d) (second: exact in Q; first: mpmath 50 digits, it contains square roots).
(u2) Lemma 4.1 (finite second spectrum), exact (sympy): for unequal positive weights one zero of W_N per gap;
    N W_N p_N + p_N' = 0 for equal weights, exactly one
    root of p_N' in every gap (lambda_j, lambda_{j+1}) and p_N'(lambda_j) != 0, and
    dP_N/dt = (-1)^N (2t/gamma_max^2) p_N'(t^2/gamma_max^2) / prod lambda_j for P_N(t) = prod (1 - t^2/gamma_j^2).
(bound) Corollary 3.4 evaluated on a world file (VERIFIED-NUM): executes the unmodified preamble of
    drift_satz1_apply.py for the leverages, reads <world>_satz1.npz for the coefficients, reports
    bound / |coefficient| at the cut and over e = 1..424 and checks bound >= |coefficient| everywhere.
(c5) Corollary 3.4(ii) (operator-norm form), exact: C_B Hbar_e C_B = diag_b(kappa_b C_b) with
    kappa_b = tr(C_b (H_e)_bb C_b)/(B-1) against the mean over all 36 block permutations; d_2,e = 1/2 d^T Hhat_e d
    (Proposition-A coefficient); sample version; C_B(Omega_0 - mean)C_B = 0 (Delta_0 cancels); bound and sharpness
    in double precision. Probe --probe c5: kappa with B instead of B-1 must FAIL.
(c1) Hessian increments (remark after Corollary 3.4), exact: referee counterexample (nodes 1,2,4, equal weights:
    Omega_1 - Omega_0 of rank 2); Omega_n - Omega_{n-1} = diag(q) - 2 D_u P_{n-1} D_u - q q^T, both families, n = 1..5;
    |x^T dOmega x| <= sum q x^2 - (sum q x)^2 on 2000 rational vectors. Probe --probe c1: factor 2 -> 1 must FAIL.
(toda) Toda velocity (Section 6), exact: sum_j (g_e)_j = 0 for both telescopes, and the first Taylor coefficient of
    L^m_e, L^l_e along eta' = lambda - (w.lambda/sum w) 1 (string route) equals g_e . lambda. Probe --probe toda:
    the shifted family without its factor 2 must FAIL.
(toda_cf) Proposition 6.1, exact: d/dtau L^m_e = g_e.lambda = c_1 + c_{2e} - c_{2e+1} and
    d/dtau L^l_e = c_2 - c_1 + c_{2e+1} - c_{2e+2} (c_0 = c_{2N} = 0) against the leverage side AND the string
    route; string reading c_{2r} = 1/(m_r l_{r-1}), c_{2r+1} = 1/(m_r l_r) for r = 0..N-1 (canonical gauge);
    both weight sets; Toda equations with explicit boundaries (beta_0 = s_0 as declared in Section 2) and the
    referee counterexample (delta_1 + delta_2)/2. Probes: --probe toda_cf (c_{2e} <-> c_{2e+1}) and --probe toda_v05
    (v0.5 form alpha_0' = beta_1 - beta_0) must FAIL.
Negative probes of (u1)/(u2) (--probe u1 | --probe u2): a perturbed weight in the projection identity and
A - I/1000 in the PSD test must FAIL; unequal weights must break the identity of (u2).

Usage: python3 krein_prop_A_exact.py [--probe cyclic|moment3|u1|u2|c5|c1|toda|toda_cf|toda_v05] [--part TOKENS] [--nmax n] [world.npz]
       TOKENS: comma-separated from a, a0, a1, b, cd, u1, u2, c5, c1, toda, toda_cf, bound; aliases bcd = b,cd; abcd = a,b,cd (default)
       (--part splits the run: a0 = sympy check of the Delta family, a1 = of the Delta' family,
        bcd = the rational parts (b)-(d); a full certification is the union of the three logs)
"""
import sys, itertools, time
from fractions import Fraction as Fr

N, B = 6, 3
NB = N // B
BLK = [j // B for j in range(N)]
PROBE = sys.argv[sys.argv.index("--probe") + 1] if "--probe" in sys.argv else None
PART = sys.argv[sys.argv.index("--part") + 1] if "--part" in sys.argv else "abcd"   # which checks to run
_ALIAS = {"abcd": ["a", "b", "cd"], "bcd": ["b", "cd"]}
TOKS = [x for t in PART.split(",") for x in _ALIAS.get(t, [t])]
NMAX = int(sys.argv[sys.argv.index("--nmax") + 1]) if "--nmax" in sys.argv else N - 1   # (a): highest n
CYC = Fr(-2) if PROBE == "cyclic" else Fr(2)          # coefficient of the cyclic term

# ------------------------------------------------------------------ exact linear algebra
def inv(M):
    n = len(M); A = [row[:] + [Fr(int(i == j)) for j in range(n)] for i, row in enumerate(M)]
    for c in range(n):
        p = next(r for r in range(c, n) if A[r][c] != 0); A[c], A[p] = A[p], A[c]
        pv = A[c][c]; A[c] = [x / pv for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]; A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [row[n:] for row in A]

def kernel_data(lam, w, n, shifted):
    """(l, K, wt): leverages l_j = wt_j K_jj, kernel K_jk = v_j^T H^{-1} v_k, atom weights wt.
    shifted=False: H_n = sum w_j v_j v_j^T; shifted=True: measure lambda dnu, wt_j = w_j lam_j."""
    wt = [w[j] * (lam[j] if shifted else 1) for j in range(N)]
    V = [[lam[j] ** i for i in range(n + 1)] for j in range(N)]
    H = [[sum(wt[j] * V[j][a] * V[j][b] for j in range(N)) for b in range(n + 1)] for a in range(n + 1)]
    Hi = inv(H)
    K = [[sum(V[j][a] * Hi[a][b] * V[k][b] for a in range(n + 1) for b in range(n + 1))
          for k in range(N)] for j in range(N)]
    l = [wt[j] * K[j][j] for j in range(N)]
    return l, K, wt

def T3(l, K, wt, i, j, k):
    t = Fr(0)
    if i == j == k: t += l[i]
    if j == k: t -= wt[i] * wt[j] * K[i][j] ** 2
    if i == j: t -= wt[j] * wt[k] * K[j][k] ** 2
    if i == k: t -= wt[j] * wt[k] * K[j][k] ** 2
    return t + CYC * wt[i] * wt[j] * wt[k] * K[i][j] * K[j][k] * K[k][i]

def forms(l, K, wt, d):
    """(linear, quadratic, cubic) form of log det along direction d (exact)."""
    lin = sum(l[j] * d[j] for j in range(N))
    quad = sum(l[j] * d[j] ** 2 for j in range(N)) \
        - sum(wt[j] * wt[k] * K[j][k] ** 2 * d[j] * d[k] for j in range(N) for k in range(N))
    cub = sum(T3(l, K, wt, i, j, k) * d[i] * d[j] * d[k] for i in range(N) for j in range(N) for k in range(N))
    return lin, quad, cub

# ------------------------------------------------------------------ truncated power series Q[t]/(t^4)
ORD = 4
class S:
    __slots__ = ("c",)
    def __init__(self, c):
        c = [Fr(x) for x in c]; self.c = (c + [Fr(0)] * ORD)[:ORD]
    @staticmethod
    def const(x): return S([x])
    def __add__(a, b): b = b if isinstance(b, S) else S.const(b); return S([x + y for x, y in zip(a.c, b.c)])
    __radd__ = __add__
    def __neg__(a): return S([-x for x in a.c])
    def __sub__(a, b): return a + (-(b if isinstance(b, S) else S.const(b)))
    def __rsub__(a, b): return S.const(b) - a
    def __mul__(a, b):
        b = b if isinstance(b, S) else S.const(b)
        return S([sum(a.c[i] * b.c[k - i] for i in range(k + 1)) for k in range(ORD)])
    __rmul__ = __mul__
    def __truediv__(a, b):
        b = b if isinstance(b, S) else S.const(b)
        assert b.c[0] != 0, "series division by a series with zero constant term"
        q = []
        for k in range(ORD):
            q.append((a.c[k] - sum(q[i] * b.c[k - i] for i in range(k))) / b.c[0])
        return S(q)
    def log_ratio(a):
        """log(a(t)/a(0)) as a series, a(0) > 0."""
        u = a / a.c[0] - 1                          # u = O(t)
        return u - u * u * Fr(1, 2) + u * u * u * Fr(1, 3)

def exp_series(x):
    return S([1, x, x * x / 2, x * x * x / 6])

def string_series(lam, w0, d):
    """Exact discrete Stieltjes procedure in Q[t]/(t^4) for the weights w_j(t) = w0_j exp(t d_j),
    then the even contraction and the string ratios. Returns (Lm, Ll): lists of series
    log(m_e/m_0), log(l_e/l_0), e = 0..N-1 (index 0 = zero series)."""
    w = [S.const(w0[j]) * exp_series(d[j]) for j in range(N)]
    lamS = [S.const(x) for x in lam]
    ip = lambda f, g: sum((w[j] * f[j] * g[j] for j in range(N)), S.const(0))
    P_prev = [S.const(0)] * N; P = [S.const(1)] * N
    al, be = [], []
    nrm_prev = None
    for r in range(N):
        nrm = ip(P, P)
        a = ip([lamS[j] * P[j] for j in range(N)], P) / nrm
        al.append(a); be.append(nrm if r == 0 else nrm / nrm_prev)
        if r < N - 1:
            P_new = [(lamS[j] - a) * P[j] - (be[r] * P_prev[j] if r > 0 else S.const(0)) for j in range(N)]
            P_prev, P, nrm_prev = P, P_new, nrm
    # even contraction (Wall, Ch. VI, sec. 28): alpha_0 = c_1, alpha_r = c_{2r} + c_{2r+1}, beta_r = c_{2r-1} c_{2r}
    c = {1: al[0]}
    for r in range(1, N):
        c[2 * r] = be[r] / c[2 * r - 1]
        c[2 * r + 1] = al[r] - c[2 * r]
    m_ratio = [S.const(1)]; l_ratio = [S.const(1)]
    for r in range(1, N):
        m_ratio.append(m_ratio[-1] * (c[2 * r - 1] / c[2 * r]))          # m_r/m_{r-1} = c_{2r-1}/c_{2r}
        l_ratio.append(l_ratio[-1] * (c[2 * r] / c[2 * r + 1]))          # l_r/l_{r-1} = c_{2r}/c_{2r+1}
    Lm = [S.const(0)] + [x.log_ratio() for x in m_ratio[1:]]
    Ll = [S.const(0)] + [x.log_ratio() for x in l_ratio[1:]]
    return Lm, Ll, al, be

def closed_taylor(lam, w0, d):
    """Proposition-A closed coefficients (order 1,2,3) of L^m_e and L^l_e from the leverage
    calculus: L^m_e = log D_0 - log D_{e-1} - log D_e + 2 log D'_{e-1},
    L^l_e = -2 log D_0 + 2 log D_e + log D'_0 - log D'_{e-1} - log D'_e."""
    F0 = [forms(*kernel_data(lam, w0, n, False), d) for n in range(N)]
    F1 = [forms(*kernel_data(lam, w0, n, True), d) for n in range(N)]
    Lm, Ll = [(Fr(0),) * 3], [(Fr(0),) * 3]
    for e in range(1, N):
        Lm.append(tuple(F0[0][k] - F0[e - 1][k] - F0[e][k] + 2 * F1[e - 1][k] for k in range(3)))
        Ll.append(tuple(-2 * F0[0][k] + 2 * F0[e][k] + F1[0][k] - F1[e - 1][k] - F1[e][k] for k in range(3)))
    return Lm, Ll

def taylor_from_forms(f):
    """(lin, quad, cub) -> Taylor coefficients (t^1, t^2, t^3) = (lin, quad/2, cub/6)."""
    return (f[0], f[1] / 2, f[2] / 6)

# ------------------------------------------------------------------ block permutations
def all_block_perms():
    per_block = list(itertools.permutations(range(B)))
    for combo in itertools.product(per_block, repeat=NB):
        p = []
        for b, pb in enumerate(combo):
            p += [b * B + x for x in pb]
        yield p

def block_moments_mean(lam, w0, d):
    """E_pi of the quadratic and cubic forms of L^m_e by the closed block moments."""
    Q = [sum(d[j] ** 2 for j in range(N) if BLK[j] == b) for b in range(NB)]
    M3 = [sum(d[j] ** 3 for j in range(N) if BLK[j] == b) for b in range(NB)]
    c111, c21 = Fr(1, B), Fr(-1, B * (B - 1))
    c3 = Fr(2, B * (B - 1) * (B - 2)) if PROBE != "moment3" else Fr(1, B * (B - 1) * (B - 2))
    def E(l, K, wt):
        e2 = Fr(0); e3 = Fr(0)
        for b in range(NB):
            idx = [j for j in range(N) if BLK[j] == b]
            tr = sum(l[j] - wt[j] * wt[j] * K[j][j] ** 2 for j in idx)
            off = -sum(wt[j] * wt[k] * K[j][k] ** 2 for j in idx for k in idx if j != k)
            e2 += Q[b] * (tr / B - off / (B * (B - 1)))
            for i in idx:
                for j in idx:
                    for k in idx:
                        typ = c111 if i == j == k else (c21 if (i == j or j == k or i == k) else c3)
                        e3 += M3[b] * typ * T3(l, K, wt, i, j, k)
        return e2, e3
    E0 = [E(*kernel_data(lam, w0, n, False)) for n in range(N)]
    E1 = [E(*kernel_data(lam, w0, n, True)) for n in range(N)]
    out = [(Fr(0), Fr(0))]
    for e in range(1, N):
        out.append(tuple(E0[0][k] - E0[e - 1][k] - E0[e][k] + 2 * E1[e - 1][k] for k in range(2)))
    return out

# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    print(f"krein_prop_A_exact · N = {N}, B = {B}, blocks = {NB}, probe = {PROBE}, part = {PART}", flush=True)
    lam = [Fr(k + 2, 7) for k in range(N)]                                   # distinct, positive, rational
    wvals = [Fr(3, 5), Fr(7, 4), Fr(2, 9), Fr(5, 3), Fr(1, 2), Fr(4, 7)]     # generic base point
    fails = 0
    def report(name, ok, detail=""):
        nonlocal fails
        fails += (not ok)
        print(f"  {'PASS' if ok else 'FAIL'}  {name}{('  ' + detail) if detail else ''}", flush=True)

    if any(t in TOKS for t in ("a", "a0", "a1")):
        part_a(lam, wvals, report, t0)
    if "b" in TOKS:
        part_b(lam, wvals, report)
    if "cd" in TOKS:
        part_cd(lam, report)
    if "u1" in TOKS:
        part_u1(lam, wvals, report)
    if "u2" in TOKS:
        part_u2(report)
    if "c5" in TOKS:
        part_c5(lam, report)
    if "c1" in TOKS:
        part_c1(lam, wvals, report)
    if "toda" in TOKS:
        part_toda(lam, wvals, report)
    if "toda_cf" in TOKS:
        part_toda_cf(lam, wvals, report)
    if "bound" in TOKS:
        part_bound([a for a in sys.argv[1:] if a.endswith(".npz")], report)
    print(f"  => {'ALL PASS' if fails == 0 else str(fails) + ' FAIL'}   [{time.time()-t0:.0f}s]", flush=True)
    return 0 if fails == 0 else 1


def part_a(lam, wvals, report, t0):
    """(a) third derivative of log det against sympy, all 216 ordered triples, both families, all n.
    For each triple (i,j,k) the other weights are substituted by their rational values BEFORE
    differentiating, so that sympy differentiates log det H_n in the (at most three) variables
    that matter; D_i = w_i d/dw_i is the derivative in eta_i = log w_i."""
    import sympy as sp
    ws = sp.symbols("w1:%d" % (N + 1), positive=True)
    R = lambda x: sp.Rational(x.numerator, x.denominator)
    subsd = {ws[j]: R(wvals[j]) for j in range(N)}
    lamsp = [R(x) for x in lam]
    worst = Fr(0)
    def to_fr(v):
        v = sp.together(v); assert v.is_Rational, v; return Fr(int(v.p), int(v.q))
    fams = (False,) if "a0" in TOKS else (True,) if "a1" in TOKS else (False, True)
    for shifted in fams:
        for n in range(NMAX + 1):
            l, K, wt = kernel_data(lam, wvals, n, shifted)
            cache = {}
            def logdet_in(S):
                S = tuple(sorted(S))
                if S not in cache:
                    wsym = [ws[j] if j in S else R(wvals[j]) for j in range(N)]
                    wt_s = [wsym[j] * (lamsp[j] if shifted else 1) for j in range(N)]
                    Hs = sp.Matrix(n + 1, n + 1, lambda a, b: sum(wt_s[j] * lamsp[j] ** (a + b) for j in range(N)))
                    cache[S] = sp.log(sp.expand(Hs.det(method="berkowitz")))
                return cache[S]
            for i in range(N):                                   # first and second order (Satz I layer)
                F = logdet_in({i}); v = to_fr((ws[i] * sp.diff(F, ws[i])).subs(subsd))
                worst = max(worst, abs(v - l[i]))
                for j in range(N):
                    F = logdet_in({i, j}); D1 = ws[i] * sp.diff(F, ws[i])
                    v = to_fr((ws[j] * sp.diff(D1, ws[j])).subs(subsd))
                    ref = (l[i] if i == j else Fr(0)) - wt[i] * wt[j] * K[i][j] ** 2
                    worst = max(worst, abs(v - ref))
            cnt = 0; diff_max = Fr(0)
            for i in range(N):
                for j in range(N):
                    for k in range(N):
                        F = logdet_in({i, j, k})
                        D3 = ws[k] * sp.diff(ws[j] * sp.diff(ws[i] * sp.diff(F, ws[i]), ws[j]), ws[k])
                        val = to_fr(D3.subs(subsd))
                        diff_max = max(diff_max, abs(val - T3(l, K, wt, i, j, k))); cnt += 1
            report(f"(a) d^3 log det, family {'Delta_prime' if shifted else 'Delta'}, n = {n}: {cnt} triples",
                   diff_max == 0, f"max|diff| = {diff_max}")
    report("(a) first/second derivatives (Satz I layer) at the same point, all n, both families",
           worst == 0, f"max|diff| = {worst}")
    print(f"  [(a) done, {time.time()-t0:.0f}s]", flush=True)


def part_b(lam, wvals, report):
    """(b) Taylor coefficients of the telescopes: closed leverage expressions vs the direct string route."""
    for tag, w0, d in (("generic base point, generic direction", wvals,
                        [Fr(1, 3), Fr(-2, 5), Fr(1, 7), Fr(3, 4), Fr(-1, 2), Fr(2, 3)]),
                       ("block-constant base point, block-centred direction",
                        [Fr(2, 5)] * 3 + [Fr(7, 3)] * 3,
                        [Fr(1, 2), Fr(-1, 3), Fr(-1, 6), Fr(2, 3), Fr(1, 4), Fr(-11, 12)])):
        LmS, LlS, al, be = string_series(lam, w0, d)
        LmC, LlC = closed_taylor(lam, w0, d)
        for fam, SS, CC in (("L^m", LmS, LmC), ("L^l", LlS, LlC)):
            dm = Fr(0)
            for e in range(1, N):
                tc = taylor_from_forms(CC[e])
                for k in range(3):
                    dm = max(dm, abs(SS[e].c[k + 1] - tc[k]))
            report(f"(b) {fam}_e Taylor coefficients (orders 1-3, e = 1..{N-1}) closed vs string route, {tag}",
                   dm == 0, f"max|diff| = {dm}")
        s = lambda k: sum(w0[j] * lam[j] ** k for j in range(N))
        report(f"(b) sanity: alpha_0(t=0) = s_1/s_0 and beta_0 = s_0 ({tag})",
               al[0].c[0] == s(1) / s(0) and be[0].c[0] == s(0))


def part_cd(lam, report):
    """(c) permutation means vs all 36 block permutations; (d) the drift itself."""
    w0 = [Fr(2, 5)] * 3 + [Fr(7, 3)] * 3
    d = [Fr(1, 2), Fr(-1, 3), Fr(-1, 6), Fr(2, 3), Fr(1, 4), Fr(-11, 12)]
    assert all(sum(d[j] for j in range(N) if BLK[j] == b) == 0 for b in range(NB)), "delta must be block-centred"
    perms = list(all_block_perms()); assert len(perms) == 36
    Ecl = block_moments_mean(lam, w0, d)
    F0 = [kernel_data(lam, w0, n, False) for n in range(N)]
    F1 = [kernel_data(lam, w0, n, True) for n in range(N)]
    dm2 = Fr(0); dm3 = Fr(0)
    for e in range(1, N):
        q_sum = Fr(0); c_sum = Fr(0)
        for p in perms:
            dp = [d[p[j]] for j in range(N)]
            f = [forms(*F0[n], dp) for n in (0, e - 1, e)] + [forms(*F1[e - 1], dp)]
            q_sum += f[0][1] - f[1][1] - f[2][1] + 2 * f[3][1]
            c_sum += f[0][2] - f[1][2] - f[2][2] + 2 * f[3][2]
        dm2 = max(dm2, abs(q_sum / 36 - Ecl[e][0])); dm3 = max(dm3, abs(c_sum / 36 - Ecl[e][1]))
    report("(c) E_pi[quadratic form of L^m_e]: block moments (1/B, -1/(B(B-1))) vs all 36 permutations",
           dm2 == 0, f"max|diff| = {dm2}")
    report("(c) E_pi[cubic form of L^m_e]: block moments (1/B, -1/(B(B-1)), 2/(B(B-1)(B-2))) vs all 36 permutations",
           dm3 == 0, f"max|diff| = {dm3}")
    # (d) the drift: exact series over all permutations (string route) vs Proposition A
    LmS, _, _, _ = string_series(lam, w0, d)
    LmC, _ = closed_taylor(lam, w0, d)
    mean_perm = [S.const(0)] * N
    for p in perms:
        dp = [d[p[j]] for j in range(N)]
        Lp, _, _, _ = string_series(lam, w0, dp)
        mean_perm = [mean_perm[e] + Lp[e] * Fr(1, 36) for e in range(N)]
    dmd = Fr(0); first_perm = Fr(0)
    for e in range(1, N):
        drift = LmS[e] - mean_perm[e]
        propA = (LmC[e][0], (LmC[e][1] - Ecl[e][0]) / 2, (LmC[e][2] - Ecl[e][1]) / 6)
        for k in range(3):
            dmd = max(dmd, abs(drift.c[k + 1] - propA[k]))
        first_perm = max(first_perm, abs(mean_perm[e].c[1]))
    report("(d) permuted mean has no first-order term (block-centred delta)", first_perm == 0, f"max|coeff| = {first_perm}")
    report("(d) drift D_e(t) exact (36 permutations, string route) vs Proposition A coefficients, orders 1-3",
           dmd == 0, f"max|diff| = {dmd}")


def ldl_psd(M):
    """Exact test of positive semidefiniteness by symmetric Gaussian elimination (LDL^T) in Q:
    a negative pivot, or a zero pivot with a non-zero remaining column, certifies 'not PSD'."""
    A = [row[:] for row in M]; n = len(A)
    for k in range(n):
        piv = A[k][k]
        if piv < 0:
            return False
        if piv == 0:
            if any(A[i][k] != 0 for i in range(k + 1, n)):
                return False
            continue
        for i in range(k + 1, n):
            f = A[i][k] / piv
            if f != 0:
                for j in range(k, n):
                    A[i][j] -= f * A[k][j]
    return True


def part_u1(lam, wvals, report):
    """(u1) Corollary 3.4: projection, Laplacian form, sandwich bounds -- exact in Q."""
    eps = Fr(1, 1000) if PROBE == "u1" else Fr(0)
    for tag, w0 in (("generic base point", wvals), ("block-constant base point", [Fr(2, 5)] * 3 + [Fr(7, 3)] * 3)):
        worst = {"proj": Fr(0), "rows": Fr(0), "trace": Fr(0), "QQ": Fr(0), "A1": Fr(0), "quad": Fr(0)}
        psd = {"A": True, "diag(l)-A": True, "diag(1-l)-A": True}
        xs = [[Fr(1, 2), Fr(-2, 3), Fr(3, 5), Fr(1, 7), Fr(-4, 5), Fr(2, 9)], [Fr(k * k - 3, k + 2) for k in range(N)]]
        for shifted in (False, True):
            for n in range(N):
                l, K, wt = kernel_data(lam, w0, n, shifted)
                wp = wt[:] if PROBE != "u1" else [wt[0] * 2] + wt[1:]
                KWK = [[sum(K[i][m] * wp[m] * K[m][j] for m in range(N)) for j in range(N)] for i in range(N)]
                worst["proj"] = max(worst["proj"], max(abs(KWK[i][j] - K[i][j]) for i in range(N) for j in range(N)))
                PP = [[wt[i] * wt[j] * K[i][j] ** 2 for j in range(N)] for i in range(N)]      # P o P, rational
                worst["rows"] = max(worst["rows"], max(abs(sum(PP[i]) - l[i]) for i in range(N)))
                worst["trace"] = max(worst["trace"], abs(sum(l) - (n + 1)))
                A = [[(l[i] if i == j else Fr(0)) - PP[i][j] for j in range(N)] for i in range(N)]
                QQ = [[((1 - l[i]) ** 2 if i == j else PP[i][j]) for j in range(N)] for i in range(N)]   # Q o Q, Q = I - P
                worst["QQ"] = max(worst["QQ"], max(abs(((1 - l[i]) if i == j else 0) - QQ[i][j] - A[i][j])
                                                   for i in range(N) for j in range(N)))
                worst["A1"] = max(worst["A1"], max(abs(sum(A[i])) for i in range(N)))
                for x in xs:
                    lhs = sum(x[i] * A[i][j] * x[j] for i in range(N) for j in range(N))
                    rhs = Fr(1, 2) * sum(PP[i][j] * (x[i] - x[j]) ** 2 for i in range(N) for j in range(N))
                    worst["quad"] = max(worst["quad"], abs(lhs - rhs))
                Ae = [[A[i][j] - (eps if i == j else 0) for j in range(N)] for i in range(N)]
                psd["A"] &= ldl_psd(Ae)
                psd["diag(l)-A"] &= ldl_psd([[(l[i] if i == j else 0) - A[i][j] for j in range(N)] for i in range(N)])
                psd["diag(1-l)-A"] &= ldl_psd([[((1 - l[i]) if i == j else 0) - A[i][j] for j in range(N)] for i in range(N)])
        report(f"(u1) K W K = K, i.e. P^2 = P (both families, n = 0..{N-1}; {tag})", worst["proj"] == 0, f"max|diff| = {worst['proj']}")
        report(f"(u1) rows of P o P sum to the leverages; trace = n+1 ({tag})", worst["rows"] == 0 and worst["trace"] == 0)
        report(f"(u1) A = diag(l) - P o P = diag(1-l) - Q o Q, A 1 = 0 ({tag})", worst["QQ"] == 0 and worst["A1"] == 0)
        report(f"(u1) x^T A x = 1/2 sum P_jk^2 (x_j - x_k)^2 ({tag})", worst["quad"] == 0, f"max|diff| = {worst['quad']}")
        report(f"(u1) exact LDL^T: A, diag(l) - A, diag(1-l) - A all PSD ({tag}{'; probe A - I/1000' if eps else ''})",
               all(psd.values()), ", ".join(k for k, v in psd.items() if not v) or "")
    # the two coefficient bounds on the drift example of part (d)
    from mpmath import mp, mpf, sqrt as msqrt
    mp.dps = 50
    w0 = [Fr(2, 5)] * 3 + [Fr(7, 3)] * 3
    d = [Fr(1, 2), Fr(-1, 3), Fr(-1, 6), Fr(2, 3), Fr(1, 4), Fr(-11, 12)]
    LmC, _ = closed_taylor(lam, w0, d); Ecl = block_moments_mean(lam, w0, d)
    lev0 = [kernel_data(lam, w0, n, False)[0] for n in range(N)]
    lev1 = [kernel_data(lam, w0, n, True)[0] for n in range(N)]
    Qb = [sum(d[j] ** 2 for j in range(N) if BLK[j] == b) for b in range(NB)]
    q = [Qb[BLK[j]] / B for j in range(N)]; d2 = [x * x for x in d]
    u = lambda lv, y: min(sum(lv[j] * y[j] for j in range(N)), sum((1 - lv[j]) * y[j] for j in range(N)))
    bmax = lambda lv: min(sum(Qb[b] * max(lv[j] for j in range(N) if BLK[j] == b) for b in range(NB)),
                          sum(Qb[b] * max(1 - lv[j] for j in range(N) if BLK[j] == b) for b in range(NB)))
    ok1 = ok2 = ok2r = True; r1 = []; r2 = []; r2r = []
    for e in range(1, N):
        c1 = LmC[e][0]; c2 = (LmC[e][1] - Ecl[e][0]) / 2
        Up = lambda y: u(lev0[0], y) + 2 * u(lev1[e - 1], y); Um = lambda y: u(lev0[e - 1], y) + u(lev0[e], y)
        bnd2r = max(Up(d2) + Um(q), Um(d2) + Up(q)) / 2                      # refined variant (sprint)
        Ue = bmax(lev0[0]) + 2 * bmax(lev1[e - 1]); Ve = bmax(lev0[e - 1]) + bmax(lev0[e])
        bnd2 = (Ue + Ve) / 2                                                    # Corollary 3.4 (referee form)
        ok2 &= abs(c2) <= bnd2; r2.append(float(bnd2 / abs(c2)) if c2 else float("inf"))
        ok2r &= abs(c2) <= bnd2r and bnd2r <= bnd2; r2r.append(float(bnd2r / abs(c2)) if c2 else float("inf"))
        ge = [lev0[0][j] - lev0[e - 1][j] - lev0[e][j] + 2 * lev1[e - 1][j] for j in range(N)]
        bnd1 = mpf(0)
        for b in range(NB):
            idx = [j for j in range(N) if BLK[j] == b]; gb = sum(ge[j] for j in idx) / B
            bnd1 += msqrt(mpf(sum((ge[j] - gb) ** 2 for j in idx).numerator) / sum((ge[j] - gb) ** 2 for j in idx).denominator) \
                    * msqrt(mpf(Qb[b].numerator) / Qb[b].denominator)
        v1 = mpf(abs(c1).numerator) / abs(c1).denominator
        ok1 &= v1 <= bnd1 + mpf(10) ** -40; r1.append(float(bnd1 / v1) if c1 else float("inf"))
    report("(u1) |d_1,e| <= sum_b ||bc(g_e)_b|| sqrt(Q_b) on the drift example, e = 1..5 (mpmath 50 digits)", ok1,
           "ratios " + " ".join(f"{x:.2f}" for x in r1))
    report("(u1) |d_2,e| <= (U_e + V_e)/2, b_n = min(sum_b Q_b max_b l, sum_b Q_b max_b (1-l)), drift example, e = 1..5 (exact)", ok2,
           "ratios " + " ".join(f"{x:.2f}" for x in r2))
    report("(u1) refined variant <= Corollary bound and >= |d_2,e| (sprint proposal, exact)", ok2r,
           "ratios " + " ".join(f"{x:.2f}" for x in r2r))


def part_u2(report):
    """(u2) Lemma 4.1: the finite second spectrum of equal weights -- exact (sympy)."""
    import sympy as sp
    z, t = sp.symbols("z t")
    gam = [sp.Integer(g) for g in (3, 4, 6, 7, 9, 10)]; gmax = gam[-1]
    lamq = [g ** 2 / gmax ** 2 for g in gam]
    p = sp.expand(sp.prod([z - L for L in lamq])); dp = sp.diff(p, z)
    w = [sp.Rational(1, N)] * N if PROBE != "u2" else [sp.Rational(1, 7)] * (N - 1) + [sp.Rational(2, 7)]
    W = sum(w[j] / (lamq[j] - z) for j in range(N))
    report("(u2) N W_N(z) p_N(z) + p_N'(z) = 0 identically (equal weights)" + (" [probe: unequal weights]" if PROBE == "u2" else ""),
           sp.simplify(sp.together(N * W * p + dp)) == 0)
    P = sp.Poly(dp, z)
    counts = [P.count_roots(lamq[j], lamq[j + 1]) for j in range(N - 1)]
    nonzero = all(dp.subs(z, L) != 0 for L in lamq)
    report("(u2) exactly one root of p_N' in each gap (lambda_j, lambda_{j+1}); p_N'(lambda_j) != 0 (strict interlacing)",
           counts == [1] * (N - 1) and nonzero and sp.degree(dp, z) == N - 1, f"counts {counts}")
    wu = [sp.Rational(k, 10) for k in (1, 2, 3, 1, 2, 1)]                     # unequal positive weights
    num = sp.Poly(sp.expand(sum(wu[j] * sp.prod([lamq[k] - z for k in range(N) if k != j]) for j in range(N))), z)
    cu = [num.count_roots(lamq[j], lamq[j + 1]) for j in range(N - 1)]
    report("(u2) arbitrary positive weights: exactly one zero of W_N in each gap (numerator of degree N-1)",
           cu == [1] * (N - 1) and num.degree() == N - 1, f"counts {cu}")
    PN = sp.prod([1 - t ** 2 / g ** 2 for g in gam])
    rhs = (-1) ** N * 2 * t / gmax ** 2 * dp.subs(z, t ** 2 / gmax ** 2) / sp.prod(lamq)
    report("(u2) dP_N/dt = (-1)^N (2t/gamma_max^2) p_N'(t^2/gamma_max^2) / prod lambda_j, P_N(t) = prod(1 - t^2/gamma_j^2)",
           sp.expand(sp.diff(PN, t) - rhs) == 0)



def omega_q(lam, w0, n, shifted):
    """Omega_n = diag(l) - P o P as a rational matrix (entries w_j w_k K_jk^2 are rational)."""
    l, K, wt = kernel_data(lam, w0, n, shifted)
    return [[(l[i] if i == j else Fr(0)) - wt[i] * wt[j] * K[i][j] ** 2 for j in range(N)] for i in range(N)], l, K, wt

def mat_rank(M):
    A = [row[:] for row in M]; r = 0; rows, cols = len(A), len(A[0])
    for c in range(cols):
        p = next((i for i in range(r, rows) if A[i][c] != 0), None)
        if p is None: continue
        A[r], A[p] = A[p], A[r]
        for i in range(rows):
            if i != r and A[i][c] != 0:
                f = A[i][c] / A[r][c]; A[i] = [x - f * y for x, y in zip(A[i], A[r])]
        r += 1
    return r


def part_c5(lam, report):
    """(c5) Corollary 3.4(ii): operator-norm form -- exact block-trace formula and d_2 identity."""
    import numpy as np
    w0 = [Fr(2, 5)] * 3 + [Fr(7, 3)] * 3
    d = [Fr(1, 2), Fr(-1, 3), Fr(-1, 6), Fr(2, 3), Fr(1, 4), Fr(-11, 12)]
    perms = list(all_block_perms()); S = perms[:7]
    LmC, _ = closed_taylor(lam, w0, d); Ecl = block_moments_mean(lam, w0, d)
    Om0 = [omega_q(lam, w0, n, False)[0] for n in range(N)]
    Om1 = [omega_q(lam, w0, n, True)[0] for n in range(N)]
    CB = [[(Fr(1) if i == j else Fr(0)) - (Fr(1, B) if BLK[i] == BLK[j] else Fr(0)) for j in range(N)] for i in range(N)]
    mm = lambda X, Y: [[sum(X[i][k] * Y[k][j] for k in range(N)) for j in range(N)] for i in range(N)]
    avg = lambda H, P: [[sum(H[p[i]][p[j]] for p in P) / len(P) for j in range(N)] for i in range(N)]
    qf = lambda H, x: sum(x[i] * H[i][j] * x[j] for i in range(N) for j in range(N))
    den = B if PROBE == "c5" else B - 1
    ok_block = ok_d2 = ok_s = ok_d0 = ok_bd = ok_sharp = True; ratios = []
    for e in range(1, N):
        H = [[Om0[0][i][j] - Om0[e - 1][i][j] - Om0[e][i][j] + 2 * Om1[e - 1][i][j] for j in range(N)] for i in range(N)]
        Hbar = avg(H, perms)
        CHC, CHbC = mm(mm(CB, H), CB), mm(mm(CB, Hbar), CB)
        kap = [sum(CHC[i][i] for i in range(N) if BLK[i] == b) / den for b in range(NB)]      # tr(C_b H_bb C_b) = tr of block of C_B H C_B
        blockform = [[(kap[BLK[i]] * CB[i][j] if BLK[i] == BLK[j] else Fr(0)) for j in range(N)] for i in range(N)]
        ok_block &= all(CHbC[i][j] == blockform[i][j] for i in range(N) for j in range(N))
        Hhat = [[CHC[i][j] - blockform[i][j] for j in range(N)] for i in range(N)]             # computable form
        d2 = (LmC[e][1] - Ecl[e][0]) / 2
        ok_d2 &= (qf(Hhat, d) / 2 == d2)
        Hs = avg(H, S); HhatS = mm(mm(CB, [[H[i][j] - Hs[i][j] for j in range(N)] for i in range(N)]), CB)
        dS = (qf(H, d) - sum(qf(H, [d[p[j]] for j in range(N)]) for p in S) / len(S)) / 2
        ok_s &= (qf(HhatS, d) / 2 == dS)
        O0bar = avg(Om0[0], perms); Z = mm(mm(CB, [[Om0[0][i][j] - O0bar[i][j] for j in range(N)] for i in range(N)]), CB)
        ok_d0 &= all(x == 0 for row in Z for x in row)
        Hf = np.array([[float(x) for x in row] for row in Hhat]); ev, V = np.linalg.eigh(Hf)
        Qtot = float(sum(x * x for x in d)); opn = float(np.max(np.abs(ev))); bnd = Qtot / 2 * opn
        ok_bd &= abs(float(d2)) <= bnd * (1 + 1e-12); ratios.append(bnd / abs(float(d2)))
        v = V[:, int(np.argmax(np.abs(ev)))]; v = v * np.sqrt(Qtot) / np.linalg.norm(v)
        ok_sharp &= abs(abs(0.5 * v @ Hf @ v) - bnd) <= 1e-12 * bnd and abs(v.reshape(NB, B).sum(1)).max() < 1e-12
    tag = " [probe: kappa with B]" if PROBE == "c5" else ""
    report("(c5) C_B Hbar_e C_B = diag_b(kappa_b C_b), kappa_b = tr(C_b (H_e)_bb C_b)/(B-1), vs all 36 permutations, e = 1..5" + tag, ok_block)
    report("(c5) d_2,e (Proposition 3.2) = 1/2 delta^T Hhat_e delta, Hhat_e = C_B H_e C_B - diag_b(kappa_b C_b), exact" + tag, ok_d2)
    report("(c5) sample version: d_2,e^(S) = 1/2 delta^T Hhat_e^(S) delta for a sample of 7 permutations, exact", ok_s)
    report("(c5) Delta_0 cancels: C_B (Omega_0 - mean_pi Omega_0) C_B = 0, exact", ok_d0)
    report("(c5) |d_2,e| <= Q_tot/2 ||Hhat_e|_U||_op, attained by the scaled top eigenvector (double)", ok_bd and ok_sharp,
           "ratios " + " ".join(f"{r:.2f}" for r in ratios))


def part_c1(lam, wvals, report):
    """(c1) Hessian increments: referee counterexample, update identity, variance bound -- exact."""
    import random
    lam3 = [Fr(1), Fr(2), Fr(4)]
    def om3(n):
        V = [[lam3[j] ** i for i in range(n + 1)] for j in range(3)]
        H = [[sum(V[j][a] * V[j][b] for j in range(3)) for b in range(n + 1)] for a in range(n + 1)]; Hi = inv(H)
        K = [[sum(V[j][a] * Hi[a][b] * V[k][b] for a in range(n + 1) for b in range(n + 1)) for k in range(3)] for j in range(3)]
        return [[(K[i][i] if i == j else 0) - K[i][j] ** 2 for j in range(3)] for i in range(3)]
    D = [[x - y for x, y in zip(r1, r0)] for r1, r0 in zip(om3(1), om3(0))]
    minor = D[0][0] * D[1][1] - D[0][1] * D[1][0]
    report("(c1) referee counterexample (nodes 1,2,4; equal weights): Omega_1 - Omega_0 has rank 2, not 1",
           mat_rank(D) == 2 and all(sum(r) == 0 for r in D), f"2x2 minor {minor}; 1764*D = {[[int(1764 * x) for x in r] for r in D]}")
    random.seed(1); fac = 1 if PROBE == "c1" else 2
    worst = Fr(0); slack_min = None; nchk = 0
    for shifted in (False, True):
        for n in range(1, N):
            On, ln, Kn, wt = omega_q(lam, wvals, n, shifted); Om, lm, Km, _ = omega_q(lam, wvals, n - 1, shifted)
            q = [wt[j] * (Kn[j][j] - Km[j][j]) for j in range(N)]
            rhs = [[(q[j] if j == k else 0) - fac * wt[j] * wt[k] * (Kn[j][k] - Km[j][k]) * Km[j][k] - q[j] * q[k] for k in range(N)] for j in range(N)]
            dO = [[On[j][k] - Om[j][k] for k in range(N)] for j in range(N)]
            worst = max(worst, max(abs(dO[j][k] - rhs[j][k]) for j in range(N) for k in range(N)))
            for _ in range(200):
                x = [Fr(random.randint(-9, 9), random.randint(1, 5)) for _ in range(N)]
                qf = sum(x[j] * dO[j][k] * x[k] for j in range(N) for k in range(N))
                var = sum(q[j] * x[j] ** 2 for j in range(N)) - sum(q[j] * x[j] for j in range(N)) ** 2
                sl = var - abs(qf); slack_min = sl if slack_min is None else min(slack_min, sl); nchk += 1
    report("(c1) Omega_n - Omega_{n-1} = diag(q) - 2 D_u P_{n-1} D_u - q q^T, both families, n = 1..5" + (" [probe: factor 1]" if fac == 1 else ""),
           worst == 0, f"max|diff| = {worst}")
    report(f"(c1) |x^T dOmega x| <= sum q x^2 - (sum q x)^2: {nchk} rational vectors", slack_min >= 0, f"min slack = {float(slack_min):.3e}")


def part_toda(lam, wvals, report):
    """(toda) Toda velocity: sum rules and the tau-derivative against the string route -- exact."""
    lev0 = [kernel_data(lam, wvals, n, False)[0] for n in range(N)]
    lev1 = [kernel_data(lam, wvals, n, True)[0] for n in range(N)]
    two = 1 if PROBE == "toda" else 2
    c = sum(wvals[j] * lam[j] for j in range(N)) / sum(wvals)
    for dname, d in (("lambda - (w.lambda/sum w) 1", [lam[j] - c for j in range(N)]), ("lambda", lam[:])):
        Lm, Ll, _, _ = string_series(lam, wvals, d)
        okm = okl = oks = True
        for e in range(1, N):
            gm = [lev0[0][j] - lev0[e - 1][j] - lev0[e][j] + two * lev1[e - 1][j] for j in range(N)]
            gl = [-2 * lev0[0][j] + 2 * lev0[e][j] + lev1[0][j] - lev1[e - 1][j] - lev1[e][j] for j in range(N)]
            oks &= sum(gm) == 0 and sum(gl) == 0
            okm &= Lm[e].c[1] == sum(gm[j] * lam[j] for j in range(N))
            okl &= Ll[e].c[1] == sum(gl[j] * lam[j] for j in range(N))
        report(f"(toda) d/dtau L^m_e, L^l_e along eta' = {dname}: equals g_e . lambda (string route), e = 1..5"
               + (" [probe: factor 2 dropped]" if two == 1 else ""), okm and okl)
    report("(toda) sum_j (g_e)_j = 0 for both telescopes (leverage sum rules), e = 1..5", oks)



def part_toda_cf(lam, wvals, report):
    """(toda_cf) Proposition 6.1: Toda velocities in continued-fraction coefficients -- exact."""
    sw = PROBE == "toda_cf"
    for tag, w0 in (("generic weights", wvals), ("block-constant weights", [Fr(2, 5)] * 3 + [Fr(7, 3)] * 3)):
        _, _, al, be = string_series(lam, w0, [Fr(0)] * N)                  # Jacobi data by the Stieltjes procedure
        al = [x.c[0] for x in al]; be = [x.c[0] for x in be]
        c = [Fr(0)] * (2 * N + 1); c[1] = al[0]
        for r in range(1, N):
            c[2 * r] = be[r] / c[2 * r - 1]; c[2 * r + 1] = al[r] - c[2 * r]  # c_{2N} stays 0
        m = [1 / be[0]]; l = [1 / (al[0] * m[0])]                          # canonical string from (1)
        for r in range(1, N):
            m.append(1 / (l[r - 1] ** 2 * m[r - 1] * be[r])); l.append(1 / (al[r] * m[r] - 1 / l[r - 1]))
        lev0 = [kernel_data(lam, w0, n, False)[0] for n in range(N)]
        lev1 = [kernel_data(lam, w0, n, True)[0] for n in range(N)]
        Lm, Ll, alS, beS = string_series(lam, w0, lam[:])                   # derivative along eta' = lambda
        okm = okl = oks = okr = True
        # Toda equations in Jacobi variables (diagonal of the Lax form J' = [(J_+ - J_-)/2, J]):
        # alpha_r' = beta_{r+1} - beta_r, beta_r' = beta_r (alpha_r - alpha_{r-1}); off-diagonal beta_1..beta_{N-1}
        # explicit boundary equations with the DECLARED beta_0 = s_0 (Section 2); no padded boundary vector
        v05 = PROBE == "toda_v05"                                         # probe: v0.5 form at r = 0
        da = [alS[r].c[1] for r in range(N)]; db = [beS[r].c[1] for r in range(N)]
        okb0 = da[0] == ((be[1] - be[0]) if v05 else be[1])
        okbi = all(da[r] == be[r + 1] - be[r] for r in range(1, N - 1))
        okbN = da[N - 1] == -be[N - 1]
        okbb = all(db[r] == be[r] * (al[r] - al[r - 1]) for r in range(1, N))
        oklax = okb0 and okbi and okbN and okbb
        for e in range(1, N):
            gm = [lev0[0][j] - lev0[e - 1][j] - lev0[e][j] + 2 * lev1[e - 1][j] for j in range(N)]
            gl = [-2 * lev0[0][j] + 2 * lev0[e][j] + lev1[0][j] - lev1[e - 1][j] - lev1[e][j] for j in range(N)]
            vm = sum(gm[j] * lam[j] for j in range(N)); vl = sum(gl[j] * lam[j] for j in range(N))
            cm = c[1] + (c[2 * e + 1] - c[2 * e] if sw else c[2 * e] - c[2 * e + 1])
            cl = c[2] - c[1] + c[2 * e + 1] - c[2 * e + 2]
            okm &= (vm == cm) and (Lm[e].c[1] == cm)
            okl &= (vl == cl) and (Ll[e].c[1] == cl)
            okr &= vm == 1 / (m[0] * l[0]) + (1 / m[e]) * (1 / l[e - 1] - 1 / l[e])
        oks = all(c[2 * r + 1] == 1 / (m[r] * l[r]) for r in range(N)) and all(c[2 * r] == 1 / (m[r] * l[r - 1]) for r in range(1, N))
        pr = " [probe: c_{2e} <-> c_{2e+1}]" if sw else ""
        report(f"(toda_cf) d/dtau L^m_e = c_1 + c_2e - c_2e+1 (leverages and string route), e = 1..{N-1}, {tag}{pr}", okm)
        report(f"(toda_cf) d/dtau L^l_e = c_2 - c_1 + c_2e+1 - c_2e+2 (leverages and string route), e = 1..{N-1}, {tag}", okl)
        report(f"(toda_cf) string reading c_2r = 1/(m_r l_r-1), c_2r+1 = 1/(m_r l_r), r = 0..{N-1}; mass velocity = 1/(m_0 l_0) + (1/l_e-1 - 1/l_e)/m_e, {tag}", oks and okr)
        report(f"(toda_cf) Toda equations, beta_0 = s_0: alpha_0' = beta_1; alpha_r' = beta_r+1 - beta_r (1<=r<=N-2); "
               f"alpha_N-1' = -beta_N-1; beta_r' = beta_r (alpha_r - alpha_r-1) (1<=r<=N-1), {tag}"
               + (" [probe: v0.5 form at r = 0]" if PROBE == "toda_v05" else ""), oklax,
               f"left {okb0}, interior {okbi}, right {okbN}, beta {okbb}")

    # referee counterexample (cycle 5, R1): nu = (delta_1 + delta_2)/2
    lam2, w2 = [Fr(1), Fr(2)], [Fr(1, 2), Fr(1, 2)]
    s0 = sum(w2); mu1 = sum(w * x for w, x in zip(w2, lam2)) / s0; mu2 = sum(w * x * x for w, x in zip(w2, lam2)) / s0
    a0dot = mu2 - mu1 ** 2                                 # d/dtau (s_1/s_0) under w e^{tau lambda}
    beta1 = sum(w * (x - mu1) ** 2 for w, x in zip(w2, lam2)) / s0   # ||P_1||^2/||P_0||^2, P_1 = lambda - alpha_0
    report("(toda_cf) referee counterexample nu = (delta_1 + delta_2)/2: alpha_0' = beta_1 = 1/4; v0.5 form beta_1 - beta_0 = -3/4",
           a0dot == beta1 == Fr(1, 4) and beta1 - s0 == Fr(-3, 4))


def part_bound(worlds, report):
    """(bound) Corollary 3.4 on world files: bound / |coefficient| (VERIFIED-NUM)."""
    import numpy as np, json
    SRC = open("drift_satz1_apply.py").read()
    pre = SRC[:SRC.index("K0=np.outer(P[0],P[0]); f0=forms(K0,wbar)")]
    out = {}
    for world in worlds:
        argv_save = sys.argv; sys.argv = ["drift_satz1_apply.py", world]
        ns = {"__name__": "drift_satz1_apply_preamble"}
        exec(compile(pre, "drift_satz1_apply.py[preamble]", "exec"), ns)
        sys.argv = argv_save
        L0, L1, dl, blk, CUT, BS, NB_ = ns["L0"], ns["L1"], ns["dl"], ns["blk"], ns["CUT"], ns["BS"], ns["NB"]
        R = np.load(world.replace(".npz", "_satz1.npz")); D1, D2 = R["D1"], R["D2"]
        Qb = np.array([(dl[blk == b] ** 2).sum() for b in range(NB_)]); q = Qb[blk] / BS; d2 = dl ** 2
        u = lambda lv, y: min(lv @ y, (1 - lv) @ y)
        bmx = lambda lv: min(sum(Qb[b] * lv[blk == b].max() for b in range(NB_)), sum(Qb[b] * (1 - lv[blk == b]).max() for b in range(NB_)))
        b1 = np.zeros(CUT); b2 = np.zeros(CUT); b2r = np.zeros(CUT); b5 = np.zeros(CUT); d2h = np.zeros(CUT)
        P_, Q_, wbar, wl = ns["P"], ns["Q"], ns["wbar"], ns["wl"]
        Omg = lambda K, wt: np.diag(wt * np.diag(K)) - np.outer(wt, wt) * K ** 2
        Cb = np.eye(BS) - np.ones((BS, BS)) / BS; Qtot = float((dl ** 2).sum())
        K0 = np.outer(P_[0], P_[0]); O00 = Omg(K0, wbar); Kprev = K0.copy(); K1 = np.outer(Q_[0], Q_[0])
        for e in range(1, CUT):
            ge = L0[0] - L0[e - 1] - L0[e] + 2 * L1[e - 1]
            gc = ge - np.array([ge[blk == b].mean() for b in range(NB_)])[blk]
            b1[e] = sum(np.linalg.norm(gc[blk == b]) * np.sqrt(Qb[b]) for b in range(NB_))
            Up = lambda y: u(L0[0], y) + 2 * u(L1[e - 1], y); Um = lambda y: u(L0[e - 1], y) + u(L0[e], y)
            b2r[e] = 0.5 * max(Up(d2) + Um(q), Um(d2) + Up(q))
            b2[e] = 0.5 * (bmx(L0[0]) + 2 * bmx(L1[e - 1]) + bmx(L0[e - 1]) + bmx(L0[e]))
            if e > 1: K1 = K1 + np.outer(Q_[e - 1], Q_[e - 1])
            Ke = Kprev + np.outer(P_[e], P_[e])
            He = O00 - Omg(Kprev, wbar) - Omg(Ke, wbar) + 2 * Omg(K1, wl)
            H4 = He.reshape(NB_, BS, NB_, BS)
            C4 = H4 - H4.mean(1, keepdims=True) - H4.mean(3, keepdims=True) + H4.mean((1, 3), keepdims=True)
            Hh = C4.reshape(len(dl), len(dl)).copy()
            for b in range(NB_):
                sl_ = slice(b * BS, (b + 1) * BS); Hh[sl_, sl_] -= np.trace(Hh[sl_, sl_]) / (BS - 1) * Cb
            d2h[e] = 0.5 * dl @ Hh @ dl; b5[e] = Qtot / 2 * np.max(np.abs(np.linalg.eigvalsh(Hh)))
            Kprev = Ke
        ee = np.arange(1, CUT)
        dev5 = float(np.max(np.abs(d2h[ee] - D2[ee])) / np.max(np.abs(D2[ee]))); r5 = b5[ee] / np.abs(D2[ee])
        ok5 = bool(dev5 < 1e-10 and np.all(b5[ee] >= np.abs(D2[ee]) * (1 - 1e-12)) and np.all(b5[ee] <= b2[ee]))
        ok = bool(np.all(b1[ee] >= np.abs(D1[ee]) * (1 - 1e-12)) and np.all(b2[ee] >= np.abs(D2[ee]) * (1 - 1e-12))
                  and np.all(b2r[ee] >= np.abs(D2[ee]) * (1 - 1e-12)) and np.all(b2r[ee] <= b2[ee] * (1 + 1e-12)))
        r1 = b1[ee] / np.abs(D1[ee]); r2 = b2[ee] / np.abs(D2[ee]); e = CUT - 1
        out[world] = dict(ratio1_cut=float(b1[e] / abs(D1[e])), ratio2_cut=float(b2[e] / abs(D2[e])),
                          ratio1_median=float(np.median(r1)), ratio2_median=float(np.median(r2)),
                          bound1_cut=float(b1[e]), d1_cut=float(D1[e]), bound2_cut=float(b2[e]), d2_cut=float(D2[e]),
                          ratio2_refined_cut=float(b2r[e] / abs(D2[e])), ratio2_refined_median=float(np.median(b2r[ee] / np.abs(D2[ee]))),
                          c5_ratio_cut=float(r5[-1]), c5_ratio_min=float(r5.min()), c5_ratio_median=float(np.median(r5)),
                          c5_ratio_max=float(r5.max()), c5_d2_reldev=dev5, Q_tot=Qtot,
                          c5_ref_e={str(k): float(r5[k - 1]) for k in (1, 10, 50, 100, 200, 300, 424)})
        report(f"(bound) {world}: bound >= |coefficient| for e = 1..{CUT-1} (orders 1 and 2)", ok,
               f"cut: {b1[e]:.4f}/{abs(D1[e]):.4f} = {b1[e]/abs(D1[e]):.2f} (order 1), {b2[e]:.4f}/{abs(D2[e]):.4f} = "
               f"{b2[e]/abs(D2[e]):.2f} (order 2); median ratios {np.median(r1):.2f} / {np.median(r2):.2f}; refined variant: cut "
               f"{b2r[e]/abs(D2[e]):.2f}, median {np.median(b2r[ee]/np.abs(D2[ee])):.2f}")
        report(f"(bound) {world}: C5 operator-norm bound: d_2 from Hhat = exact permutation mean (rel. dev {dev5:.1e}), "
               f"bound >= |d_2| and <= block-maxima form for all e", ok5,
               f"ratio min {r5.min():.1f} / median {np.median(r5):.1f} / max {r5.max():.1f}; cut {r5[-1]:.1f}; "
               f"at e = 1,10,50,100,200,300,424: " + " ".join(f"{r5[k-1]:.1f}" for k in (1, 10, 50, 100, 200, 300, 424)))
    old = json.load(open("krein_bound_ratios.json")) if __import__("os").path.exists("krein_bound_ratios.json") else {}
    old.update(out); json.dump(old, open("krein_bound_ratios.json", "w"), indent=1)

if __name__ == "__main__":
    sys.exit(main())
