#!/usr/bin/env python3
"""satz1_check4.py -- H1-(iii): the CANONICAL GAUGE m_0 = 1/s_0.

Claim under test (raised by the external review, to be verified, not
believed): under the endpoint convention of (D1)-(D3), the gauge
m_0 = 1/s_0 produces the string whose Weyl function

        W(z) = e_0^T (K - z M)^{-1} e_0

equals  sum_j w_j / (lam_j - z)  exactly, i.e. whose principal spectral
measure IS nu -- and in that gauge the calculus loses the softmax term:

        grad_eta log m_0 = -pi ,      grad_eta log m_e = g_e - pi .

Standard: every reported difference is exactly 0 in Q.
"""
import sympy as sp

results = []


def check(name, expr):
    v = sp.simplify(expr)
    ok = (v == 0)
    results.append((name, ok, v))
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}: difference = {v}")
    return ok


def moments(lam, ws, K):
    return [sum(ws[j] * lam[j] ** k for j in range(len(lam))) for k in range(K)]


def jacobi(lam, ws):
    """exact Jacobi data by orthogonalization (independent of any Hankel route)"""
    N = len(lam)

    def ip(f, g):
        return sum(ws[j] * f[j] * g[j] for j in range(N))

    pp = [sp.Integer(0)] * N
    pc = [sp.Integer(1)] * N
    al, be = [], [ip(pc, pc)]
    for k in range(N):
        a = ip([lam[j] * pc[j] for j in range(N)], pc) / ip(pc, pc)
        al.append(a)
        if k < N - 1:
            pn = [(lam[j] - a) * pc[j] - (ip(pc, pc) / ip(pp, pp)) * pp[j]
                  if k > 0 else (lam[j] - a) * pc[j] for j in range(N)]
            be.append(ip(pn, pn) / ip(pc, pc))
            pp, pc = pc, pn
    return al, be


def string(lam, ws, gauge):
    """(D1)-(D3); gauge is 'total-mass' (sum m = s_0) or 'canonical' (m_0 = 1/s_0)"""
    N = len(lam)
    al, be = jacobi(lam, ws)
    m = [sp.Integer(1)]
    l = [1 / (al[0] * m[0])]
    for r in range(1, N):
        m.append(1 / (l[r - 1] ** 2 * be[r] * m[r - 1]))
        l.append(1 / (al[r] * m[r] - 1 / l[r - 1]))
    s0 = moments(lam, ws, 1)[0]
    c = s0 / sum(m) if gauge == "total-mass" else 1 / (s0 * m[0])
    return [v / c for v in l], [v * c for v in m], al, be


def weyl(l, m, z):
    """W(z) = e_0^T (K - zM)^{-1} e_0 for the spring matrix K of (l, m):
       K[0,0] = 1/l_0, K[r,r] = 1/l_{r-1} + 1/l_r, K[r-1,r] = -1/l_{r-1}."""
    N = len(m)
    K = sp.zeros(N, N)
    K[0, 0] = 1 / l[0]
    for r in range(1, N):
        K[r, r] = 1 / l[r - 1] + 1 / l[r]
        K[r - 1, r] = K[r, r - 1] = -1 / l[r - 1]
    M = sp.diag(*m)
    A = K - z * M
    e0 = sp.Matrix([1] + [0] * (N - 1))
    return (e0.T * A.inv() * e0)[0, 0]


z = sp.Symbol('z')

# ---------------------------------------------------------------- part 1
print("== H1-(iii): identification of the principal spectral measure ==")
for LAM, W in (([sp.Rational(1, 3), sp.Rational(5, 4), sp.Rational(7, 2)],
                [sp.Rational(2, 3), sp.Rational(1, 2), sp.Rational(4, 5)]),
               ([sp.Rational(1, 7), sp.Rational(2, 5), sp.Rational(3, 4),
                 sp.Rational(11, 5)],
                [sp.Rational(1, 3), sp.Rational(2, 7), sp.Rational(1, 2),
                 sp.Rational(3, 5)])):
    N = len(LAM)
    target = sum(W[j] / (LAM[j] - z) for j in range(N))
    l_c, m_c, _, _ = string(LAM, W, "canonical")
    check("N=%d canonical gauge: W(z) = sum_j w_j/(lam_j - z)" % N,
          sp.together(weyl(l_c, m_c, z) - target))
    check("N=%d canonical gauge: m_0 = 1/s_0" % N,
          m_c[0] - 1 / sum(W))
    l_t, m_t, _, _ = string(LAM, W, "total-mass")
    fac = sp.simplify(sp.together(weyl(l_t, m_t, z) / target))
    print("      total-mass gauge: W(z)/target = %s  (= 1/(m_0 s_0))"
          % fac)
    check("N=%d gauge factor is 1/(m_0 s_0)" % N, fac - 1 / (m_t[0] * sum(W)))
    check("N=%d telescopes are gauge-invariant" % N,
          sum(sp.simplify(m_c[r] / m_c[0] - m_t[r] / m_t[0])
              + sp.simplify(l_c[r] / l_c[0] - l_t[r] / l_t[0])
              for r in range(N)))

# ---------------------------------------------------------------- part 2
print("\n== canonical-gauge calculus: no softmax ==")
N, E = 4, 2
LAM = [sp.Rational(1, 7), sp.Rational(2, 5), sp.Rational(3, 4),
       sp.Rational(11, 5)]
WN = [sp.Rational(1, 3), sp.Rational(2, 7), sp.Rational(1, 2),
      sp.Rational(3, 5)]
w = sp.symbols('w0:4', positive=True)
SUB = {w[i]: WN[i] for i in range(N)}


def hank(shift, n, ws):
    if n < 0:
        return sp.Integer(1)
    s = moments(LAM, ws, 2 * N + 2)
    return sp.Matrix(n + 1, n + 1, lambda i, j: s[i + j + shift]).det()


def Lm(r, ws):
    if r == 0:
        return sp.Integer(0)
    return (sp.log(hank(0, 0, ws)) - sp.log(hank(0, r - 1, ws))
            - sp.log(hank(0, r, ws)) + 2 * sp.log(hank(1, r - 1, ws)))


def Ll(r, ws):
    if r == 0:
        return sp.Integer(0)
    return (-2 * sp.log(hank(0, 0, ws)) + 2 * sp.log(hank(0, r, ws))
            + sp.log(hank(1, 0, ws)) - sp.log(hank(1, r - 1, ws))
            - sp.log(hank(1, r, ws)))


s0sym = sum(w)
s1sym = sum(w[j] * LAM[j] for j in range(N))
# canonical gauge: log m_0 = -log s_0 ; log l_0 = log D_0 - log D'_0 + log s_0
logm_e = Lm(E, list(w)) - sp.log(s0sym)
logl_e = Ll(E, list(w)) + sp.log(hank(0, 0, list(w))) \
    - sp.log(hank(1, 0, list(w))) + sp.log(s0sym)

# independent right-hand sides from leverages
def Hm(shift, n, ws):
    s = moments(LAM, ws, 2 * N + 2)
    return sp.Matrix(n + 1, n + 1, lambda a, b: s[a + b + shift])


def kern(shift, n, j, k, ws):
    vj = sp.Matrix(n + 1, 1, lambda a, _: LAM[j] ** a)
    vk = sp.Matrix(n + 1, 1, lambda a, _: LAM[k] ** a)
    return (vj.T * Hm(shift, n, ws).inv() * vk)[0, 0]


def lev(shift, n, j, ws):
    f = ws[j] * (LAM[j] if shift == 1 else 1)
    return f * kern(shift, n, j, j, ws)


def gLm(r, j):
    if r == 0:
        return sp.Integer(0)
    return (lev(0, 0, j, WN) - lev(0, r - 1, j, WN) - lev(0, r, j, WN)
            + 2 * lev(1, r - 1, j, WN))


def gLl(r, j):
    if r == 0:
        return sp.Integer(0)
    return (-2 * lev(0, 0, j, WN) + 2 * lev(0, r, j, WN) + lev(1, 0, j, WN)
            - lev(1, r - 1, j, WN) - lev(1, r, j, WN))


pi = [WN[j] / sum(WN) for j in range(N)]
q = [WN[j] * LAM[j] / s1sym.subs(SUB) for j in range(N)]

for j in range(N):
    lhs = sp.simplify((w[j] * sp.diff(logm_e, w[j])).subs(SUB))
    check("grad log m_e (canonical), j=%d  ->  g_e - pi" % j,
          lhs - (gLm(E, j) - pi[j]))
    lhs = sp.simplify((w[j] * sp.diff(logl_e, w[j])).subs(SUB))
    check("grad log l_e (canonical), j=%d  ->  h_e + 2pi - q" % j,
          lhs - (gLl(E, j) + 2 * pi[j] - q[j]))


def d2logD(shift, n, j, k):
    if n < 0:
        return sp.Integer(0)
    wj = WN[j] * (LAM[j] if shift == 1 else 1)
    wk = WN[k] * (LAM[k] if shift == 1 else 1)
    base = -wj * wk * kern(shift, n, j, k, WN) ** 2
    if j == k:
        base += lev(shift, n, j, WN)
    return base


def HLm(r, j, k):
    if r == 0:
        return sp.Integer(0)
    return (d2logD(0, 0, j, k) - d2logD(0, r - 1, j, k) - d2logD(0, r, j, k)
            + 2 * d2logD(1, r - 1, j, k))


for (j, k) in ((0, 0), (1, 3), (2, 3)):
    lhs = sp.simplify((w[j] * sp.diff(w[k] * sp.diff(logm_e, w[k]), w[j]))
                      .subs(SUB))
    rhs = HLm(E, j, k) - ((pi[j] if j == k else 0) - pi[j] * pi[k])
    check("Hess log m_e (canonical), (%d,%d)  ->  H[L_e] - (diag pi - pi pi^T)"
          % (j, k), lhs - rhs)

bad = [r for r in results if not r[1]]
print("\n== summary: %d checks, %d exact zeros, %d FAILURES =="
      % (len(results), len(results) - len(bad), len(bad)))
for n, _, v in bad:
    print("   FAIL:", n, "->", v)
raise SystemExit(1 if bad else 0)
