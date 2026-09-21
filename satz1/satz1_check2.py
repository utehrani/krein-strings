#!/usr/bin/env python3
"""satz1_check2.py -- exact check of the ASSEMBLED calculus (Theorems A/B).

Checks the full chain, not only the building blocks:

  F_e(eta) = log m_e   with the scale fix  sum_r m_r = beta_0 = s_0,
  L_r      = log(m_r/m_0) = logD_0 - logD_{r-1} - logD_r + 2 logD'_{r-1},
  log m_0  = log beta_0 - log sum_r exp(L_r),

  (A) grad F_e = grad L_e + pi - sum_r sigma_r grad L_r
  (B) Hess F_e = Hess L_e + (diag pi - pi pi^T)
                 - [ sum_r sigma_r (Hess L_r + g_r g_r^T) - gbar gbar^T ]

with pi_j = w_j/beta_0, sigma_r = m_r / sum m, g_r = grad L_r,
gbar = sum_r sigma_r g_r, and grad L_r assembled from the leverages

  l0_{n,j} = w_j K0_n(lam_j),  l1_{n,j} = w_j lam_j K1_n(lam_j).

Left-hand sides come from SYMBOLIC differentiation of log m_e as a function
of the weights; right-hand sides from the closed formulas. Standard: == 0.
"""
from sympy import (Rational, Matrix, symbols, simplify, diff, log, exp, together)

N = 5
LAM = [Rational(1, 7), Rational(2, 5), Rational(3, 4), Rational(11, 10),
       Rational(13, 8)]
WNUM = [Rational(1, 3), Rational(2, 7), Rational(1, 2), Rational(3, 5),
        Rational(4, 9)]
w = symbols('w0:%d' % N, positive=True)
SUB = {w[i]: WNUM[i] for i in range(N)}

results = []


def check(name, expr):
    v = simplify(expr)
    ok = (v == 0)
    results.append((name, ok, v))
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}: difference = {v}")
    return ok


def mom(k, wts):
    return sum(wts[j] * LAM[j] ** k for j in range(N))


def hank(shift, n, wts):
    if n < 0:
        return Rational(1)
    return Matrix(n + 1, n + 1, lambda i, j: mom(i + j + shift, wts)).det()


# ---- symbolic string coordinates -------------------------------------------
def log_m_e_symbolic(e, wts):
    """log m_e with the scale fix sum_r m_r = beta_0 = s_0."""
    Lr = [Rational(0)]
    for r in range(1, N):
        Lr.append(log(hank(0, 0, wts)) - log(hank(0, r - 1, wts))
                  - log(hank(0, r, wts)) + 2 * log(hank(1, r - 1, wts)))
    logm0 = log(mom(0, wts)) - log(sum(exp(x) for x in Lr))
    return Lr[e] + logm0, Lr


E_INDEX = 3
F, LR = log_m_e_symbolic(E_INDEX, list(w))

# ---- closed-form ingredients at the rational point -------------------------
def Hmat(shift, n, wts):
    return Matrix(n + 1, n + 1, lambda a, b: mom(a + b + shift, wts))


def kern(shift, n, j, k, wts):
    """K_n(lam_j, lam_k) for the shifted family."""
    vj = Matrix(n + 1, 1, lambda a, _: LAM[j] ** a)
    vk = Matrix(n + 1, 1, lambda a, _: LAM[k] ** a)
    return (vj.T * Hmat(shift, n, wts).inv() * vk)[0, 0]


def lev0(n, j, wts):
    return wts[j] * kern(0, n, j, j, wts)


def lev1(n, j, wts):
    return wts[j] * LAM[j] * kern(1, n, j, j, wts)


def gradL(r, wts):
    """grad_eta L_r = l0_{0,.} - l0_{r-1,.} - l0_{r,.} + 2 l1_{r-1,.}"""
    if r == 0:
        return [Rational(0)] * N
    return [lev0(0, j, wts) - lev0(r - 1, j, wts) - lev0(r, j, wts)
            + 2 * lev1(r - 1, j, wts) for j in range(N)]


def hessL(r, wts):
    """Hess_eta L_r, termwise from the second-derivative identity."""
    if r == 0:
        return Matrix.zeros(N, N)

    def block(shift, n, sgn):
        M = Matrix.zeros(N, N)
        for j in range(N):
            for k in range(N):
                lv = (lev0(n, j, wts) if shift == 0 else lev1(n, j, wts))
                Kjk = kern(shift, n, j, k, wts)
                wj = wts[j] * (LAM[j] if shift == 1 else 1)
                wk = wts[k] * (LAM[k] if shift == 1 else 1)
                M[j, k] = sgn * ((lv if j == k else 0) - wj * wk * Kjk ** 2)
        return M

    return (block(0, 0, 1) + block(0, r - 1, -1) + block(0, r, -1)
            + block(1, r - 1, 2))


# ---- (A) gradient -----------------------------------------------------------
print("== satz1_check2 :: assembled calculus, N =", N, ", e =", E_INDEX, "==")
beta0 = mom(0, WNUM)
pi = [WNUM[j] / beta0 for j in range(N)]
mvals = [1]
for r in range(1, N):
    mvals.append(exp(LR[r].subs(SUB)))
mvals = [simplify(v) for v in mvals]
tot = sum(mvals)
sigma = [v / tot for v in mvals]

g = [gradL(r, WNUM) for r in range(N)]
gbar = [sum(sigma[r] * g[r][j] for r in range(N)) for j in range(N)]

for j in range(N):
    lhs = diff(F, w[j]) * w[j]                 # d/d eta_j
    lhs = simplify(lhs.subs(SUB))
    rhs = g[E_INDEX][j] + pi[j] - gbar[j]
    check("A grad F, j=%d" % j, lhs - rhs)

# ---- (B) Hessian ------------------------------------------------------------
HL = [hessL(r, WNUM) for r in range(N)]
Hsoft = Matrix.zeros(N, N)
for r in range(N):
    for a in range(N):
        for b in range(N):
            Hsoft[a, b] += sigma[r] * (HL[r][a, b] + g[r][a] * g[r][b])
for a in range(N):
    for b in range(N):
        Hsoft[a, b] -= gbar[a] * gbar[b]

for (j, k) in ((0, 0), (1, 3), (2, 4), (4, 4)):
    lhs = w[j] * diff(w[k] * diff(F, w[k]), w[j])
    lhs = simplify(lhs.subs(SUB))
    rhs = (HL[E_INDEX][j, k]
           + ((pi[j] if j == k else 0) - pi[j] * pi[k])
           - Hsoft[j, k])
    check("B Hess F, (j,k)=(%d,%d)" % (j, k), lhs - rhs)

bad = [r for r in results if not r[1]]
print("\n== summary: %d checks, %d exact zeros, %d FAILURES =="
      % (len(results), len(results) - len(bad), len(bad)))
for name, _, v in bad:
    print("   FAIL:", name, "->", v)
raise SystemExit(1 if bad else 0)
