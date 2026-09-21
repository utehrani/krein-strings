#!/usr/bin/env python3
"""satz1_check.py -- Zero-Trust re-verification of the Satz-I chain.

Independent of the project scripts: rebuilds everything from the measure
in exact rational arithmetic and checks

  (A) Lemma 0   : c_k as Hankel quotients  <->  S-fraction of the moment series
  (B) contraction: alpha_0=c_1, alpha_r=c_2r+c_2r+1, beta_r=c_2r-1 c_2r
                   against the exact Jacobi matrix (Gram-Schmidt)
  (C) Lemma 1   : (M_r),(L_r) against the string built from (D1)-(D3),
                  in the ZERO-BASED mass convention m_0..m_{N-1}
  (D) leverage  : d/d eta_j log Delta_n = w_j K0_n(lam_j), sum rule n+1
  (E) Hessian   : d2/d eta_j d eta_k log Delta_n
                    = delta_jk l0_{n,j} - w_j w_k K0_n(lam_j,lam_k)^2

Every check reports an exact difference; the standard is  == 0.
"""
from sympy import Rational, Matrix, symbols, simplify, zeros, eye, diff, log, expand

N = 7
# --- exact rational measure -------------------------------------------------
LAM = [Rational(1, 7), Rational(2, 5), Rational(3, 4), Rational(11, 10),
       Rational(13, 8), Rational(9, 4), Rational(7, 2)]
W = [Rational(1, 3), Rational(2, 7), Rational(1, 2), Rational(3, 5),
     Rational(4, 9), Rational(5, 6), Rational(2, 11)]
assert len(LAM) == len(W) == N
KMAX = 2 * N + 2
S = [sum(W[j] * LAM[j] ** k for j in range(N)) for k in range(KMAX + 1)]


def hankel(shift, n):
    """Delta_n (shift=0) resp. Delta'_n (shift=1); Delta_{-1}=1."""
    if n < 0:
        return Rational(1)
    return Matrix(n + 1, n + 1,
                  lambda i, j: S[i + j + shift]).det()


D = [hankel(0, n) for n in range(-1, N + 1)]      # D[n+1] = Delta_n
Dp = [hankel(1, n) for n in range(-1, N + 1)]     # Dp[n+1] = Delta'_n


def Del(n):
    return D[n + 1]


def Delp(n):
    return Dp[n + 1]


results = []


def check(name, diff_expr, extra=""):
    v = simplify(diff_expr)
    ok = (v == 0)
    results.append((name, ok, v))
    print(f"  [{'OK ' if ok else 'FAIL'}] {name}: difference = {v}  {extra}")
    return ok


print("== satz1_check :: exact rational verification, N =", N, "==")
print("   Delta_n nonzero for n <= %d;  Delta_%d = %s"
      % (N - 1, N, Del(N)))

# --- (A) Lemma 0 ------------------------------------------------------------
# c_{2n+1} = Delta_{n-1} Delta'_n / (Delta_n Delta'_{n-1})
# c_{2n}   = Delta_n Delta'_{n-2} / (Delta_{n-1} Delta'_{n-1})
CMAX = 2 * (N - 1) + 1
c = {}
for n in range(0, N):
    if 2 * n + 1 <= CMAX:
        c[2 * n + 1] = Del(n - 1) * Delp(n) / (Del(n) * Delp(n - 1))
    if 1 <= n and 2 * n <= CMAX:
        c[2 * n] = Del(n) * Delp(n - 2) / (Del(n - 1) * Delp(n - 1))

z = symbols('z')
# S-fraction  F(z) = s_0 / (1 - c_1 z/(1 - c_2 z/(1 - ...)))
tail = Rational(0)
for k in sorted(c, reverse=True):
    tail = c[k] * z / (1 - tail)
F = S[0] / (1 - tail)
ser = F.series(z, 0, CMAX + 1).removeO().expand()
target = sum(S[k] * z ** k for k in range(CMAX + 1))
check("A  Lemma 0: S-fraction reproduces the moment series to z^%d" % CMAX,
      expand(ser - target))

# --- (B) contraction against the exact Jacobi matrix ------------------------
# exact three-term recurrence from the discrete inner product
def ip(f, g):
    return sum(W[j] * f[j] * g[j] for j in range(N))


p_prev = [Rational(0)] * N
p_cur = [Rational(1)] * N
alpha, beta = [], [S[0]]          # beta_0 := s_0 (total mass) as in RKPW
for k in range(N):
    a = ip([LAM[j] * p_cur[j] for j in range(N)], p_cur) / ip(p_cur, p_cur)
    alpha.append(a)
    if k < N - 1:
        b = ip(p_cur, p_cur) / ip(p_prev, p_prev) if k > 0 else None
        p_next = [(LAM[j] - a) * p_cur[j] -
                  (ip(p_cur, p_cur) / ip(p_prev, p_prev)) * p_prev[j]
                  if k > 0 else (LAM[j] - a) * p_cur[j]
                  for j in range(N)]
        beta.append(ip(p_next, p_next) / ip(p_cur, p_cur))
        p_prev, p_cur = p_cur, p_next

ok = True
ok &= check("B1 contraction alpha_0 = c_1", alpha[0] - c[1])
for r in range(1, N):
    if 2 * r + 1 in c:
        ok &= check("B2 contraction alpha_%d = c_%d + c_%d"
                    % (r, 2 * r, 2 * r + 1),
                    alpha[r] - (c[2 * r] + c[2 * r + 1]))
    if 2 * r in c and 2 * r - 1 in c:
        ok &= check("B3 contraction beta_%d  = c_%d c_%d"
                    % (r, 2 * r - 1, 2 * r),
                    beta[r] - c[2 * r - 1] * c[2 * r])

# --- (C) Lemma 1 in the ZERO-BASED mass convention --------------------------
# (D1) d_0     = 1/(l_0 m_0)
# (D2) beta_r  = 1/(l_{r-1}^2 m_{r-1} m_r)      r = 1..N-1
# (D3) d_r m_r = 1/l_{r-1} + 1/l_r              r = 1..N-1
m = [Rational(1)]
l = [1 / (alpha[0] * m[0])]
for r in range(1, N):
    m.append(1 / (l[r - 1] ** 2 * beta[r] * m[r - 1]))       # from (D2)
    l.append(1 / (alpha[r] * m[r] - 1 / l[r - 1]))           # from (D3)

for r in range(1, N):
    Mr = Del(0) * Delp(r - 1) ** 2 / (Del(r - 1) * Del(r))
    Lr = Del(r) ** 2 * Delp(0) / (Del(0) ** 2 * Delp(r - 1) * Delp(r))
    check("C1 (M_%d): m_%d/m_0 = D_0 D'^2_{%d}/(D_{%d} D_%d)"
          % (r, r, r - 1, r - 1, r), m[r] / m[0] - Mr)
    check("C2 (L_%d): l_%d/l_0 = D_%d^2 D'_0/(D_0^2 D'_{%d} D'_%d)"
          % (r, r, r, r - 1, r), l[r] / l[0] - Lr)

# invariants of the invariant induction
for r in range(1, N):
    check("C3 P(%d): 1/(l_%d m_%d) = c_%d" % (r, r - 1, r - 1, 2 * r - 1),
          1 / (l[r - 1] * m[r - 1]) - c[2 * r - 1])
for r in range(1, N):
    if 2 * r in c:
        check("C4 Z(%d): 1/(l_%d m_%d) = c_%d" % (r, r - 1, r, 2 * r),
              1 / (l[r - 1] * m[r]) - c[2 * r])

# --- (D) leverage identity --------------------------------------------------
# H_n = sum_j w_j v_j v_j^T,  v_j = (1, lam_j, ..., lam_j^n)
def Hmat(n, wts):
    return Matrix(n + 1, n + 1,
                  lambda a, b: sum(wts[j] * LAM[j] ** (a + b)
                                   for j in range(N)))


def leverage(n, wts, j):
    v = Matrix(n + 1, 1, lambda a, _: LAM[j] ** a)
    return (wts[j] * (v.T * Hmat(n, wts).inv() * v))[0, 0]


ws = symbols('w0:%d' % N, positive=True)
for n in (0, 2, 4):
    Hs = Matrix(n + 1, n + 1,
                lambda a, b: sum(ws[j] * LAM[j] ** (a + b) for j in range(N)))
    dets = Hs.det()
    for j in (0, 3):
        # d/d eta_j = w_j d/d w_j
        lhs = simplify(ws[j] * diff(log(dets), ws[j]))
        rhs_sym = ws[j] * (Matrix(n + 1, 1, lambda a, _: LAM[j] ** a).T
                           * Hs.inv()
                           * Matrix(n + 1, 1, lambda a, _: LAM[j] ** a))[0, 0]
        sub = {ws[i]: W[i] for i in range(N)}
        check("D1 leverage n=%d, j=%d" % (n, j),
              (lhs - rhs_sym).subs(sub))
    tot = sum(leverage(n, W, j) for j in range(N))
    check("D2 sum rule n=%d: sum_j l0_{n,j} = %d" % (n, n + 1), tot - (n + 1))

# --- (E) Hessian identity ---------------------------------------------------
for n in (0, 2, 3):
    Hs = Matrix(n + 1, n + 1,
                lambda a, b: sum(ws[j] * LAM[j] ** (a + b) for j in range(N)))
    dets = Hs.det()
    sub = {ws[i]: W[i] for i in range(N)}
    for (j, k) in ((1, 1), (1, 4), (0, 5)):
        d2 = ws[j] * diff(ws[k] * diff(log(dets), ws[k]), ws[j])
        lhs = d2.subs(sub)
        Hi = Hmat(n, W).inv()
        vj = Matrix(n + 1, 1, lambda a, _: LAM[j] ** a)
        vk = Matrix(n + 1, 1, lambda a, _: LAM[k] ** a)
        K = (vj.T * Hi * vk)[0, 0]
        rhs = ((leverage(n, W, j) if j == k else 0)
               - W[j] * W[k] * K ** 2)
        check("E1 Hessian n=%d, (j,k)=(%d,%d)" % (n, j, k), lhs - rhs)

# --- summary ----------------------------------------------------------------
bad = [r for r in results if not r[1]]
print("\n== summary: %d checks, %d exact zeros, %d FAILURES =="
      % (len(results), len(results) - len(bad), len(bad)))
for name, _, v in bad:
    print("   FAIL:", name, "->", v)
raise SystemExit(1 if bad else 0)
