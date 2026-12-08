"""Exact check (sympy) of the note added in v1.1 to Open Problem 7.2 of the Satz-I paper.

For a measure with atoms u_j at nodes lam_j, orthonormal polynomials p_i, Jacobi data (alpha_i, beta_i),
functions of the second kind q_i(z) = sum_j u_j p_i(lam_j) / (z - lam_j) and leverages l_{n,j} = u_j K_n(lam_j, lam_j):
  (a) sum_j l_{n,j} / (z - lam_j) = sum_{i<=n} p_i(z) q_i(z)
  (b)                             = sqrt(beta_{n+1}) [ p'_{n+1}(z) q_n(z) - p'_n(z) q_{n+1}(z) ]     (0 <= n <= N-2)
  (c) sqrt(beta_{n+1}) [ p_{n+1}(z) q_n(z) - p_n(z) q_{n+1}(z) ] = 1
checked for the measure nu (u_j = w_j) and for lam d nu (u_j = w_j lam_j), N = 5, three rational z.
  (d) the eigenvalues of J with first row and column removed are the zeros of sum_j w_j / (z - lam_j):
      s_0 * det(z - J^(1)) = sum_j w_j prod_{i != j} (z - lam_i)   as polynomials in z,
      so that sum_j pi_j / (mu_k - lam_j) = 0 (no gauge contribution in the canonical gauge).
Expected output: lines ending in True, then "ALL EXACT". Needs sympy only.
"""
import sympy as sp
x, z = sp.symbols('x z')
lam = [sp.Rational(1, 2), sp.Rational(3, 2), sp.Integer(3), sp.Rational(9, 2), sp.Integer(7)]
w = [sp.Rational(2, 3), sp.Rational(5, 4), sp.Rational(1, 3), sp.Integer(2), sp.Rational(7, 5)]
N = len(lam)

def data(u):
    I = lambda q: sum(ui*sp.sympify(q).subs(x, li) for ui, li in zip(u, lam))
    pm = [sp.Integer(1)]
    for j in range(1, N):
        q = x**j
        for i in range(j):
            q = q - I(x**j*pm[i])/I(pm[i]**2)*pm[i]
        pm.append(sp.expand(q))
    h = [I(p**2) for p in pm]
    alpha = [I(x*pm[i]**2)/h[i] for i in range(N)]
    beta = [None] + [h[i]/h[i-1] for i in range(1, N)]
    p = [pm[i]/sp.sqrt(h[i]) for i in range(N)]
    return p, alpha, beta

ok = True
for name, u in (("nu", w), ("lam d nu", [wi*li for wi, li in zip(w, lam)])):
    p, alpha, beta = data(u)
    q = lambda i, zz: sum(uj*p[i].subs(x, lj)/(zz - lj) for uj, lj in zip(u, lam))
    K = lambda n, t: sum(p[i].subs(x, t)**2 for i in range(n+1))
    for zz in (sp.Rational(5, 2), sp.Rational(-1, 3), sp.Integer(10)):
        for n in range(0, N-1):
            lhs = sum(u[j]*K(n, lam[j])/(zz - lam[j]) for j in range(N))
            mid = sum(p[i].subs(x, zz)*q(i, zz) for i in range(n+1))
            a = sp.sqrt(beta[n+1])
            rhs = a*(sp.diff(p[n+1], x).subs(x, zz)*q(n, zz) - sp.diff(p[n], x).subs(x, zz)*q(n+1, zz))
            wr = a*(p[n+1].subs(x, zz)*q(n, zz) - p[n].subs(x, zz)*q(n+1, zz))
            good = sp.simplify(lhs - mid) == 0 and sp.simplify(lhs - rhs) == 0 and sp.simplify(wr - 1) == 0
            ok = ok and good
            print("measure %s, z = %s, n = %d: (a), (b), (c) exact: %s" % (name, zz, n, good))

# (d) second spectrum = zeros of the Weyl function
p, alpha, beta = data(w)
P = [sp.Integer(1), z - alpha[1]]
for k in range(2, N):
    P.append(sp.expand((z - alpha[k])*P[k-1] - beta[k]*P[k-2]))
s0 = sum(w)
num = sum(w[j]*sp.prod([z - lam[i] for i in range(N) if i != j]) for j in range(N))
good = sp.expand(s0*P[N-1] - num) == 0
ok = ok and good
print("(d) s_0 det(z - J^(1)) = sum_j w_j prod_{i != j} (z - lam_i): %s" % good)
print("ALL EXACT" if ok else "MISMATCH")
