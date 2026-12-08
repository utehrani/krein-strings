"""Exact check (sympy) of the note added in v1.1 to Open Problem 7.1 of the Satz-I paper.

With K_n(x, y) = v(x)^T H_n^{-1} v(y), k_n(x) = K_n(x, x), eta_k = log w_k:
  d/d lam_j              log D_n  = w_j k_n'(lam_j)
  d2/d lam_k d lam_j     log D_n  = delta_jk w_j k_n''(lam_j) - w_j w_k d_x d_y [K_n(x, y)^2]  at (lam_j, lam_k)
  d2/d eta_k d lam_j     log D_n  = delta_jk w_j k_n'(lam_j)  - w_j w_k d_x     [K_n(x, y)^2]  at (lam_j, lam_k)
and for the shifted family D'_n (measure lam d nu, kernel K'_n) the same with
  profile kappa_n(x) = x K'_n(x, x)   and   x y K'_n(x, y)^2   in place of   K_n(x, y)^2.
Derivatives in x, y act on the kernel arguments with the moment matrix held fixed.
Checked against direct differentiation of the determinant: 4 nodes, rational data, matrix sizes 2 and 3.
Expected output: four lines ending in True, then "ALL EXACT". Needs sympy only.
"""
import sympy as sp
N = 4
lam = sp.symbols('l1:%d' % (N+1)); w = sp.symbols('w1:%d' % (N+1), positive=True)
x, y = sp.symbols('x y')
vals = {lam[0]: sp.Rational(1, 2), lam[1]: sp.Rational(7, 5), lam[2]: 3, lam[3]: sp.Rational(11, 2),
        w[0]: sp.Rational(2, 3), w[1]: 1, w[2]: sp.Rational(5, 4), w[3]: sp.Rational(1, 3)}
ok = True
for shift in (0, 1):
    for size in (2, 3):
        s = lambda k: sum(w[i]*lam[i]**(k+shift) for i in range(N))
        H = sp.Matrix(size, size, lambda i, j: s(i+j))
        logD = sp.log(H.det())
        Hi = H.subs(vals).inv()
        vx = sp.Matrix([x**i for i in range(size)]); vy = sp.Matrix([y**i for i in range(size)])
        K = (vx.T*Hi*vy)[0, 0]
        if shift == 0:
            prof = K.subs(y, x); K2 = K**2
        else:
            prof = x*K.subs(y, x); K2 = x*y*K**2
        for j in range(N):
            lj, wj = vals[lam[j]], vals[w[j]]
            d1 = sp.diff(logD, lam[j]).subs(vals)
            f1 = wj*sp.diff(prof, x).subs(x, lj)
            ok = ok and sp.simplify(d1 - f1) == 0
            for k in range(N):
                lk, wk = vals[lam[k]], vals[w[k]]
                d2 = sp.diff(logD, lam[j], lam[k]).subs(vals)
                f2 = -wj*wk*sp.diff(K2, x, y).subs({x: lj, y: lk}) + (wj*sp.diff(prof, x, 2).subs(x, lj) if j == k else 0)
                ok = ok and sp.simplify(d2 - f2) == 0
                dm = (w[k]*sp.diff(logD, lam[j], w[k])).subs(vals)           # d/d eta_k = w_k d/d w_k
                fm = -wj*wk*sp.diff(K2, x).subs({x: lj, y: lk}) + (wj*sp.diff(prof, x).subs(x, lj) if j == k else 0)
                ok = ok and sp.simplify(dm - fm) == 0
        print("family %s, size %d: first, second and mixed node derivatives exact: %s" % ("D" if shift == 0 else "D'", size, ok))
print("ALL EXACT" if ok else "MISMATCH")
