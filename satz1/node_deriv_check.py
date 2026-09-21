#!/usr/bin/env python3
"""Zero-Trust auf die Knotenableitungs-Formeln der Main-Note (Zusatzbeitrag
des Reviewers, von Main exakt bestaetigt -- hier unabhaengig nachgerechnet).

  d/d lam_j log Delta_n  = 2 w_j vdot_j^T H_n^{-1} v_j
  d/d lam_j log Delta'_n = w_j v_j^T (H1_n)^{-1} v_j
                           + 2 w_j lam_j vdot_j^T (H1_n)^{-1} v_j

mit v_j = (1, lam_j, ..., lam_j^n), vdot_j = d v_j / d lam_j.
Exakt in Q, alle Knoten, beide Familien.
"""
from sympy import Rational, Matrix, symbols, simplify, diff, log

N = 4
W = [Rational(1,3), Rational(2,7), Rational(1,2), Rational(3,5)]
lamsym = symbols('l0:4', positive=True)
LAM = [Rational(1,5), Rational(1,2), Rational(4,3), Rational(5,2)]
SUB = {lamsym[i]: LAM[i] for i in range(N)}

def H(shift, n, lam):
    return Matrix(n+1, n+1, lambda a, b:
                  sum(W[j]*lam[j]**(a+b+shift) for j in range(N)))

ok = []
for n in (1, 2):
    for shift in (0, 1):
        Hs = H(shift, n, list(lamsym))
        d = Hs.det()
        Hn = H(shift, n, LAM)
        Hi = Hn.inv()
        for j in range(N):
            lhs = simplify(diff(log(d), lamsym[j]).subs(SUB))
            v  = Matrix(n+1, 1, lambda a, _: LAM[j]**a)
            vd = Matrix(n+1, 1, lambda a, _: a*LAM[j]**(a-1) if a > 0 else 0)
            if shift == 0:
                rhs = 2*W[j]*(vd.T*Hi*v)[0, 0]
            else:
                rhs = (W[j]*(v.T*Hi*v)[0, 0]
                       + 2*W[j]*LAM[j]*(vd.T*Hi*v)[0, 0])
            diff_ = simplify(lhs - rhs)
            ok.append(diff_ == 0)
            print(f"  [{'OK ' if diff_==0 else 'FAIL'}] n={n} shift={shift} j={j}: {diff_}")
print(f"\n== {sum(ok)}/{len(ok)} exakt null ==")
