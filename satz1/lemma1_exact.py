"""
Exakte Verifikation (rationale Arithmetik, kein Rundungsfehler):

  (1) Lemma 0 liefert wirklich die S-Bruch-Koeffizienten von
      F(z) = sum_k s_k z^k = s_0 / (1 - z_1 z/(1 - z_2 z/(1 - ...)))
  (2) Die Zeta-Rekursionen
        m_r/m_{r-1} = zeta_{2r-1}/zeta_{2r}
        l_r/l_{r-1} = zeta_{2r}  /zeta_{2r+1}
      sind AEQUIVALENT zu den geschlossenen Formeln von Lemma 1.
  (3) Randfall r=1 braucht keine Sonderbehandlung (Delta_{-1}=Delta'_{-1}=1).
"""
from sympy import Rational, Matrix, simplify, nsimplify, symbols, series, O, cancel
import random

random.seed(7)

N = 7  # Knotenzahl
lam = [Rational(random.randint(1, 40), random.randint(1, 9)) for _ in range(N)]
lam = sorted(set(lam))
N = len(lam)
w = [Rational(random.randint(1, 30), random.randint(1, 7)) for _ in range(N)]

print("Knoten :", lam)
print("Gewichte:", w)
print()

KMAX = 4 * N + 4
s = [sum(w[j] * lam[j] ** k for j in range(N)) for k in range(KMAX)]


def hankel(n, shift):
    """Delta_n (shift=0) bzw. Delta'_n (shift=1); Delta_{-1}=1."""
    if n < 0:
        return Rational(1)
    return Matrix(n + 1, n + 1, lambda i, j: s[i + j + shift]).det()


D = {n: hankel(n, 0) for n in range(-2, N + 1)}
Dp = {n: hankel(n, 1) for n in range(-2, N + 1)}


# ---------- Lemma 0 ----------
def zeta(k):
    if k % 2 == 1:
        n = (k - 1) // 2
        return D[n - 1] * Dp[n] / (D[n] * Dp[n - 1])
    n = k // 2
    return D[n] * Dp[n - 2] / (D[n - 1] * Dp[n - 1])


# ---------- (1) S-Bruch-Check ----------
z = symbols('z')
M = 2 * N                      # Tiefe des Kettenbruchs
cf = Rational(1)
for k in range(M, 0, -1):
    cf = 1 / (1 - zeta(k) * z * cf)
F_cf = s[0] * cf
target = sum(s[k] * z ** k for k in range(M + 1))
diff = (F_cf.series(z, 0, M + 1).removeO() - target).expand()
print("(1) S-Bruch reproduziert die Momente bis z^%d :  Differenz = %s" % (M, diff))
print()


# ---------- (2) Zeta-Rekursion  <->  geschlossene Formel ----------
print("(2) Rekursion vs. geschlossene Formel (exakt, Nenner ausgekuerzt):")
m_ratio = Rational(1)   # m_r / m_0
l_ratio = Rational(1)   # l_r / l_0
ok = True
for r in range(1, N):
    m_ratio *= zeta(2 * r - 1) / zeta(2 * r)
    l_ratio *= zeta(2 * r) / zeta(2 * r + 1)

    M_closed = D[0] * Dp[r - 1] ** 2 / (D[r - 1] * D[r])
    L_closed = D[r] ** 2 * Dp[0] / (D[0] ** 2 * Dp[r - 1] * Dp[r])

    dm = cancel(m_ratio - M_closed)
    dl = cancel(l_ratio - L_closed)
    ok &= (dm == 0) and (dl == 0)
    print("   r=%d :  m-Differenz = %s   l-Differenz = %s" % (r, dm, dl))
print()
print("Alle Identitaeten exakt erfuellt:", ok)


# ---------- (3) Randfall r=1 ----------
print()
print("(3) Randfall r=1 aus der allgemeinen Formel:")
print("    zeta_1/zeta_2      =", cancel(zeta(1) / zeta(2)))
print("    Dp[0]^2/D[1]       =", cancel(Dp[0] ** 2 / D[1]))
print("    identisch          :", cancel(zeta(1) / zeta(2) - Dp[0] ** 2 / D[1]) == 0)
