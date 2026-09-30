#!/usr/bin/env python3
"""toda_cfrac_check.py -- Main-Pruefung R109 der Review-Identitaeten (Zyklus 4, PART C2 U1), exakt in Q.
Behauptung (fuer jedes endliche positive Mass, Zeitkonvention w_j(tau) ~ w_j(0) e^{tau lambda_j}, 1 <= e <= N-1):
  d/dtau L^m_e = sum_j (g_e)_j lambda_j          = c_1 + c_{2e} - c_{2e+1}
  d/dtau L^l_e = sum_j (grad L^l_e)_j lambda_j   = c_2 - c_1 + c_{2e+1} - c_{2e+2}
mit S-Bruch-Koeffizienten alpha_0 = c_1, alpha_r = c_{2r} + c_{2r+1}, beta_r = c_{2r-1} c_{2r}, c_0 = c_{2N} = 0.
Unabhaengige Seiten: LINKS Leverages aus Gram-Inversen (exakt); RECHTS Jacobi-Daten aus dem diskreten
Stieltjes-Prozess mit MONISCHEN Polynomen (exakt rational), daraus c_k rekursiv.
Zusatz (Main): Saitenlesart c_{2r} = 1/(m_r l_{r-1}), c_{2r+1} = 1/(m_r l_r) aus Gl. (1) (kanonische Gauge, exakt),
also d/dtau log(m_e/m_0) = 1/(m_0 l_0) + (1/m_e)(1/l_{e-1} - 1/l_e).
Negativprobe: Vorzeichen c_{2e} <-> c_{2e+1} vertauscht -> muss FAIL.
R113: Saitenlesart jetzt fuer r = 1..N-1 (gerade) und r = 0..N-1 (ungerade) geprueft; unbenutzte Variable entfernt (Sprint K4).
"""
from fractions import Fraction as F
from sympy import Matrix, Rational
N=6; lam=[F(j+1,7) for j in range(N)]
WSETS={"generisch":[F(3,5),F(7,4),F(2,9),F(5,3),F(1,2),F(4,7)],"blockkonstant":[F(2,5)]*3+[F(7,3)]*3}
def leverages(w,n):
    V=Matrix([[Rational(lam[j].numerator,lam[j].denominator)**i for i in range(n+1)] for j in range(N)])
    W=Matrix.diag(*[Rational(x.numerator,x.denominator) for x in w]); K=V*(V.T*W*V).inv()*V.T
    return [F(str(Rational(w[j].numerator,w[j].denominator)*K[j,j])) for j in range(N)]
def jacobi(w):
    ip=lambda p,q: sum(w[j]*p(lam[j])*q(lam[j]) for j in range(N))
    polys=[[F(1)]]; al=[]; be=[sum(w)]
    ev=lambda c,x: sum(ci*x**i for i,ci in enumerate(c))
    prev=None
    for r in range(N):
        p=polys[r]; nr=ip(lambda x:ev(p,x),lambda x:ev(p,x))
        a=ip(lambda x:x*ev(p,x),lambda x:ev(p,x))/nr; al.append(a)
        if r>0: be.append(nr/ip(lambda x:ev(polys[r-1],x),lambda x:ev(polys[r-1],x)))
        if r==N-1: break
        nxt=[F(0)]+p                                            # x p
        nxt=[nxt[i]-a*(p[i] if i<len(p) else 0) for i in range(len(nxt))]
        if r>0:
            q=polys[r-1]; nxt=[nxt[i]-be[r]*(q[i] if i<len(q) else 0) for i in range(len(nxt))]
        polys.append(nxt)
    return al,be
fails=0; worst=F(0)
for name,w in WSETS.items():
    al,be=jacobi(w)
    c=[F(0)]*(2*N+1); c[1]=al[0]
    for r in range(1,N):
        c[2*r]=be[r]/c[2*r-1]; c[2*r+1]=al[r]-c[2*r]
    c[2*N]=F(0) if 2*N<len(c) else F(0)
    wl=[w[j]*lam[j] for j in range(N)]
    L0={n:leverages(w,n) for n in range(N)}; L1={n:leverages(wl,n) for n in range(N)}
    # kanonische Saite aus (1): m_0 = 1/s_0, alpha_0 = 1/(l_0 m_0), beta_r = 1/(l_{r-1}^2 m_{r-1} m_r), alpha_r m_r = 1/l_{r-1} + 1/l_r
    m=[1/sum(w)]; l=[1/(al[0]*m[0])]
    for r in range(1,N):
        m.append(1/(l[r-1]**2*m[r-1]*be[r])); l.append(1/(al[r]*m[r]-1/l[r-1]))
    for e in range(1,N):
        ge=[L0[0][j]-L0[e-1][j]-L0[e][j]+2*L1[e-1][j] for j in range(N)]
        gl=[-2*L0[0][j]+2*L0[e][j]+L1[0][j]-L1[e-1][j]-L1[e][j] for j in range(N)]
        lhs_m=sum(ge[j]*lam[j] for j in range(N)); lhs_l=sum(gl[j]*lam[j] for j in range(N))
        rhs_m=c[1]+c[2*e]-c[2*e+1]; rhs_l=c[2]-c[1]+c[2*e+1]-c[2*e+2]
        worst=max(worst,abs(lhs_m-rhs_m),abs(lhs_l-rhs_l))
        fails+=(lhs_m!=rhs_m)+(lhs_l!=rhs_l)
    lesart=all(c[2*r]==1/(m[r]*l[r-1]) for r in range(1,N)) and all(c[2*r+1]==1/(m[r]*l[r]) for r in range(0,N))   # R113: volle Bereiche (Sprint K4)
    probe=sum((sum((L0[0][j]-L0[e-1][j]-L0[e][j]+2*L1[e-1][j])*lam[j] for j in range(N)))!=(c[1]+c[2*e+1]-c[2*e]) for e in range(1,N))
    print(f"  {name:14s}: Identitaeten e=1..{N-1}: {'PASS' if fails==0 else 'FAIL'} (max|diff| = {worst}) | "
          f"Saitenlesart c_2r = 1/(m_r l_(r-1)), c_2r+1 = 1/(m_r l_r): {'PASS' if lesart else 'FAIL'} | "
          f"Negativprobe (Tausch) FAIL in {probe}/{N-1}")
