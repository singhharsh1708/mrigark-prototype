"""Classical RK order conditions and the (unverified) MRI order-3 coupling
condition.  Exact symbolic arithmetic via sympy."""
import sympy as sp


def rk_order_residuals(A, b, c, order):
    """Residuals of the classical Runge-Kutta order conditions on (A,b,c),
    up to `order` (<=4).  Each residual is 0 iff the condition holds.

    A: n x n sympy Matrix, b: n-vector, c: n-vector.  Conditions are the
    elementary-weight equations for rooted trees through order 4.
    """
    n = len(b)
    b = list(b)
    c = list(c)
    Ac = [sum(A[i, j] * c[j] for j in range(n)) for i in range(n)]
    Ac2 = [sum(A[i, j] * c[j] ** 2 for j in range(n)) for i in range(n)]
    AAc = [sum(A[i, j] * Ac[j] for j in range(n)) for i in range(n)]
    S = lambda v: sum(v)
    r = {}
    r["1 [.]        sum b = 1"] = S(b) - 1
    if order >= 2:
        r["2 [.c]      b.c = 1/2"] = S([b[i] * c[i] for i in range(n)]) - sp.Rational(1, 2)
    if order >= 3:
        r["3 [.c^2]    b.c^2 = 1/3"] = S([b[i] * c[i] ** 2 for i in range(n)]) - sp.Rational(1, 3)
        r["3 [.Ac]     b.Ac = 1/6"] = S([b[i] * Ac[i] for i in range(n)]) - sp.Rational(1, 6)
    if order >= 4:
        r["4 [.c^3]    b.c^3 = 1/4"] = S([b[i] * c[i] ** 3 for i in range(n)]) - sp.Rational(1, 4)
        r["4 [.cAc]    b.(c*Ac) = 1/8"] = S([b[i] * c[i] * Ac[i] for i in range(n)]) - sp.Rational(1, 8)
        r["4 [.Ac2]    b.Ac2 = 1/12"] = S([b[i] * Ac2[i] for i in range(n)]) - sp.Rational(1, 12)
        r["4 [.AAc]    b.AAc = 1/24"] = S([b[i] * AAc[i] for i in range(n)]) - sp.Rational(1, 24)
    return r


def zeta_k(k):
    """zeta_k = 1/((k+1)(k+2)) = int_0^1 tau^k (1-tau) dtau.

    WARNING: this closed form is the one that a quadrature argument suggests,
    but it has NOT been verified against eqn 3.8a of Sandu (2019).  Treat any
    result that depends on it as provisional.
    """
    return sp.Rational(1, (k + 1) * (k + 2))


def coupling_condition_thm39(t):
    """Left-hand side of the (provisional) order-3 coupling condition
    (dc)^T A_frak c, which Thm 3.9 asserts equals 1/6, with
    A_frak = Gammabar + sum_{k>=1} zeta_k * Gamma_full(k).

    Returns the scalar value (compare against 1/6 by the caller).  Because
    zeta_k and the exact assembly are unverified, a mismatch is not proof the
    tableau is wrong -- see REPORT.md.
    """
    c = sp.Matrix(t.c)
    dc = sp.Matrix(t.dc)
    Afrak = t.gammabar_full()
    for k in range(1, t.nmat):
        Afrak = Afrak + zeta_k(k) * t.full_gamma(k)
    return (dc.T * (Afrak * c))[0]
