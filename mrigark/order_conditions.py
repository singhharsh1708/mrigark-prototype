"""Classical RK order conditions and the MRI order-3 coupling condition (Thm 3.9,
derived and verified -- see REPORT.md 5.1).  Exact symbolic arithmetic via sympy."""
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
    r"""zeta_k = 1/((k+1)(k+2)), the average over tau in [0,1] of the running
    integral of tau^k.  Derivation:

        gamma_{i,j}(tau)    = sum_k g^k_{i,j} tau^k
        gammatilde_{i,j}(x) = int_0^x gamma_{i,j}(tau) dtau
                            = sum_k g^k_{i,j} x^(k+1)/(k+1)
        int_0^1 gammatilde_{i,j}(tau) dtau
                            = sum_k g^k_{i,j} / ((k+1)(k+2))
                            = sum_k zeta_k g^k_{i,j},   zeta_k = 1/((k+1)(k+2))

    This is the within-sub-interval contribution of the slow tendency to the
    fast-averaged coupling A^{f,s} in the order-3 condition below.
    """
    return sp.Rational(1, (k + 1) * (k + 2))


def coupling_condition_thm39(t):
    r"""Left-hand side of the order-3 coupling condition, which equals 1/6 for
    every MRI-GARK method of order >= 3.

        (dc)^T A_frak c  ==  1/6

        A_frak[i][j] = sum_{l<i} gammabar[l][j]          (cumulative induced A^s)
                       + sum_{k>=0} zeta_k * full_gamma(k)[i][j]   (within-interval)

    with i over 0..s-1 (length s, matching dc) and j over 0..s (length s+1,
    matching c).

    This is the GARK order-3 coupling condition  b^{f,T} A^{f,s} c^s = 1/6
    specialised to the infinitesimal (exact fast) limit:

    * dc plays the role of the fast weight vector b^f: in the exact-fast limit
      the fast quadrature over sub-interval i carries total weight Dc_i.
    * A_frak[i][j] is the fast-slow coupling A^{f,s} averaged over sub-interval i.
      The slow tendency f_slow(T_j, Y_j) reaches the fast solution by two routes:
      everything accumulated in PREVIOUS sub-intervals, Sum_{l<i} gammabar[l][j]
      (the cumulative induced-Butcher term, same relation as induced_slow()),
      plus the WITHIN-sub-interval running integral gammatilde_{i,j}(tau) whose
      tau-average is Sum_{k>=0} zeta_k g^k_{i,j}.

    History (see REPORT.md 5.1): the earlier version used gammabar directly (the
    row-difference form) instead of its cumulative sum, and started the zeta sum
    at k=1 instead of k=0.  Both were bugs; zeta_k itself was always correct.
    Only cumulative-base + k>=0 reproduces exactly 1/6 for ERK33a and ERK45a.
    """
    c = sp.Matrix(t.c)
    dc = sp.Matrix(t.dc)
    s = t.s
    gb = t.gammabar_full()                       # s x (s+1), row-difference form
    # cumulative induced-Butcher base: A^s_{i,j} = sum_{l<i} gammabar[l][j]
    Afrak = sp.zeros(s, s + 1)
    for i in range(s):
        for j in range(s + 1):
            Afrak[i, j] = sum((gb[l, j] for l in range(i)), sp.Integer(0))
    # within-sub-interval averaged coupling, k >= 0 (the k=0 / zeta_0=1/2 term
    # is the leading contribution, not optional)
    for k in range(t.nmat):
        Afrak = Afrak + zeta_k(k) * t.full_gamma(k)
    return (dc.T * (Afrak * c))[0]
