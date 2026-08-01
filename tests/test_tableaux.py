"""Symbolic (PDE-free) verification of the MRI-GARK coupling tableaux.

All tests here run on exact rationals (or 34-digit floats for ESDIRK34a) in
milliseconds.  They are ordered cheapest-catches-most-bugs first.
"""
import sympy as sp
import pytest

from mrigark.tableaux import ALL_TABLEAUX
from mrigark.order_conditions import (
    rk_order_residuals, coupling_condition_thm39, zeta_k,
)

TOL = 1e-24  # residual magnitude treated as zero (float methods sit ~1e-30)


def _mag(x, exact):
    x = sp.nsimplify(x) if exact else x
    return abs(complex(sp.N(x, 30)))


# --- Test 1: internal consistency, Sandu Thm 3.4 ---------------------
@pytest.mark.parametrize("t", ALL_TABLEAUX, ids=lambda t: t.name)
def test_internal_consistency(t):
    """Gamma[0]@ones == dc ; Gamma[k]@ones == 0 for k>=1 (full coupling)."""
    s = t.s
    ones = sp.ones(s + 1, 1)
    for k in range(t.nmat):
        rowsum = t.full_gamma(k) * ones
        target = sp.Matrix(t.dc) if k == 0 else sp.zeros(s, 1)
        for r in (rowsum - target):
            assert _mag(r, t.exact) < TOL, f"{t.name}: internal consistency k={k}"


# --- Test 3: abscissae consistency -----------------------------------
@pytest.mark.parametrize("t", ALL_TABLEAUX, ids=lambda t: t.name)
def test_abscissae(t):
    """dc = diff(c) ; c[0]=0 ; sum(dc)=1 ; c[s]=1."""
    c = t.c
    assert _mag(c[0], t.exact) < TOL
    assert _mag(c[-1] - 1, t.exact) < TOL
    assert _mag(sum(t.dc) - 1, t.exact) < TOL
    for i in range(t.s):
        assert _mag((c[i + 1] - c[i]) - t.dc[i], t.exact) < TOL


# --- Test 2: induced slow Butcher tableau order conditions -----------
@pytest.mark.parametrize("t", ALL_TABLEAUX, ids=lambda t: t.name)
def test_induced_slow_order(t):
    """Setting f_fast=0 collapses MRI to an RK method on the slow part;
    that RK method must satisfy the classical order conditions up to q."""
    A, b, c = t.induced_slow()
    resid = rk_order_residuals(A, b, c, t.q)
    for name, r in resid.items():
        assert _mag(r, t.exact) < TOL, f"{t.name}: induced order cond {name} = {sp.N(r,6)}"


# --- Test 4: order-3 coupling condition, Thm 3.9 ---------------------
# Derived (not transcribed): cumulative induced-Butcher base + within-interval
# average with zeta_k = 1/((k+1)(k+2)), k>=0.  Every method of order >= 3
# satisfies (dc)^T A_frak c == 1/6; order-2 methods must NOT (else the test has
# no discriminating power).  ESDIRK34a uses a looser tol because its tableau is
# stored as float, not rational.
@pytest.mark.parametrize("t", ALL_TABLEAUX, ids=lambda t: t.name)
def test_order3_coupling_condition(t):
    val = coupling_condition_thm39(t)
    resid = _mag(val - sp.Rational(1, 6), t.exact)
    tol = 1e-13 if not t.exact else 1e-14
    if t.q >= 3:
        assert resid < tol, f"{t.name} (q={t.q}) should satisfy order-3 cond, |.-1/6|={resid:.2e}"
    else:
        assert resid > 1e-3, f"{t.name} (q={t.q}) must NOT satisfy order-3 cond, |.-1/6|={resid:.2e}"


def test_order3_coupling_condition_exact_sixth():
    """ERK33a and ERK45a return exactly Fraction(1,6) under rational arithmetic
    (not a float approximation)."""
    from mrigark.tableaux import ERK33a, ERK45a
    for t in (ERK33a, ERK45a):
        val = coupling_condition_thm39(t)
        assert sp.simplify(val - sp.Rational(1, 6)) == 0, f"{t.name} not exactly 1/6"


def test_order3_coupling_condition_negative_control():
    """Perturbing a coupling entry by 1e-3 (with the row sum repaired so internal
    consistency still holds) must break the order-3 condition -- proving the test
    discriminates rather than being trivially satisfied by structure."""
    import copy
    from mrigark.tableaux import ERK33a
    # perturb G[0][1][0] by +1/1000, subtract from G[0][1][1] to keep row sum
    pert = copy.deepcopy(ERK33a)
    d = sp.Rational(1, 1000)
    pert.Gamma[0][1, 0] += d
    pert.Gamma[0][1, 1] -= d          # preserve row sum => internal consistency
    # internal consistency still holds
    rs = pert.full_gamma(0) * sp.ones(pert.s + 1, 1)
    assert all(abs(sp.N(rs[i] - pert.dc[i])) < 1e-20 for i in range(pert.s))
    # but the order-3 condition is now broken
    val = coupling_condition_thm39(pert)
    assert sp.simplify(val - sp.Rational(1, 6)) != 0
    assert abs(float(sp.N(val - sp.Rational(1, 6)))) > 1e-5


# --- Embedding tests ------------------------------------------------
# Two checks on every stored embedding.  Row-sum (internal consistency) is
# necessary but NOT sufficient: restoring the ESDIRK34a endpoint made its row sum
# correct while the embedded method was still only order 1.  The order-condition
# test below is the real guard, and would have caught that directly.
_EMB = [t for t in ALL_TABLEAUX if t.Gamma_emb]


@pytest.mark.parametrize("t", _EMB, ids=lambda t: t.name)
def test_embedding_internal_consistency(t):
    """Necessary condition: embedding row sum + gamma0_emb == last dc; higher
    powers sum to 0."""
    tol = 1e-13 if not t.exact else TOL
    g0e = t.gamma0_emb if t.gamma0_emb is not None else sp.Integer(0)
    for k, row in enumerate(t.Gamma_emb):
        if row is None:
            continue
        S = sum(row) + (g0e if k == 0 else sp.Integer(0))
        target = t.dc[-1] if k == 0 else sp.Integer(0)
        assert _mag(S - target, t.exact) < tol, \
            f"{t.name}: embedding power {k} row sum {sp.N(S,6)} != {sp.N(target,6)}"


@pytest.mark.parametrize("t", _EMB, ids=lambda t: t.name)
def test_embedding_order_conditions(t):
    """The embedded induced tableau must satisfy the classical RK order conditions
    up to its declared embedded order p (and, as a control, fail at p+1)."""
    A, bhat, c = t.embedded_induced()
    tol = 1e-13 if not t.exact else TOL
    ok = rk_order_residuals(A, bhat, c, t.p)
    for name, r in ok.items():
        assert _mag(r, t.exact) < tol, \
            f"{t.name}: embedded method fails order-{t.p} condition {name} = {sp.N(r,6)}"
    # control: it should NOT be order p+1 (an embedding equal to the main method
    # would be useless for error estimation)
    higher = rk_order_residuals(A, bhat, c, t.p + 1)
    assert any(_mag(r, t.exact) > tol for r in higher.values()), \
        f"{t.name}: embedded method is order >= p+1, not a genuine lower-order pair"


# --- Order-4 conditions, Thm 3.10 eqns 3.20a-e: PENDING --------------
@pytest.mark.skip(reason="Order-4 coupling conditions (Thm 3.10, 3.20a-e) not "
                         "yet hand-transcribed from Sandu 2019; do not guess.")
def test_order4_coupling_conditions():
    raise NotImplementedError
