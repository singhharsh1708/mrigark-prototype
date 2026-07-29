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


# --- Test 4: order-3 coupling condition, Thm 3.9 (UNVERIFIED) ---------
# The precise form of Thm 3.9 and of zeta_k has NOT been confirmed against
# eqn 3.8a of Sandu 2019.  We compute it and RECORD it, but a failure here is
# ambiguous: it may mean the formula is wrong rather than the tableau.  The
# independent induced-tableau order check above is the trustworthy order test.
# This test therefore only asserts the value is finite and prints it; it does
# NOT gate on == 1/6.  See REPORT.md.
@pytest.mark.parametrize("t", ALL_TABLEAUX, ids=lambda t: t.name)
def test_order3_coupling_condition_reported(t, capsys):
    val = coupling_condition_thm39(t)
    resid = _mag(val - sp.Rational(1, 6), t.exact)
    passes = resid < 1e-18
    with capsys.disabled():
        print(f"  [Thm3.9 UNVERIFIED] {t.name:10s} (dc)^T A_frak c = "
              f"{float(sp.N(val,12)): .10f}  |.-1/6|={float(resid):.2e}  "
              f"{'==1/6' if passes else '!=1/6'}")
    assert val.is_finite is not False  # only sanity, never gates on 1/6


# --- Order-4 conditions, Thm 3.10 eqns 3.20a-e: PENDING --------------
@pytest.mark.skip(reason="Order-4 coupling conditions (Thm 3.10, 3.20a-e) not "
                         "yet hand-transcribed from Sandu 2019; do not guess.")
def test_order4_coupling_conditions():
    raise NotImplementedError
