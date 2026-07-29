"""Degenerate-limit and analytic-solution tests for the MRI-GARK integrator.
These catch scaling and time-shift errors before any convergence study."""
import numpy as np
from scipy.integrate import solve_ivp
import pytest

from mrigark.tableaux import ALL_TABLEAUX
from mrigark.integrator import MRIGARKIntegrator
from mrigark.rk_reference import rk_step
from mrigark.kpr import KPR

ZERO = lambda t, y: np.zeros_like(np.asarray(y, dtype=float))


def test_kpr_exact_satisfies_ode():
    """The analytic KPR solution satisfies y' = f_slow + f_fast."""
    kpr = KPR()
    for t in (0.3, 1.7, 3.1):
        y = kpr.y_exact(t)
        h = 1e-7
        dnum = (kpr.y_exact(t + h) - kpr.y_exact(t - h)) / (2 * h)
        assert np.max(np.abs(dnum - kpr.f_full(t, y))) < 1e-4  # FD-limited


@pytest.mark.parametrize("t", ALL_TABLEAUX, ids=lambda t: t.name)
def test_degenerate_ffast_zero(t):
    """f_fast == 0  =>  MRI step reproduces the induced slow RK method."""
    kpr = KPR()
    tn, H, y0 = 0.4, 0.05, KPR().y_exact(0.4)
    mri = MRIGARKIntegrator(t, kpr.f_slow, ZERO, inner="exact")
    y_mri = mri.step(tn, y0, H, 4)
    A, b, c = t.induced_slow()
    y_rk = rk_step(A, b, c, kpr.f_slow, tn, y0, H)
    assert np.max(np.abs(y_mri - y_rk)) < 1e-11


@pytest.mark.parametrize("t", ALL_TABLEAUX, ids=lambda t: t.name)
def test_degenerate_fslow_zero(t):
    """f_slow == 0  =>  MRI step reproduces the fast-only ODE over the macro-step."""
    kpr = KPR()
    tn, H, y0 = 0.4, 0.05, KPR().y_exact(0.4)
    mri = MRIGARKIntegrator(t, ZERO, kpr.f_fast, inner="exact")
    y_mri = mri.step(tn, y0, H, 4)
    sol = solve_ivp(kpr.f_fast, (tn, tn + H), y0, rtol=1e-13, atol=1e-13,
                    method="DOP853")
    assert np.max(np.abs(y_mri - sol.y[:, -1])) < 1e-10
