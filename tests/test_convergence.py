"""Fast convergence assertions (small N so pytest stays quick).  The full study
with plots lives in scripts/convergence.py."""
import numpy as np
import pytest

from mrigark.tableaux import ERK22a, ERK33a, ERK45a, IRK21a, ESDIRK34a
from mrigark.integrator import MRIGARKIntegrator
from mrigark.kpr import KPR


def _order(tb, inner, G, M, Ns, T=2.0, w=10.0):
    kpr = KPR(G=G, e=0.5, w=w)
    y0, yex = kpr.y_exact(0.0), kpr.y_exact(T)
    e = [np.max(np.abs(MRIGARKIntegrator(tb, kpr.f_slow, kpr.f_fast, inner=inner)
                       .integrate(0.0, y0, T, N, M) - yex)) for N in Ns]
    return np.log2(e[-2] / e[-1])


@pytest.mark.parametrize("tb,inner,G,M,expect", [
    (ERK22a, "exact", -2.0, 1, 2),
    (ERK33a, "exact", -2.0, 1, 3),
    (ERK45a, "exact", -2.0, 1, 4),
    (IRK21a, "exact", -100.0, 1, 2),
], ids=lambda x: getattr(x, "name", str(x)))
def test_setupA_order(tb, inner, G, M, expect):
    """Setup A (exact fast): observed order within 0.3 of claimed q."""
    o = _order(tb, inner, G, M, [64, 128])
    assert abs(o - expect) < 0.3, f"{tb.name}: order {o:.2f} != {expect}"


def test_setupB_matched_inner():
    """Setup B: ERK33a + rk3 inner, fixed M, gives order ~3."""
    o = _order(ERK33a, "rk3", -2.0, 16, [64, 128])
    assert abs(o - 3) < 0.3


def test_negative_control_euler_inner():
    """ERK33a (q=3) with forward-Euler inner collapses to order 1:
    proves the harness detects order loss."""
    o = _order(ERK33a, "euler", -2.0, 16, [64, 128])
    assert abs(o - 1) < 0.2


def test_esdirk34a_recovers_order3_nonstiff():
    """ESDIRK34a shows order 3 on a non-stiff slow problem (order reduction is
    a stiffness effect, not a tableau error)."""
    o = _order(ESDIRK34a, "exact", -1.0, 1, [128, 256])
    assert abs(o - 3) < 0.2
