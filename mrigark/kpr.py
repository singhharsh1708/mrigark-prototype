"""Multirate Kvaerno-Prothero-Robinson (KPR) test problem.

Transcribed from SUNDIALS examples/arkode/C_serial/ark_kpr_mri.c.

    [u]'   [ G  e ] [(-1+u^2-r(t))/(2u)]   [   r'(t)/(2u)          ]
    [v]  = [ e -1 ] [(-2+v^2-s(t))/(2v)] + [ s'(t)/(2*sqrt(2+s(t)))]

    r(t) = 0.5 cos(t),  s(t) = cos(w t)
    exact:  u(t) = sqrt(1+r(t)),  v(t) = sqrt(2+s(t))

Split used by ARKODE (and here):
    f_slow acts only on u (row 0):  [G*tmp1 + e*tmp2 + rdot/(2u),  0]
    f_fast acts only on v (row 1):  [0,  e*tmp1 - tmp2 + sdot/(2*vtrue(t))]
with tmp1=(-1+u^2-r)/(2u), tmp2=(-2+v^2-s)/(2v).
Note the fast forcing uses the EXACT vtrue(t), exactly as ark_kpr_mri.c does.
"""
import numpy as np


class KPR:
    def __init__(self, G=-100.0, e=0.5, w=100.0):
        self.G, self.e, self.w = G, e, w

    # analytic drivers
    def r(self, t):    return 0.5 * np.cos(t)
    def rdot(self, t): return -0.5 * np.sin(t)
    def s(self, t):    return np.cos(self.w * t)
    def sdot(self, t): return -self.w * np.sin(self.w * t)
    def utrue(self, t): return np.sqrt(1.0 + self.r(t))
    def vtrue(self, t): return np.sqrt(2.0 + self.s(t))

    def y_exact(self, t):
        return np.array([self.utrue(t), self.vtrue(t)])

    def _tmps(self, t, y):
        u, v = y
        tmp1 = (-1.0 + u * u - self.r(t)) / (2.0 * u)
        tmp2 = (-2.0 + v * v - self.s(t)) / (2.0 * v)
        return u, v, tmp1, tmp2

    def f_slow(self, t, y):
        u, v, tmp1, tmp2 = self._tmps(t, y)
        return np.array([self.G * tmp1 + self.e * tmp2 + self.rdot(t) / (2.0 * u),
                         0.0])

    def f_fast(self, t, y):
        u, v, tmp1, tmp2 = self._tmps(t, y)
        return np.array([0.0,
                         self.e * tmp1 - tmp2 + self.sdot(t) / (2.0 * self.vtrue(t))])

    def f_full(self, t, y):
        return self.f_slow(t, y) + self.f_fast(t, y)
