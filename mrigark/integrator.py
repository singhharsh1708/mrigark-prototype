"""Reference MRI-GARK integrator (pure numpy/scipy).

Implements one macro-step of Sandu (2019) Def 2.1 for
    y' = f_slow(t, y) + f_fast(t, y).

For s slow stages, macro-step H, inner ratio M:

    Y_1 = y_n
    for i = 1..s:
        T_i  = t_n + c_i H
        v(0) = Y_i
        v'(theta) = Dc_i * f_fast(T_i + Dc_i theta, v)
                    + sum_j gamma_{i,j}(theta/H) f_slow(T_j, Y_j),   theta in [0,H]
        Y_{i+1} = v(H)
    y_{n+1} = Y_{s+1}

Scaling convention: we use Sandu's form with Dc_i MULTIPLYING f_fast (not the
SUNDIALS 1/Dc form).  gamma_{i,j} coefficients come straight from the tableau,
so no reconciliation factor is needed.  The degenerate-limit tests verify this.

Stage kinds (for the methods in this repo):
  * Dc_i != 0, gamma0_i == 0 : fast-integration stage, explicit slow forcing.
  * Dc_i == 0, gamma0_i != 0 : solve-decoupled DIRK stage in f_slow only.
  * Dc_i == 0, gamma0_i == 0 : plain explicit slow update.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import fsolve
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------
# inner explicit RK solvers (Butcher tableaux), order stated on each
# ---------------------------------------------------------------------
_INNER = {
    "euler": (np.array([[0.0]]), np.array([1.0]), np.array([0.0]), 1),
    "rk2":   (np.array([[0, 0], [1.0, 0]]), np.array([0.5, 0.5]),
              np.array([0.0, 1.0]), 2),                       # Heun
    "midpoint": (np.array([[0, 0], [0.5, 0]]), np.array([0.0, 1.0]),
                 np.array([0.0, 0.5]), 2),
    "rk3":   (np.array([[0, 0, 0], [0.5, 0, 0], [-1.0, 2.0, 0]]),
              np.array([1, 4, 1]) / 6.0, np.array([0.0, 0.5, 1.0]), 3),
    "rk4":   (np.array([[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0],
                        [0, 0, 1.0, 0]]),
              np.array([1, 2, 2, 1]) / 6.0, np.array([0.0, 0.5, 0.5, 1.0]), 4),
}

INNER_ORDER = {k: v[3] for k, v in _INNER.items()}


class MRIGARKIntegrator:
    def __init__(self, tableau, f_slow, f_fast, inner="rk4"):
        self.t = tableau
        self.f_slow = f_slow
        self.f_fast = f_fast
        self.inner = inner
        s = tableau.s
        # float views of the coefficients
        self.s = s
        self.dc = np.array([float(x) for x in tableau.dc])
        self.c = np.array([float(x) for x in tableau.c])          # length s+1
        self.gamma0 = np.array([float(x) for x in tableau.gamma0])
        self.Gamma = [np.array(g.tolist(), dtype=float) for g in tableau.Gamma]
        self.nmat = tableau.nmat
        # gammabar excluding endpoint: sum_k Gamma[k]/(k+1), shape s x s
        self.gammabar = sum(self.Gamma[k] / (k + 1) for k in range(self.nmat))

    # -- one macro-step ------------------------------------------------
    def step(self, tn, yn, H, M):
        s, c, dc, g0 = self.s, self.c, self.dc, self.gamma0
        Y = [None] * (s + 1)
        Y[0] = np.array(yn, dtype=float)
        Fs = [None] * (s + 1)          # frozen slow tendencies f_slow(T_j, Y_j)
        Fs[0] = self.f_slow(tn + c[0] * H, Y[0])

        for i in range(s):
            Ti = tn + c[i] * H
            Tnext = tn + c[i + 1] * H
            # slow forcing coefficient per power k:  Gk = sum_j Gamma[k][i,j] Fs[j]
            #   (only j = 0..i are known / used; upper triangle is zero)
            Gk = [sum(self.Gamma[k][i, j] * Fs[j] for j in range(i + 1))
                  for k in range(self.nmat)]

            if dc[i] != 0.0:
                assert g0[i] == 0.0, "solve-coupled stage not supported"
                Y[i + 1] = self._fast_solve(Ti, Y[i], H, M, dc[i], Gk)
            elif g0[i] != 0.0:
                Y[i + 1] = self._dirk_solve(i, Tnext, Y[i], H, Fs)
            else:
                # plain explicit slow update: integral of forcing over [0,H]
                gbar = sum(self.gammabar[i, j] * Fs[j] for j in range(i + 1))
                Y[i + 1] = Y[i] + H * gbar

            Fs[i + 1] = self.f_slow(Tnext, Y[i + 1])
        return Y[s]

    # -- fast-integration stage (explicit inner RK) --------------------
    def _forcing(self, theta, H, Gk):
        tau = theta / H
        out = np.zeros_like(Gk[0])
        p = 1.0
        for k in range(len(Gk)):
            out = out + p * Gk[k]
            p *= tau
        return out

    def _rhs_fast(self, theta, w, Ti, Dc, H, Gk):
        return Dc * self.f_fast(Ti + Dc * theta, w) + self._forcing(theta, H, Gk)

    def _fast_solve(self, Ti, y0, H, M, Dc, Gk):
        if self.inner == "exact":
            sol = solve_ivp(lambda th, w: self._rhs_fast(th, w, Ti, Dc, H, Gk),
                            (0.0, H), y0, rtol=1e-13, atol=1e-13, method="DOP853",
                            dense_output=False)
            return sol.y[:, -1]
        A, b, cc, _ = _INNER[self.inner]
        h = H / M
        w = np.array(y0, dtype=float)
        theta = 0.0
        nst = len(b)
        for _ in range(M):
            kstage = [None] * nst
            for si in range(nst):
                ws = w.copy()
                for sj in range(si):
                    ws = ws + h * A[si, sj] * kstage[sj]
                kstage[si] = self._rhs_fast(theta + cc[si] * h, ws, Ti, Dc, H, Gk)
            for si in range(nst):
                w = w + h * b[si] * kstage[si]
            theta += h
        return w

    # -- solve-decoupled DIRK stage (Dc=0) -----------------------------
    def _dirk_solve(self, i, Tnext, yi, H, Fs):
        gbar = sum(self.gammabar[i, j] * Fs[j] for j in range(i + 1))
        known = yi + H * gbar
        g0 = self.gamma0[i]

        def res(Ynew):
            return Ynew - known - H * g0 * self.f_slow(Tnext, Ynew)

        sol = fsolve(res, known, full_output=True, xtol=1e-13)
        return sol[0]

    # -- integrate over [t0, t1] with n macro-steps --------------------
    def integrate(self, t0, y0, t1, n, M):
        H = (t1 - t0) / n
        y = np.array(y0, dtype=float)
        t = t0
        for _ in range(n):
            y = self.step(t, y, H, M)
            t += H
        return y
