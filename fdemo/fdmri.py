"""Prototype Firedrake MRI-GARK driver.

This is NOT a merged Irksome feature.  It orchestrates the MRI-GARK stage loop in
Python, using the verified coupling tableaux from `mrigark`, on top of Firedrake
form assembly.  It exists to demonstrate feasibility and to measure the cost
argument (implicit-solve reduction, mass-matrix penalty), not to be an interface.

Problem form:   M u' = R_slow(t,u) + R_fast(t,u)
where R_slow, R_fast are weak residual forms (RHS), M the mass matrix.  The
tendency k = M^{-1} R is obtained with a lumped or consistent mass solve.

Stage kinds (keyed on the tableau, exactly as the numpy reference integrator):
  * dc_i != 0, gamma0_i == 0 : fast-integration stage (explicit inner RK on the
    fast tendency + a polynomial forcing built from frozen slow tendencies).
  * dc_i == 0, gamma0_i != 0 : solve-decoupled DIRK stage in the slow operator.
  * dc_i == 0, gamma0_i == 0 : explicit slow update.

Solve counting: self.n_implicit_solves, self.n_nonlinear_its, self.n_linear_its,
self.n_mass_solves, self.n_fast_assembles.
"""
import numpy as np
from firedrake import (Function, TestFunction, TrialFunction, Constant, dx,
                       inner, assemble, LinearSolver, NonlinearVariationalProblem,
                       NonlinearVariationalSolver, replace)


# inner explicit RK tableaux (same as the numpy reference)
_INNER = {
    "euler": (np.array([[0.0]]), np.array([1.0]), np.array([0.0]), 1),
    "rk2":   (np.array([[0, 0], [1.0, 0]]), np.array([0.5, 0.5]), np.array([0.0, 1.0]), 2),
    "rk3":   (np.array([[0, 0, 0], [0.5, 0, 0], [-1.0, 2.0, 0]]),
              np.array([1, 4, 1]) / 6.0, np.array([0.0, 0.5, 1.0]), 3),
    "rk4":   (np.array([[0, 0, 0, 0], [0.5, 0, 0, 0], [0, 0.5, 0, 0], [0, 0, 1.0, 0]]),
              np.array([1, 2, 2, 1]) / 6.0, np.array([0.0, 0.5, 0.5, 1.0]), 4),
}


class FiredrakeMRI:
    def __init__(self, V, tableau, slow_form, fast_form, t, inner_rk="rk3",
                 mass="lumped", bcs=None, slow_solver_params=None):
        """slow_form(t, u, w) and fast_form(t, u, w) return UFL RHS forms.
        `t` is a Constant the forms read for time-dependence."""
        self.V = V
        self.tb = tableau
        self.slow_form = slow_form
        self.fast_form = fast_form
        self.t = t
        self.inner = inner_rk
        self.mass = mass
        self.bcs = bcs or []
        self.w = TestFunction(V)

        s = tableau.s
        self.s = s
        self.dc = np.array([float(x) for x in tableau.dc])
        self.c = np.array([float(x) for x in tableau.c])
        self.gamma0 = np.array([float(x) for x in tableau.gamma0])
        self.Gamma = [np.array(g.tolist(), dtype=float) for g in tableau.Gamma]
        self.nmat = tableau.nmat
        self.gammabar = sum(self.Gamma[k] / (k + 1) for k in range(self.nmat))

        # mass matrix / lumped diagonal
        u_tr = TrialFunction(V)
        self._mass_ufl = inner(u_tr, self.w) * dx
        if mass == "consistent":
            self._mass_solver = LinearSolver(assemble(self._mass_ufl),
                                             solver_parameters={"ksp_type": "cg",
                                                                "pc_type": "jacobi",
                                                                "ksp_rtol": 1e-12})
        else:  # lumped
            one = Function(V).assign(1.0)
            self._lump = assemble(inner(one, self.w) * dx)

        # scratch functions
        self.Y = [Function(V) for _ in range(s + 1)]
        self.ks = [Function(V) for _ in range(s + 1)]     # frozen slow tendencies
        self._tmp = Function(V)
        self.slow_params = slow_solver_params or {
            "snes_type": "newtonls", "ksp_type": "preonly", "pc_type": "lu",
            "snes_rtol": 1e-10, "snes_atol": 1e-12,
        }
        self._reset_counts()
        self._dirk_solver_cache = {}

    def _reset_counts(self):
        self.n_implicit_solves = 0
        self.n_nonlinear_its = 0
        self.n_linear_its = 0
        self.n_mass_solves = 0
        self.n_fast_assembles = 0

    # -- tendency k = M^{-1} R ----------------------------------------
    def _tendency(self, form, out):
        rhs = assemble(form)
        if self.mass == "consistent":
            self._mass_solver.solve(out, rhs)
            self.n_mass_solves += 1
        else:
            with out.dat.vec as ov, rhs.dat.vec_ro as rv, self._lump.dat.vec_ro as lv:
                ov.pointwiseDivide(rv, lv)
        return out

    def _slow_tendency(self, tval, u, out):
        self.t.assign(tval)
        return self._tendency(self.slow_form(self.t, u, self.w), out)

    def _fast_tendency(self, tval, u, out):
        self.t.assign(tval)
        self.n_fast_assembles += 1
        return self._tendency(self.fast_form(self.t, u, self.w), out)

    # -- one macro-step ------------------------------------------------
    def step(self, tn, un, H, M):
        s, c, dc, g0 = self.s, self.c, self.dc, self.gamma0
        self.Y[0].assign(un)
        self._slow_tendency(tn + c[0] * H, self.Y[0], self.ks[0])
        for i in range(s):
            Ti, Tnext = tn + c[i] * H, tn + c[i + 1] * H
            if dc[i] != 0.0:
                assert g0[i] == 0.0, "solve-coupled stage unsupported"
                self._fast_stage(i, Ti, H, M)
            elif g0[i] != 0.0:
                self._dirk_stage(i, Tnext, H)
            else:
                self._explicit_slow_stage(i, H)
            self._slow_tendency(Tnext, self.Y[i + 1], self.ks[i + 1])
        un.assign(self.Y[s])
        return un

    # forcing coefficient functions per power k: Gk = sum_j Gamma[k][i,j] ks[j]
    def _forcing_coeffs(self, i):
        coeffs = []
        for k in range(self.nmat):
            fk = Function(self.V)
            for j in range(i + 1):
                g = self.Gamma[k][i, j]
                if g != 0.0:
                    fk.dat.data[:] += g * self.ks[j].dat.data
            coeffs.append(fk)
        return coeffs

    def _fast_stage(self, i, Ti, H, M):
        Dc = self.dc[i]
        Gk = self._forcing_coeffs(i)
        A, b, cc, _ = _INNER[self.inner]
        h = H / M
        v = self.Y[i + 1].assign(self.Y[i])
        theta = 0.0
        nst = len(b)
        kstage = [Function(self.V) for _ in range(nst)]
        ftmp = Function(self.V)
        for _ in range(M):
            for si in range(nst):
                ws = self._tmp.assign(v)
                for sj in range(si):
                    if A[si, sj] != 0.0:
                        ws.dat.data[:] += h * A[si, sj] * kstage[sj].dat.data
                th = theta + cc[si] * h
                # fast tendency at physical time Ti + Dc*th
                self._fast_tendency(Ti + Dc * th, ws, ftmp)
                tau = th / H
                kstage[si].dat.data[:] = Dc * ftmp.dat.data
                p = 1.0
                for k in range(self.nmat):
                    kstage[si].dat.data[:] += p * Gk[k].dat.data
                    p *= tau
            for si in range(nst):
                if b[si] != 0.0:
                    v.dat.data[:] += h * b[si] * kstage[si].dat.data
            theta += h

    def _explicit_slow_stage(self, i, H):
        self.Y[i + 1].assign(self.Y[i])
        for j in range(i + 1):
            g = self.gammabar[i, j]
            if g != 0.0:
                self.Y[i + 1].dat.data[:] += H * g * self.ks[j].dat.data

    def _dirk_stage(self, i, Tnext, H):
        # Y_{i+1} = Y_i + H*sum_{j<=i} gammabar[i,j] ks[j] + H*gamma0[i] k_slow(Y_{i+1})
        known = Function(self.V).assign(self.Y[i])
        for j in range(i + 1):
            g = self.gammabar[i, j]
            if g != 0.0:
                known.dat.data[:] += H * g * self.ks[j].dat.data
        g0 = self.gamma0[i]
        u = self.Y[i + 1].assign(known)
        self.t.assign(Tnext)
        F = (inner(u - known, self.w) * dx
             - Constant(H * g0) * self.slow_form(self.t, u, self.w))
        prob = NonlinearVariationalProblem(F, u, bcs=self.bcs)
        solver = NonlinearVariationalSolver(prob, solver_parameters=self.slow_params)
        solver.solve()
        self.n_implicit_solves += 1
        self.n_nonlinear_its += solver.snes.getIterationNumber()
        self.n_linear_its += solver.snes.getLinearSolveIterations()

    def integrate(self, t0, u0, t1, n, M):
        H = (t1 - t0) / n
        u = Function(self.V).assign(u0)
        tcur = t0
        for _ in range(n):
            self.step(tcur, u, H, M)
            tcur += H
        return u
