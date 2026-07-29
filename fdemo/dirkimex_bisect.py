"""Bisection of the Irksome dirkimex convergence failure.

Isolates WHY the correctly-split form (diffusion's manufactured source g_slow in
the implicit part Fimp) makes dirkimex advance() diverge, while the unsplit form
(both sources in Fexp) converges.

Convention checked (per Irksome split_explicit / DIRKIMEXMethod): Fexp is a subset
of the residual terms; DIRKIMEXMethod solves khat = -Fexp. So the signs used here
match the converging unsplit baseline; only the SOURCE PLACEMENT is varied.
"""
import sys
sys.path.insert(0, "/work")
from irksome import TimeStepper, Dt, ARS_DIRK_IMEX
from firedrake import (UnitIntervalMesh, FunctionSpace, Function, SpatialCoordinate,
                       Constant, DirichletBC, TestFunction, dx, inner, grad, cos, sin)

D, LAM, T, MESHN = 0.1, 50.0, 0.2, 16


def setup():
    mesh = UnitIntervalMesh(MESHN)
    V = FunctionSpace(mesh, "CG", 2)
    x = SpatialCoordinate(mesh)
    bc = DirichletBC(V, 0.0, "on_boundary")
    return mesh, V, x, bc


def diff(u, w):    return D * inner(grad(u), grad(w)) * dx
def react(u, w):   return LAM * inner(u, w) * dx
def Dtu(u, w):     return inner(Dt(u), w) * dx
def gslow(x, t):   return x[0] * (1 - x[0]) * (-sin(t)) - D * (-2.0 * cos(t))
def gfast(x, t):   return LAM * x[0] * (1 - x[0]) * cos(t)


def try_run(Fimp_fn, Fexp_fn, tableau, label, nsteps=64):
    mesh, V, x, bc = setup()
    t = Constant(0.0)
    dt = Constant(T / nsteps)
    u = Function(V).interpolate(x[0] * (1 - x[0]))    # nonzero IC, 0 on boundary
    w = TestFunction(V)
    Fimp = Fimp_fn(u, w, x, t)
    Fexp = Fexp_fn(u, w, x, t)
    try:
        st = TimeStepper(Fimp, tableau, t, dt, u, stage_type="dirkimex", Fexp=Fexp,
                         bcs=[bc],
                         solver_parameters={"snes_type": "newtonls",
                                            "ksp_type": "preonly", "pc_type": "lu"})
        for _ in range(nsteps):
            st.advance()
            t.assign(float(t) + float(dt))
        import numpy as np
        print(f"{label:44s} -> CONVERGED  (max|u|={np.abs(u.dat.data).max():.3e})")
    except Exception as e:
        print(f"{label:44s} -> FAILED     {type(e).__name__}: {str(e)[:50]}")


ARS = ARS_DIRK_IMEX(2, 3, 3)

# CTRL-pass: unsplit (both sources in Fexp) -- known to converge
try_run(lambda u, w, x, t: Dtu(u, w) + diff(u, w),
        lambda u, w, x, t: react(u, w) - inner(gslow(x, t), w) * dx - inner(gfast(x, t), w) * dx,
        ARS, "CTRL unsplit (both sources in Fexp)")

# CTRL-fail: split (g_slow in Fimp, time-dependent) -- known to diverge
try_run(lambda u, w, x, t: Dtu(u, w) + diff(u, w) - inner(gslow(x, t), w) * dx,
        lambda u, w, x, t: react(u, w) - inner(gfast(x, t), w) * dx,
        ARS, "CTRL split (t-dep g_slow in Fimp)")

# TEST A: no manufactured source anywhere, homogeneous
try_run(lambda u, w, x, t: Dtu(u, w) + diff(u, w),
        lambda u, w, x, t: react(u, w),
        ARS, "A  no source at all")

# TEST B: CONSTANT (time-independent) source in Fimp
try_run(lambda u, w, x, t: Dtu(u, w) + diff(u, w) - inner(Constant(1.0), w) * dx,
        lambda u, w, x, t: react(u, w),
        ARS, "B  constant source in Fimp")

# TEST D: time-dependent source in Fimp, but NO source in Fexp (isolate g_slow)
try_run(lambda u, w, x, t: Dtu(u, w) + diff(u, w) - inner(gslow(x, t), w) * dx,
        lambda u, w, x, t: react(u, w),
        ARS, "D  t-dep g_slow in Fimp, no Fexp source")

# TEST C: split + trivial tableau ARS(1,1,1)
try_run(lambda u, w, x, t: Dtu(u, w) + diff(u, w) - inner(gslow(x, t), w) * dx,
        lambda u, w, x, t: react(u, w) - inner(gfast(x, t), w) * dx,
        ARS_DIRK_IMEX(1, 1, 1), "C  split + ARS(1,1,1)")

# TEST E: time-dependent source in Fexp only (does a t-dep source anywhere break it?)
try_run(lambda u, w, x, t: Dtu(u, w) + diff(u, w),
        lambda u, w, x, t: react(u, w) - inner(gslow(x, t), w) * dx,
        ARS, "E  t-dep source in Fexp only")
