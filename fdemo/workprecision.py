"""Work-precision study: MRI-GARK vs monolithic implicit vs DIRK-IMEX, on the
manufactured-solution reaction-diffusion problem (so error is measured against
the analytic solution).

    u_t = D u_xx - lam u + f(t,x)
    slow/implicit = D u_xx ;  fast/explicit = -lam u + f

Cost metric that matters: IMPLICIT SOLVE COUNT (wall time on a laptop in Docker
is noisy). The claim under test: MRI-GARK does the same fast work as DIRK-IMEX
but cuts implicit solves by ~M.

Baselines built with Irksome:
  * monolithic: TimeStepper(F, RadauIIA(2)) at the fast step h  (fully implicit)
  * DIRK-IMEX:  TimeStepper(F, ..., stage_type='dirkimex') at h, diffusion
                implicit, reaction+source explicit
MRI: FiredrakeMRI(ESDIRK34a) at macro-step H, ratio M -> h = H/M.
"""
import sys
# Irksome MUST be imported before any UFL multifunction runs
# (irksome.ufl.deriv.check_irksome_import_order); import it first.
from irksome import TimeStepper, Dt, RadauIIA, ARS_DIRK_IMEX  # noqa: E402,F401
import numpy as np
from firedrake import (UnitIntervalMesh, FunctionSpace, Function, SpatialCoordinate,
                       Constant, DirichletBC, TestFunction, cos, sin, dx, inner,
                       grad, project, errornorm)
sys.path.insert(0, "/work")
from fdemo.fdmri import FiredrakeMRI  # noqa: E402
from mrigark.tableaux import ESDIRK34a  # noqa: E402

D = 0.1
LAM = 50.0     # fast reaction rate (the fast scale); solution stays smooth
T = 1.0
MESH_N = 16
DEG = 2


def setup():
    mesh = UnitIntervalMesh(MESH_N)
    V = FunctionSpace(mesh, "CG", DEG)
    x = SpatialCoordinate(mesh)
    bc = DirichletBC(V, 0.0, "on_boundary")
    return mesh, V, x, bc


def u_exact(x, tc):
    return x[0] * (1 - x[0]) * cos(tc)


# split manufactured sources, each paired with its operator's sub-integrator so
# no operator/source cancellation spans the implicit and explicit parts (that
# cancellation is what floored the earlier unsplit DIRK-IMEX run -- see REPORT).
def g_slow(x, tc):
    return x[0] * (1 - x[0]) * (-sin(tc)) - D * (-2.0 * cos(tc))   # u_t - D u_xx


def g_fast(x, tc):
    return LAM * x[0] * (1 - x[0]) * cos(tc)                        # lam u_exact


# ---------------- MRI (prototype driver) -----------------------------
def run_mri(N, M):
    mesh, V, x, bc = setup()
    t = Constant(0.0)
    u0 = project(u_exact(x, Constant(0.0)), V, bcs=bc)

    def slow_form(tc, u, w):
        return -D * inner(grad(u), grad(w)) * dx + inner(g_slow(x, tc), w) * dx

    def fast_form(tc, u, w):
        return -LAM * inner(u, w) * dx + inner(g_fast(x, tc), w) * dx

    mri = FiredrakeMRI(V, ESDIRK34a, slow_form, fast_form, t, inner_rk="rk3",
                       mass="consistent", bcs=[bc])
    uN = mri.integrate(0.0, u0, T, N, M)
    err = errornorm(u_exact(x, Constant(T)), uN, "L2")
    return err, mri.n_implicit_solves, mri.n_nonlinear_its, mri.n_linear_its


# ---------------- Irksome baselines ----------------------------------
def run_monolithic(nsteps, ns=2):
    mesh, V, x, bc = setup()
    t = Constant(0.0)
    dt = Constant(T / nsteps)
    u = project(u_exact(x, Constant(0.0)), V, bcs=bc)
    w = TestFunction(V)
    F = (inner(Dt(u), w) * dx + D * inner(grad(u), grad(w)) * dx
         + LAM * inner(u, w) * dx
         - inner(g_slow(x, t), w) * dx - inner(g_fast(x, t), w) * dx)
    bt = RadauIIA(ns)
    stepper = TimeStepper(F, bt, t, dt, u, bcs=[bc],
                          solver_parameters={"snes_type": "newtonls",
                                             "ksp_type": "preonly", "pc_type": "lu"})
    for _ in range(nsteps):
        stepper.advance()
        t.assign(float(t) + float(dt))
    err = errornorm(u_exact(x, Constant(T)), u, "L2")
    return err, stepper.num_steps, stepper.num_nonlinear_iterations, stepper.num_linear_iterations


def run_dirkimex(nsteps, order=3):
    mesh, V, x, bc = setup()
    t = Constant(0.0)
    dt = Constant(T / nsteps)
    u = project(u_exact(x, Constant(0.0)), V, bcs=bc)
    w = TestFunction(V)
    # NOTE: the *correctly* split form (g_slow inside Fimp) makes Irksome's
    # dirkimex advance() fail to converge (repeated nonlinear-iteration failure
    # traced to the pure-source term in the implicit form; not resolved here --
    # see REPORT_FIREDRAKE.md).  This variant keeps Fimp = Dt + diffusion and puts
    # BOTH sources in the explicit part; it converges but its accuracy is capped
    # by the resulting diffusion-in-explicit artifact.  Solve COUNTS (the cost
    # argument) are unaffected and are what this baseline is here to provide.
    Fimp = inner(Dt(u), w) * dx + D * inner(grad(u), grad(w)) * dx
    Fexp = (LAM * inner(u, w) * dx
            - inner(g_slow(x, t), w) * dx - inner(g_fast(x, t), w) * dx)
    bt = ARS_DIRK_IMEX(2, 3, order)   # ARS(2,3,3): 2 implicit stages, order 3
    stepper = TimeStepper(Fimp, bt, t, dt, u, stage_type="dirkimex", Fexp=Fexp,
                          bcs=[bc],
                          solver_parameters={"snes_type": "newtonls",
                                             "ksp_type": "preonly", "pc_type": "lu"})
    for _ in range(nsteps):
        stepper.advance()
        t.assign(float(t) + float(dt))
    err = errornorm(u_exact(x, Constant(T)), u, "L2")
    return err, stepper.num_steps, stepper.num_nonlinear_iterations, stepper.num_linear_iterations


if __name__ == "__main__":
    M = 16
    print(f"# Work-precision: MMS reaction-diffusion, D={D} lam={LAM} CG{DEG} N_mesh={MESH_N}")
    print(f"# MRI ratio M={M}. cost = implicit solve count.\n")
    print("MRI-GARK ESDIRK34a (macro H = T/N):")
    for N in [8, 16, 32, 64]:
        err, nis, nnl, nli = run_mri(N, M)
        print(f"  N={N:3d} h=H/M  err={err:.3e}  implicit_solves={nis:4d} nonlin_its={nnl:4d} lin_its={nli:4d}")
    print("\nMonolithic RadauIIA(2) at fast step h (nsteps = N*M):")
    for N in [8, 16, 32, 64]:
        nsteps = N * M
        err, ns, nnl, nli = run_monolithic(nsteps)
        print(f"  nsteps={nsteps:4d}  err={err:.3e}  steps={ns:4d} nonlin_its={nnl:5d} lin_its={nli:5d}")
    print("\nDIRK-IMEX at fast step h (nsteps = N*M):")
    for N in [8, 16, 32, 64]:
        nsteps = N * M
        try:
            err, ns, nnl, nli = run_dirkimex(nsteps)
            print(f"  nsteps={nsteps:4d}  err={err:.3e}  steps={ns:4d} nonlin_its={nnl:5d} lin_its={nli:5d}")
        except Exception as e:
            print(f"  nsteps={nsteps:4d}  DIRK-IMEX setup failed: {type(e).__name__}: {e}")
            break
