"""Cost study: (1) M-sweep showing MRI implicit-solve count is independent of M
while DIRK-IMEX grows linearly with M; (2) the mass-matrix penalty, lumped
(DG-like, diagonal) vs consistent (CG, global solve) per fast substep.

Uses the manufactured-solution reaction-diffusion problem from workprecision.py.
"""
import sys
import time
import numpy as np
from firedrake import (UnitIntervalMesh, FunctionSpace, Function, SpatialCoordinate,
                       Constant, DirichletBC, cos, sin, dx, inner, grad, project,
                       errornorm)
sys.path.insert(0, "/work")
from fdemo.fdmri import FiredrakeMRI  # noqa: E402
from mrigark.tableaux import ESDIRK34a  # noqa: E402

D, LAM, T, MESH_N, DEG = 0.1, 50.0, 1.0, 16, 2


def _problem(mesh_n=MESH_N):
    mesh = UnitIntervalMesh(mesh_n)
    V = FunctionSpace(mesh, "CG", DEG)
    x = SpatialCoordinate(mesh)
    bc = DirichletBC(V, 0.0, "on_boundary")
    ue = lambda tc: x[0] * (1 - x[0]) * cos(tc)
    g_slow = lambda tc: x[0] * (1 - x[0]) * (-sin(tc)) - D * (-2.0 * cos(tc))
    g_fast = lambda tc: LAM * x[0] * (1 - x[0]) * cos(tc)
    slow = lambda tc, u, w: -D * inner(grad(u), grad(w)) * dx + inner(g_slow(tc), w) * dx
    fast = lambda tc, u, w: -LAM * inner(u, w) * dx + inner(g_fast(tc), w) * dx
    return mesh, V, x, bc, ue, slow, fast


def m_sweep():
    print("## M-sweep: MRI-ESDIRK34a implicit-solve count vs M (macro N fixed)")
    print("   MRI does 3 implicit (DIRK) solves per macro-step regardless of M;")
    print("   DIRK-IMEX at h=H/M would do ~2 implicit solves per micro-step = 2*N*M.\n")
    N = 16
    for M in [1, 2, 5, 10, 20, 50]:
        mesh, V, x, bc, ue, slow, fast = _problem()
        t = Constant(0.0)
        u0 = project(ue(Constant(0.0)), V, bcs=bc)
        mri = FiredrakeMRI(V, ESDIRK34a, slow, fast, t, inner_rk="rk3",
                           mass="consistent", bcs=[bc])
        uN = mri.integrate(0.0, u0, T, N, M)
        t.assign(T)
        err = errornorm(ue(Constant(T)), uN, "L2")
        dirkimex_implicit = 2 * N * M
        print(f"  M={M:3d}  err={err:.3e}  MRI_implicit_solves={mri.n_implicit_solves:3d}  "
              f"fast_assembles={mri.n_fast_assembles:5d}  (DIRK-IMEX would need "
              f"~{dirkimex_implicit} implicit solves)")


def mass_penalty():
    print("\n## Mass-matrix penalty: lumped (diagonal) vs consistent (global solve)")
    print("   timing the fast tendency eval k = M^{-1} R_fast, averaged over reps.\n")
    for mesh_n in [64, 256, 1024]:
        mesh, V, x, bc, ue, slow, fast = _problem(mesh_n)
        t = Constant(0.0)
        u = project(ue(Constant(0.3)), V, bcs=bc)
        for mass in ["lumped", "consistent"]:
            mri = FiredrakeMRI(V, ESDIRK34a, slow, fast, t, inner_rk="rk3",
                               mass=mass, bcs=[bc])
            out = Function(V)
            reps = 200
            mri._fast_tendency(0.3, u, out)  # warm up
            t0 = time.perf_counter()
            for _ in range(reps):
                mri._fast_tendency(0.3, u, out)
            dt = (time.perf_counter() - t0) / reps
            print(f"  mesh_n={mesh_n:5d} ndofs={V.dim():6d}  mass={mass:11s}  "
                  f"{dt*1e6:8.1f} us / fast tendency")


if __name__ == "__main__":
    m_sweep()
    mass_penalty()
