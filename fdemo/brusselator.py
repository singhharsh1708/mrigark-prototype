"""1-D Brusselator reaction-diffusion-advection, MRI-GARK prototype demo.

    u_t = du u_xx - au u_x + a - (w+1)u + v u^2
    v_t = dv v_xx - av v_x + w u - v u^2
    w_t = dw w_xx - aw w_x + (b - w)/eps - w u

    du=dv=dw=0.01, au=av=aw=-0.001, a=0.6, b=2, eps=0.01, x in [0,1], t in [0,T]

Split (as in ARKODE ark_brusselator1D_imexmri.c):
    fast = pointwise reaction (no spatial derivatives, no DOF coupling)
    slow = advection + diffusion (linear)

Driven by the prototype FiredrakeMRI with the verified ESDIRK34a tableau: the
slow linear operator is solved implicitly at the Dc=0 DIRK stages; the stiff
pointwise reaction is integrated by the explicit inner RK.  Reaction stiffness is
1/eps=100, so the inner step h=H/M must satisfy roughly h < 2/100 for the explicit
inner to be stable -- i.e. M must be large enough.  This is NOT a merged Irksome
feature; it is a feasibility prototype.
"""
import sys
import numpy as np
from firedrake import (PeriodicIntervalMesh, VectorFunctionSpace, Function,
                       SpatialCoordinate, Constant, TestFunction, dx, inner, grad,
                       sin, pi, split, as_vector, project)
sys.path.insert(0, "/work")
from fdemo.fdmri import FiredrakeMRI  # noqa: E402
from mrigark.tableaux import ESDIRK34a, IRK21a  # noqa: E402

# parameters
DU = DV = DW = 0.01
AU = AV = AW = -0.001
AA, BB, EPS = 0.6, 2.0, 0.01


def make_space(mesh_n, deg=1):
    mesh = PeriodicIntervalMesh(mesh_n, 1.0)
    V = VectorFunctionSpace(mesh, "CG", deg, dim=3)
    return mesh, V


def initial(V):
    x = SpatialCoordinate(V.mesh())
    return project(as_vector([AA + 0.1 * sin(pi * x[0]),
                              BB / AA + 0.1 * sin(pi * x[0]),
                              BB + 0.1 * sin(pi * x[0])]), V)


def slow_form(tc, U, W):
    """advection + diffusion, weak RHS (linear)."""
    u, v, w = split(U)
    wu, wv, ww = split(W)
    diff = -(DU * inner(grad(u), grad(wu)) + DV * inner(grad(v), grad(wv))
             + DW * inner(grad(w), grad(ww))) * dx
    # advection -a u_x  ->  weak: -a (u_x, W).  (small, non-conservative form)
    adv = -(AU * u.dx(0) * wu + AV * v.dx(0) * wv + AW * w.dx(0) * ww) * dx
    return diff + adv


def fast_form(tc, U, W):
    """pointwise reaction, weak RHS."""
    u, v, w = split(U)
    wu, wv, ww = split(W)
    ru = AA - (w + 1) * u + v * u * u
    rv = w * u - v * u * u
    rw = (BB - w) / EPS - w * u
    return (ru * wu + rv * wv + rw * ww) * dx


def run(tableau, T, N, M, mesh_n=50, inner_rk="rk3", mass="lumped"):
    mesh, V = make_space(mesh_n)
    t = Constant(0.0)
    u0 = initial(V)
    mri = FiredrakeMRI(V, tableau, slow_form, fast_form, t,
                       inner_rk=inner_rk, mass=mass)
    uT = mri.integrate(0.0, u0, T, N, M)
    return mri, uT


if __name__ == "__main__":
    T, N, M = 1.0, 20, 20
    mri, uT = run(ESDIRK34a, T, N, M)
    arr = uT.dat.data
    print(f"Brusselator ESDIRK34a-MRI  T={T} N={N} M={M}")
    print(f"  implicit solves = {mri.n_implicit_solves}, nonlinear its = {mri.n_nonlinear_its}, "
          f"fast assembles = {mri.n_fast_assembles}")
    print(f"  final u range [{arr[:,0].min():.4f}, {arr[:,0].max():.4f}]  "
          f"v [{arr[:,1].min():.4f}, {arr[:,1].max():.4f}]  "
          f"w [{arr[:,2].min():.4f}, {arr[:,2].max():.4f}]")
    print(f"  any NaN: {np.isnan(arr).any()}")
