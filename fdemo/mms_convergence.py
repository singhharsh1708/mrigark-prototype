"""Manufactured-solution temporal convergence for the Firedrake MRI driver.

Scalar reaction-diffusion on [0,1], homogeneous Dirichlet:
    u_t = [D u_xx + g_slow] + [-lam u + g_fast]
slow = D u_xx + g_slow  (stiff spatial operator, implicit for the implicit-slow
                         methods); fast = -lam u + g_fast (stiff reaction).

Each operator's manufactured source is placed in the SAME sub-integrator as the
operator (g_slow with diffusion, g_fast=lam*u_exact with the reaction).  Splitting
an operator and its source across the two integrators leaves an H-INDEPENDENT
residual proportional to the operator coefficient -- an MMS-design trap, not a
driver bug; see REPORT_FIREDRAKE.md.

u_exact(t,x) = phi(x) cos(t),  phi(x) = x(1-x) in CG2.
phi is degree 2 so u_exact, u_exact_xx, u_exact_t and both sources lie in the FE
space => zero spatial error, so the measured slope is purely temporal.

Consistent mass is used here (lumping would perturb the diffusion operator and
pollute the spatial exactness; lumping is exercised in the cost demo instead).
"""
import sys
import numpy as np
from firedrake import (UnitIntervalMesh, FunctionSpace, Function, SpatialCoordinate,
                       Constant, DirichletBC, cos, sin, dx, inner, grad, project,
                       errornorm)
sys.path.insert(0, "/work")
from fdemo.fdmri import FiredrakeMRI  # noqa: E402
from mrigark.tableaux import ERK22a, ERK33a, ERK45a, IRK21a, ESDIRK34a  # noqa: E402

LAM = 50.0   # stiff reaction rate -> the FAST timescale
# u_exact carries only SLOW time content: a scalar field that is diffused (slow)
# cannot carry fast time content in the reaction alone, since D u_xx of a fast-
# oscillating solution is itself fast but lives in the slow operator.  The fast
# scale here is the stiff reaction rate LAM (the exact solution stays smooth --
# the standard setup for a stiff-reaction convergence test).


def u_exact_expr(x, t):
    return x[0] * (1 - x[0]) * cos(t)


def run(tableau, inner_rk, Ns, M, D, deg=2, mesh_n=8):
    mesh = UnitIntervalMesh(mesh_n)
    V = FunctionSpace(mesh, "CG", deg)
    x = SpatialCoordinate(mesh)
    t = Constant(0.0)
    bc = DirichletBC(V, 0.0, "on_boundary")

    # SPLIT sources: each operator's manufactured source goes in the SAME sub-
    # integrator as the operator, so no operator/source cancellation spans the
    # slow and fast integrators (which would leave an H-independent residual).
    #   u_t = [D u_xx + g_slow] + [-lam u + g_fast],  u_exact solves it with
    #   g_slow = u_t - D u_xx,   g_fast = lam u_exact.
    def g_slow(tc):
        return (x[0] * (1 - x[0]) * (-sin(tc))          # u_exact,t
                - D * (-2.0 * cos(tc)))                 # - D u_exact,xx

    def g_fast(tc):
        return LAM * x[0] * (1 - x[0]) * cos(tc)         # lam u_exact

    def slow_form(tc, u, w):
        return -D * inner(grad(u), grad(w)) * dx + inner(g_slow(tc), w) * dx

    def fast_form(tc, u, w):
        return -LAM * inner(u, w) * dx + inner(g_fast(tc), w) * dx

    T = 1.0
    errs = []
    for N in Ns:
        t.assign(0.0)
        u0 = project(u_exact_expr(x, Constant(0.0)), V, bcs=bc)
        mri = FiredrakeMRI(V, tableau, slow_form, fast_form, t,
                           inner_rk=inner_rk, mass="consistent", bcs=[bc])
        uN = mri.integrate(0.0, u0, T, N, M)
        t.assign(T)
        err = errornorm(u_exact_expr(x, Constant(T)), uN, "L2")
        errs.append(err)
    orders = [float(np.log2(errs[i] / errs[i + 1])) for i in range(len(errs) - 1)]
    return errs, orders


def main():
    # explicit MRI methods require a NON-STIFF slow operator (D small); with the
    # stiff diffusion used for the implicit methods they are unstable at every
    # tested H (D*lambda_max(M^-1 K)*H exceeds the explicit stability limit) --
    # the same finding as the numpy KPR study, and the reason implicit-slow MRI
    # is the PDE-relevant case.  implicit methods use the stiff D.
    D_expl, D_impl = 0.002, 0.1
    cases = [
        ("ERK22a", ERK22a, "rk2", D_expl),
        ("ERK33a", ERK33a, "rk3", D_expl),
        ("ERK45a", ERK45a, "rk4", D_expl),
        ("IRK21a", IRK21a, "rk2", D_impl),
        ("ESDIRK34a", ESDIRK34a, "rk3", D_impl),
    ]
    Ns = [16, 32, 64]
    M = 16
    print(f"# Firedrake MRI MMS convergence (lam={LAM}, w={W}, M={M}, CG2)")
    print(f"# explicit methods D={D_expl} (non-stiff slow); implicit D={D_impl} (stiff)")
    print(f"# refine H=T/N, N in {Ns}; expect order = q")
    for name, tb, ir, D in cases:
        e, o = run(tb, ir, Ns, M, D)
        print(f"{name:10s} q={tb.q} inner={ir:4s} D={D:<5g} "
              f"errs={[f'{x:.3e}' for x in e]} orders={[f'{x:.2f}' for x in o]}")
    e, o = run(ERK33a, "euler", Ns, M, D_expl)
    print(f"{'ERK33a':10s} q=3 inner=euler(NEG) D={D_expl:<5g} "
          f"errs={[f'{x:.3e}' for x in e]} orders={[f'{x:.2f}' for x in o]}")


if __name__ == "__main__":
    main()
