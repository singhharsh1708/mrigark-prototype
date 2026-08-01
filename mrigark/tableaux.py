"""MRI-GARK coupling tableaux (Sandu, SINUM 57:2300-2327, 2019).

Storage convention (following OrdinaryDiffEq.jl's MRIGARKTableau):

    s               number of slow stages
    dc[i]           Δc_i, fast sub-interval length of stage i   (i = 0..s-1)
    Gamma[k]        s x s coupling matrix, gamma^k_{i,j} = Gamma[k][i,j]
                    coefficient of tau^k in gamma_{i,j}(tau), tau = theta/H
                    EXCLUDING the implicit endpoint diagonal (pulled into gamma0)
    gamma0[i]       implicit endpoint coupling gamma_{i,i+1}(constant); 0 => stage
                    i is explicit.  Kept separate so "is stage i implicit?" is one
                    test and the shared DIRK diagonal is visible.
    q, p            method order, embedded order
    q_inner         minimum inner-solver order required for the method to show q

Full coupling used by the theory (matches SUNDIALS G/W arrays) is reconstructed
by full_gamma(k): an s x (s+1) matrix, the last column carrying the endpoint
term gamma_{i,i+1} for i = s-1 (which does not fit in the s x s block).

The abscissae are c = [0, cumsum(dc)], length s+1, with c[0]=0, c[s]=1.
"""
from __future__ import annotations

from dataclasses import dataclass
import sympy as sp

R = sp.Rational


def _M(rows):
    return sp.Matrix(rows)


@dataclass
class MRIGARKTableau:
    name: str
    dc: list           # length s
    Gamma: list        # list of s x s sympy Matrix, indexed by power k
    gamma0: list       # length s
    q: int
    p: int
    q_inner: int
    implicit: bool
    Gamma_emb: list | None = None   # list of length-s embedding rows, indexed by power k
    gamma0_emb: object = None       # embedding's implicit endpoint coupling (scalar);
                                    # None/0 for explicit methods, mirrors gamma0
    exact: bool = True              # False => irrational/float coefficients (ESDIRK34a)
    source: str = ""                # provenance / cross-check note

    # -- shapes -----------------------------------------------------------
    @property
    def s(self) -> int:
        return len(self.dc)

    @property
    def nmat(self) -> int:
        return len(self.Gamma)

    @property
    def c(self) -> list:
        """Abscissae [0, cumsum(dc)], length s+1."""
        acc = [sp.Integer(0)]
        for d in self.dc:
            acc.append(sp.nsimplify(acc[-1] + d) if self.exact else acc[-1] + d)
        return acc

    # -- full coupling (theory form, s x (s+1)) ---------------------------
    def full_gamma(self, k: int) -> sp.Matrix:
        s = self.s
        Mfull = sp.zeros(s, s + 1)
        if k < len(self.Gamma):
            W = self.Gamma[k]
            for i in range(s):
                for j in range(s):
                    Mfull[i, j] = W[i, j]
        if k == 0:
            for i in range(s):
                Mfull[i, i + 1] += self.gamma0[i]
        return Mfull

    def gammabar_full(self) -> sp.Matrix:
        """int_0^1 gamma_{i,j}(tau) dtau = sum_k full_gamma(k)/(k+1), s x (s+1)."""
        s = self.s
        G = sp.zeros(s, s + 1)
        for k in range(self.nmat):
            G += self.full_gamma(k) / (k + 1)
        # gamma0 lives in full_gamma(0); already divided by 1. good.
        return G

    # -- induced slow Butcher tableau (set f_fast = 0) --------------------
    def induced_slow(self):
        """Return (A, b, c) of the RK method the MRI scheme collapses to when
        f_fast == 0.  A is (s+1)x(s+1), stages Y_1..Y_{s+1}, c length s+1."""
        s = self.s
        gb = self.gammabar_full()          # s x (s+1)
        n = s + 1
        A = sp.zeros(n, n)
        for i in range(1, n):              # row i = sum_{l<i} gb[l,:]
            for j in range(n):
                A[i, j] = sum((gb[l, j] for l in range(i)), sp.Integer(0))
        b = [sum((gb[l, j] for l in range(s)), sp.Integer(0)) for j in range(n)]
        return A, sp.Matrix(b), sp.Matrix(self.c)

    # -- induced slow tableau of the EMBEDDED method ----------------------
    def embedded_induced(self):
        """Return (A, b_hat, c) of the embedded (lower-order) method, or None if
        no embedding is stored.  Same stages/A as the main method; the last stage
        row is replaced by the embedding row.  b_hat = sum_{l<s-1} gammabar[l]
        + (embedding row integral), with the embedding endpoint gamma0_emb at
        column s.  This is the object whose order must match p."""
        if not self.Gamma_emb:
            return None
        s = self.s
        gb = self.gammabar_full()          # s x (s+1)
        A, _, c = self.induced_slow()
        emb = sp.zeros(1, s + 1)
        for k, row in enumerate(self.Gamma_emb):
            if row is None:
                continue
            for j, v in enumerate(row):
                # sp.S(v) so python-int entries (e.g. 0) divide exactly rather than
                # via Python true division (0/2 -> 0.0, which would coerce to float)
                emb[0, j] += sp.S(v) / (k + 1)
        if self.gamma0_emb is not None:
            emb[0, s] += self.gamma0_emb
        bhat = sp.zeros(1, s + 1)
        for l in range(s - 1):
            bhat += gb[l, :]
        bhat += emb
        return A, sp.Matrix([bhat[0, j] for j in range(s + 1)]), c


# =====================================================================
# Concrete methods.  Coefficients transcribed from
#   OrdinaryDiffEq.jl  lib/OrdinaryDiffEqMultirate/src/multirate_tableaus.jl
#   SUNDIALS           src/arkode/arkode_mri_tables.def
# and cross-checked entry by entry (see scripts/crosscheck.py).
# =====================================================================

# ---- MRI-GARK-ERK22a (explicit, order 2) ---------------------------
ERK22a = MRIGARKTableau(
    name="ERK22a",
    dc=[R(1, 2), R(1, 2)],
    Gamma=[_M([[R(1, 2), 0], [R(-1, 2), 1]])],
    gamma0=[sp.Integer(0), sp.Integer(0)],
    q=2, p=1, q_inner=2, implicit=False,
    source="ODE.jl literal; SUNDIALS builds via MIStoMRI(midpoint-euler)",
)

# ---- MRI-GARK-ERK22b (explicit, order 2) ---------------------------
ERK22b = MRIGARKTableau(
    name="ERK22b",
    dc=[sp.Integer(1), sp.Integer(0)],
    Gamma=[_M([[1, 0], [R(-1, 2), R(1, 2)]])],
    gamma0=[sp.Integer(0), sp.Integer(0)],
    q=2, p=1, q_inner=2, implicit=False,
    source="ODE.jl literal; SUNDIALS builds via MIStoMRI(heun-euler)",
)

# ---- MRI-GARK-ERK33a (explicit, order 3) ---------------------------
ERK33a = MRIGARKTableau(
    name="ERK33a",
    dc=[R(1, 3), R(1, 3), R(1, 3)],
    Gamma=[
        _M([[R(1, 3), 0, 0],
            [R(-1, 3), R(2, 3), 0],
            [0, R(-2, 3), 1]]),                # W0
        _M([[0, 0, 0],
            [0, 0, 0],
            [R(1, 2), 0, R(-1, 2)]]),          # W1
    ],
    gamma0=[sp.Integer(0)] * 3,
    q=3, p=2, q_inner=3, implicit=False,
    Gamma_emb=[[R(1, 12), R(-1, 3), R(7, 12)], None],  # SUNDIALS W[0][4][*]
    source="ODE.jl == SUNDIALS W0/W1 literal",
)

# ---- MRI-GARK-ERK45a (explicit, order 4) ---------------------------
# ERK45a EMBEDDING corrected in arXiv:1808.02759 (SIAM version wrong).
_W0_45 = sp.zeros(5, 5)
_W0_45[0, 0] = R(1, 5)
_W0_45[1, 0] = R(-53, 16); _W0_45[1, 1] = R(281, 80)
_W0_45[2, 0] = R(-36562993, 71394880); _W0_45[2, 1] = R(34903117, 17848720)
_W0_45[2, 2] = R(-88770499, 71394880)
_W0_45[3, 0] = R(-7631593, 71394880); _W0_45[3, 1] = R(-166232021, 35697440)
_W0_45[3, 2] = R(6068517, 1519040); _W0_45[3, 3] = R(8644289, 8924360)
_W0_45[4, 0] = R(277061, 303808); _W0_45[4, 1] = R(-209323, 1139280)
_W0_45[4, 2] = R(-1360217, 1139280); _W0_45[4, 3] = R(-148789, 56964)
_W0_45[4, 4] = R(147889, 45120)
_W1_45 = sp.zeros(5, 5)
_W1_45[1, 0] = R(503, 80); _W1_45[1, 1] = R(-503, 80)
_W1_45[2, 0] = R(-1365537, 35697440); _W1_45[2, 1] = R(4963773, 7139488)
_W1_45[2, 2] = R(-1465833, 2231090)
_W1_45[3, 0] = R(66974357, 35697440); _W1_45[3, 1] = R(21445367, 7139488)
_W1_45[3, 2] = sp.Integer(-3); _W1_45[3, 3] = R(-8388609, 4462180)
_W1_45[4, 0] = R(-18227, 7520); _W1_45[4, 1] = sp.Integer(2)
_W1_45[4, 2] = sp.Integer(1); _W1_45[4, 3] = sp.Integer(5)
_W1_45[4, 4] = R(-41933, 7520)
ERK45a = MRIGARKTableau(
    name="ERK45a",
    dc=[R(1, 5)] * 5,
    Gamma=[_W0_45, _W1_45],
    gamma0=[sp.Integer(0)] * 5,
    q=4, p=3, q_inner=4, implicit=False,
    Gamma_emb=[
        [R(-88227, 47470), R(756870829, 340217490), R(-713704111, 1360869960),
         R(-31967827, 340217490), R(129673, 286680)],           # Wemb0 (arXiv-corrected)
        [R(6213, 1880), R(-6213, 1880), 0, 0, 0],               # Wemb1
    ],
    source="ODE.jl == SUNDIALS W0/W1/emb literal (arXiv-corrected embedding)",
)

# ---- MRI-GARK-IRK21a (solve-decoupled implicit, order 2) -----------
IRK21a = MRIGARKTableau(
    name="IRK21a",
    dc=[sp.Integer(1), sp.Integer(0)],
    Gamma=[_M([[1, 0], [R(-1, 2), 0]])],
    gamma0=[sp.Integer(0), R(1, 2)],
    q=2, p=1, q_inner=2, implicit=True,
    source="ODE.jl literal; SUNDIALS builds via MIStoMRI(base IRK)",
)

# ---- MRI-GARK-ESDIRK34a (solve-decoupled implicit, order 3) --------
# NOT exact rational: beta is a root of the DIRK3 cubic, remaining entries
# are irrational.  Stored as 34-digit floats exactly as ODE.jl / SUNDIALS.
_F = lambda x: sp.Float(x, 34)
_beta = _F("0.4358665215084589994160194511935568425")
_W0_34 = sp.zeros(6, 6)
_W0_34[0, 0] = R(1, 3)
_W0_34[1, 0] = -_beta
_W0_34[2, 0] = _F("-0.3045790611944504970424837655380884888")
_W0_34[2, 2] = _F("0.6379123945277838303758170988714218222")
_W0_34[3, 0] = _F("0.2116913105640266601676536489364004869")
_W0_34[3, 2] = _F("-0.6475578320724856595836731001299573294")
_W0_34[4, 0] = _F("0.4454209388055495029575162344619115112")
_W0_34[4, 2] = _F("0.8813784805616198280398949036456491923")
_W0_34[4, 4] = _F("-0.9934660860338359976640778047742273701")
_W0_34[5, 0] = -_beta
ESDIRK34a = MRIGARKTableau(
    name="ESDIRK34a",
    dc=[R(1, 3), sp.Integer(0), R(1, 3), sp.Integer(0), R(1, 3), sp.Integer(0)],
    Gamma=[_W0_34],
    gamma0=[sp.Integer(0), _beta, sp.Integer(0), _beta, sp.Integer(0), _beta],
    q=3, p=2, q_inner=3, implicit=True,
    # No embedding carried -- see REPORT.md 5.6.  SUNDIALS stores it on an 8-row /
    # 7-stage layout; mapping those columns onto this 6-stage representation by
    # abscissa gives an embedded method that is only order 1 (it misses b.c = 1/2
    # by exactly beta), not the declared p=2.  Restoring the endpoint fixed the row
    # sum but not the method, and there is no second source to cross-check a
    # corrected mapping, so it is dropped rather than shipped wrong.  The SUNDIALS
    # values, for anyone who redoes the stage-layout reconciliation, are
    # G[0][8] cols 0,2,4,6 = 0.24538.., 0.42042.., -1.57699.., 0.91119..
    exact=False,
    source="ODE.jl == SUNDIALS G0 literal (irrational beta; float storage)",
)

ALL_TABLEAUX = [ERK22a, ERK22b, ERK33a, ERK45a, IRK21a, ESDIRK34a]

# ESDIRK46a (order 4, implicit, 12 stages) is intentionally not included: it is
# SUNDIALS-only with no second source to cross-check, and order-4 verification is
# out of scope for this prototype (see REPORT.md 5.4).
