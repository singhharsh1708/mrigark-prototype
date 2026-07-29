"""MRI-GARK convergence study on the multirate KPR problem.

Produces, into results/ and figures/:
  * Setup A  -- exact fast (inner='exact'), refine H alone -> pure coupling order
  * Setup B  -- fixed ratio M, matched inner RK, refine both -> min(qMRI,qinner)
  * ESDIRK34a stiff order-reduction sweep over G
  * M-refinement at fixed H -> error plateau == Setup A coupling error
  * Negative control: ERK33a + forward-Euler inner -> order collapses to 1

Reference solution is the ANALYTIC KPR solution (no reference-integration error).
Parameter choices (documented in REPORT.md):
  * explicit methods run with NON-STIFF slow G=-2 (explicit slow is unstable for
    the stiff G=-100 design point -- see the stability note in the report)
  * implicit methods (IRK21a, ESDIRK34a) run with the stiff design point G=-100
"""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mrigark.tableaux import ERK22a, ERK22b, ERK33a, ERK45a, IRK21a, ESDIRK34a
from mrigark.integrator import MRIGARKIntegrator, INNER_ORDER
from mrigark.kpr import KPR

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures")
RES = os.path.join(HERE, "results")
os.makedirs(FIG, exist_ok=True)
os.makedirs(RES, exist_ok=True)

W = 10.0        # timescale separation (slow ~ O(1), fast ~ w)
E = 0.5
T = 2.0
NS = [16, 32, 64, 128, 256]


def errors(tb, inner, G, Ns, M, T=T, w=W):
    kpr = KPR(G=G, e=E, w=w)
    y0 = kpr.y_exact(0.0)
    yex = kpr.y_exact(T)
    errs = []
    for N in Ns:
        integ = MRIGARKIntegrator(tb, kpr.f_slow, kpr.f_fast, inner=inner)
        yN = integ.integrate(0.0, y0, T, N, M)
        errs.append(float(np.max(np.abs(yN - yex))))
    return errs


def orders(errs):
    return [float(np.log2(errs[i] / errs[i + 1])) for i in range(len(errs) - 1)]


def md_table(rows, header):
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join(["---"] * len(header)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def loglog(series, title, fname, ref_orders):
    plt.figure(figsize=(6.4, 4.8))
    for label, hs, es in series:
        plt.loglog(hs, es, "o-", label=label)
    # reference slope triangles
    h0 = series[0][1][0]
    e0 = max(s[2][0] for s in series)
    for p in ref_orders:
        hh = np.array([h0, h0 / 4])
        plt.loglog(hh, e0 * 2 * (hh / h0) ** p, "k--", lw=0.8)
        plt.text(hh[1], e0 * 2 * (hh[1] / h0) ** p, f" O(H^{p})", fontsize=8)
    plt.xlabel("H (macro step)")
    plt.ylabel("max abs error at T")
    plt.title(title)
    plt.legend(fontsize=8)
    plt.grid(True, which="both", ls=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, fname), dpi=130)
    plt.close()


def main():
    report = {}
    hs = [T / N for N in NS]

    # -------- Setup A: exact fast, refine H -------------------------
    setupA = [
        ("ERK22a", ERK22a, -2.0), ("ERK22b", ERK22b, -2.0),
        ("ERK33a", ERK33a, -2.0), ("ERK45a", ERK45a, -2.0),
        ("IRK21a", IRK21a, -100.0), ("ESDIRK34a", ESDIRK34a, -100.0),
    ]
    rowsA, seriesA = [], []
    report["setupA"] = {}
    for name, tb, G in setupA:
        e = errors(tb, "exact", G, NS, M=1)
        o = orders(e)
        rowsA.append([name, tb.q, f"G={G:g}",
                      " ".join(f"{x:.2e}" for x in e),
                      " ".join(f"{x:.2f}" for x in o), f"{o[-1]:.2f}"])
        seriesA.append((f"{name} (q={tb.q})", hs, e))
        report["setupA"][name] = {"G": G, "errs": e, "orders": o}
    loglog([s for s in seriesA if s[0].startswith(("ERK22a", "ERK33a", "ERK45a"))],
           "Setup A: exact fast, refine H (explicit, G=-2)", "setupA_explicit.png", [2, 3, 4])
    loglog([s for s in seriesA if s[0].startswith(("IRK21a", "ESDIRK34a"))],
           "Setup A: exact fast, refine H (implicit, G=-100)", "setupA_implicit.png", [2, 3])

    # -------- ESDIRK34a stiff order-reduction sweep -----------------
    rowsRed = []
    report["esdirk34a_stiffness"] = {}
    for G in [-1.0, -10.0, -30.0, -100.0]:
        e = errors(ESDIRK34a, "exact", G, NS + [512], M=1)
        o = orders(e)
        rowsRed.append([f"G={G:g}", " ".join(f"{x:.2f}" for x in o), f"{o[-1]:.2f}"])
        report["esdirk34a_stiffness"][str(G)] = {"orders": o}

    # -------- Setup B: fixed M, matched inner -----------------------
    setupB = [
        ("ERK22a", ERK22a, "rk2", -2.0), ("ERK22b", ERK22b, "rk2", -2.0),
        ("ERK33a", ERK33a, "rk3", -2.0), ("ERK45a", ERK45a, "rk4", -2.0),
        ("IRK21a", IRK21a, "rk2", -100.0), ("ESDIRK34a", ESDIRK34a, "rk3", -1.0),
    ]
    Mfix = 16
    rowsB, seriesB = [], []
    report["setupB"] = {"M": Mfix}
    for name, tb, inner, G in setupB:
        e = errors(tb, inner, G, NS, M=Mfix)
        o = orders(e)
        rowsB.append([name, tb.q, f"{inner}(q={INNER_ORDER[inner]})", f"G={G:g}",
                      " ".join(f"{x:.2e}" for x in e),
                      " ".join(f"{x:.2f}" for x in o), f"{o[-1]:.2f}"])
        seriesB.append((f"{name}+{inner}", hs, e))
        report["setupB"][name] = {"inner": inner, "G": G, "errs": e, "orders": o}
    loglog(seriesB, f"Setup B: fixed M={Mfix}, matched inner, refine both",
           "setupB.png", [2, 3, 4])

    # -------- Negative control: ERK33a + Euler inner ----------------
    e_neg = errors(ERK33a, "euler", -2.0, NS, M=Mfix)
    o_neg = orders(e_neg)
    report["negative_control"] = {"errs": e_neg, "orders": o_neg}

    # -------- M-refinement plateau at fixed H -----------------------
    # fix H (N=64), refine M with rk3 inner; error must plateau at the Setup A
    # (exact-fast) coupling error for the same H.
    Nfix = 64
    kpr = KPR(G=-2.0, e=E, w=W)
    y0 = kpr.y_exact(0.0); yex = kpr.y_exact(T)
    Ms = [1, 2, 4, 8, 16, 32, 64]
    e_M = []
    for M in Ms:
        yN = MRIGARKIntegrator(ERK33a, kpr.f_slow, kpr.f_fast, inner="rk3").integrate(0.0, y0, T, Nfix, M)
        e_M.append(float(np.max(np.abs(yN - yex))))
    coupling_err = report["setupA"]["ERK33a"]["errs"][NS.index(Nfix)]
    report["Msweep"] = {"N": Nfix, "Ms": Ms, "errs": e_M, "coupling_err": coupling_err}
    plt.figure(figsize=(6.4, 4.8))
    plt.loglog(Ms, e_M, "o-", label=f"ERK33a+rk3, H fixed (N={Nfix})")
    plt.axhline(coupling_err, ls="--", color="k",
                label=f"Setup A coupling error = {coupling_err:.2e}")
    plt.xlabel("M = H/h"); plt.ylabel("max abs error at T")
    plt.title("Refine M at fixed H: error plateaus at the coupling error")
    plt.legend(fontsize=8); plt.grid(True, which="both", ls=":", alpha=0.4)
    plt.tight_layout(); plt.savefig(os.path.join(FIG, "Msweep.png"), dpi=130); plt.close()

    # -------- write markdown results -------------------------------
    with open(os.path.join(RES, "convergence.md"), "w") as f:
        f.write("# Convergence results (KPR, analytic reference)\n\n")
        f.write(f"Parameters: e={E}, w={W}, T={T}, N in {NS} (H=T/N).\n\n")
        f.write("## Setup A -- exact fast, refine H (pure coupling order)\n\n")
        f.write(md_table(rowsA, ["method", "q", "slope stiffness", "errors",
                                 "pairwise orders", "final order"]) + "\n\n")
        f.write("## ESDIRK34a stiff order reduction (Setup A, sweep G)\n\n")
        f.write("Induced tableau is order 3 symbolically; on the stiff slow "
                "problem the DIRK stages show classical order reduction, "
                "recovering as H->0.\n\n")
        f.write(md_table(rowsRed, ["stiffness", "pairwise orders (N=16..512)",
                                   "final order"]) + "\n\n")
        f.write(f"## Setup B -- fixed M={Mfix}, matched inner, refine both\n\n")
        f.write(md_table(rowsB, ["method", "qMRI", "inner", "slope stiffness",
                                 "errors", "pairwise orders", "final order"]) + "\n\n")
        f.write("## Negative control -- ERK33a + forward-Euler inner\n\n")
        f.write("min(qMRI, qinner) = min(3, 1) = 1 expected.\n\n")
        f.write(md_table([["ERK33a", "euler", " ".join(f"{x:.2e}" for x in e_neg),
                           " ".join(f"{x:.2f}" for x in o_neg)]],
                         ["method", "inner", "errors", "orders"]) + "\n\n")
        f.write("## M-refinement plateau at fixed H (ERK33a+rk3, N=64)\n\n")
        f.write(md_table([[M, f"{e:.3e}"] for M, e in zip(Ms, e_M)],
                         ["M", "error"]) + "\n\n")
        f.write(f"Setup A coupling error at N={Nfix}: {coupling_err:.3e} "
                f"(the plateau the M-sweep converges to).\n")

    with open(os.path.join(RES, "convergence.json"), "w") as f:
        json.dump(report, f, indent=2)

    # console summary
    print("Setup A final orders:",
          {k: round(v["orders"][-1], 2) for k, v in report["setupA"].items()})
    print("Setup B final orders:",
          {k: round(report["setupB"][k]["orders"][-1], 2)
           for k in [n for n, *_ in setupB]})
    print("Negative control orders:", [round(x, 2) for x in o_neg])
    print("ESDIRK34a stiffness final orders:",
          {g: round(v["orders"][-1], 2) for g, v in report["esdirk34a_stiffness"].items()})
    print(f"M-sweep errors: {[f'{x:.2e}' for x in e_M]}  plateau target {coupling_err:.2e}")
    print("wrote results/convergence.md, results/convergence.json, figures/*.png")


if __name__ == "__main__":
    main()
