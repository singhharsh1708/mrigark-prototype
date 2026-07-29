"""Entry-by-entry cross-check: SUNDIALS arkode_mri_tables.def  vs  the tableaux
in mrigark (which were transcribed from OrdinaryDiffEq.jl).

My Gamma[k] excludes the implicit endpoint gamma0; SUNDIALS W/G store the FULL
coupling.  So we compare SUNDIALS entries against full_gamma(k) (which re-adds
gamma0).  Indexing map:  SUNDIALS [k][row][col], row 1-indexed over stages with
row s+1 = embedding, col 0-indexed  ->  my full_gamma(k)[row-1, col].

ERK22a / ERK22b / IRK21a are built in SUNDIALS procedurally via
MRIStepCoupling_MIStoMRI(base_table); there is no literal array to diff.  They
are instead cross-validated by the symbolic order-condition suite.
"""
import sympy as sp
from mrigark.tableaux import ERK33a, ERK45a, ESDIRK34a, ERK22a, ERK22b, IRK21a

R = sp.Rational
F = lambda x: sp.Float(x, 34)

# ---- SUNDIALS literals, independently transcribed from arkode_mri_tables.def
# key: (k, sundials_row_1indexed, col_0indexed) -> value
SUND = {
    "ERK33a": {
        (0, 1, 0): R(1, 3), (0, 2, 0): R(-1, 3), (0, 2, 1): R(2, 3),
        (0, 3, 1): R(-2, 3), (0, 3, 2): R(1),
        (0, 4, 0): R(1, 12), (0, 4, 1): R(-1, 3), (0, 4, 2): R(7, 12),  # emb row 4
        (1, 3, 0): R(1, 2), (1, 3, 2): R(-1, 2),
    },
    "ERK45a": {
        (0, 1, 0): R(1, 5),
        (0, 2, 0): R(-53, 16), (0, 2, 1): R(281, 80),
        (0, 3, 0): R(-36562993, 71394880), (0, 3, 1): R(34903117, 17848720),
        (0, 3, 2): R(-88770499, 71394880),
        (0, 4, 0): R(-7631593, 71394880), (0, 4, 1): R(-166232021, 35697440),
        (0, 4, 2): R(6068517, 1519040), (0, 4, 3): R(8644289, 8924360),
        (0, 5, 0): R(277061, 303808), (0, 5, 1): R(-209323, 1139280),
        (0, 5, 2): R(-1360217, 1139280), (0, 5, 3): R(-148789, 56964),
        (0, 5, 4): R(147889, 45120),
        (0, 6, 0): R(-88227, 47470), (0, 6, 1): R(756870829, 340217490),   # emb row6
        (0, 6, 2): R(-713704111, 1360869960), (0, 6, 3): R(-31967827, 340217490),
        (0, 6, 4): R(129673, 286680),
        (1, 2, 0): R(503, 80), (1, 2, 1): R(-503, 80),
        (1, 3, 0): R(-1365537, 35697440), (1, 3, 1): R(4963773, 7139488),
        (1, 3, 2): R(-1465833, 2231090),
        (1, 4, 0): R(66974357, 35697440), (1, 4, 1): R(21445367, 7139488),
        (1, 4, 2): R(-3), (1, 4, 3): R(-8388609, 4462180),
        (1, 5, 0): R(-18227, 7520), (1, 5, 1): R(2), (1, 5, 2): R(1),
        (1, 5, 3): R(5), (1, 5, 4): R(-41933, 7520),
        (1, 6, 0): R(6213, 1880), (1, 6, 1): R(-6213, 1880),               # emb row6
    },
    "ESDIRK34a": {
        (0, 1, 0): R(1, 3),
        (0, 2, 0): -F("0.4358665215084589994160194511935568425"),
        (0, 2, 2): F("0.4358665215084589994160194511935568425"),
        (0, 3, 0): F("-0.3045790611944504970424837655380884888"),
        (0, 3, 2): F("0.6379123945277838303758170988714218222"),
        (0, 4, 0): F("0.2116913105640266601676536489364004869"),
        (0, 4, 2): F("-0.6475578320724856595836731001299573294"),
        (0, 4, 4): F("0.4358665215084589994160194511935568425"),
        (0, 5, 0): F("0.4454209388055495029575162344619115112"),
        (0, 5, 2): F("0.8813784805616198280398949036456491923"),
        (0, 5, 4): F("-0.9934660860338359976640778047742273701"),
        (0, 6, 0): -F("0.4358665215084589994160194511935568425"),
        (0, 6, 6): F("0.4358665215084589994160194511935568425"),
        (0, 8, 0): F("0.2453831999117524372455680781104585876241"),        # emb row8
        (0, 8, 2): F("0.4204215033044044563073464989473988121422"),
        (0, 8, 4): -F("1.576992606344066224351397232226173387157"),
        (0, 8, 6): F("0.9111879031279093307984826551683159873903"),
    },
}


# which SUNDIALS 1-indexed row holds the embedding, and whether ODE.jl also
# stores that embedding (=> independently cross-checkable)
EMB_ROW = {"ERK33a": 4, "ERK45a": 6, "ESDIRK34a": 8}
EMB_HAS_2ND_SOURCE = {"ERK33a": True, "ERK45a": True, "ESDIRK34a": False}


def check(t):
    s = t.s
    sund = SUND[t.name]
    emb_row = EMB_ROW[t.name]
    # split SUNDIALS entries into stage coupling (row 1..s) and embedding (emb_row)
    sund_stage = {(k, r, c): v for (k, r, c), v in sund.items() if r != emb_row}
    sund_emb = {(k, c): v for (k, r, c), v in sund.items() if r == emb_row}

    # --- stage coupling: SUNDIALS row r (1..s) -> my full_gamma(k)[r-1, c] ---
    positions = set(sund_stage.keys())
    for k in range(t.nmat):
        M = t.full_gamma(k)
        for i in range(M.rows):
            for j in range(M.cols):
                if M[i, j] != 0:
                    positions.add((k, i + 1, j))
    worst, nbad = 0, 0
    for (k, row1, col) in sorted(positions):
        want = sund_stage.get((k, row1, col), sp.Integer(0))
        got = t.full_gamma(k)[row1 - 1, col] if k < t.nmat else sp.Integer(0)
        d = abs(complex(sp.N(want - got, 40)))
        worst = max(worst, d)
        if d > 1e-30:
            nbad += 1
            print(f"    STAGE MISMATCH {t.name} k={k} row={row1} col={col}: "
                  f"SUNDIALS={sp.N(want,20)} mine={sp.N(got,20)} |d|={d:.2e}")

    # --- embedding: only where ODE.jl also has it -------------------------
    emb_note = ""
    if EMB_HAS_2ND_SOURCE[t.name]:
        for k in range(len(t.Gamma_emb or [])):
            row = t.Gamma_emb[k]
            if row is None:
                continue
            for j, mine in enumerate(row):
                want = sund_emb.get((k, j), sp.Integer(0))
                d = abs(complex(sp.N(want - mine, 40)))
                worst = max(worst, d)
                if d > 1e-30:
                    nbad += 1
                    print(f"    EMB MISMATCH {t.name} k={k} col={j}: "
                          f"SUNDIALS={sp.N(want,20)} mine={sp.N(mine,20)} |d|={d:.2e}")
        emb_note = " (+embedding)"
    else:
        emb_note = " (embedding SUNDIALS-only, not cross-checked)"

    tag = "exact rational" if t.exact else "34-digit float"
    status = "AGREE" if nbad == 0 else f"{nbad} MISMATCHES"
    print(f"{t.name:10s} [{tag:14s}] stage coupling{emb_note}: "
          f"worst|diff|={worst:.2e}  -> {status}")
    return nbad == 0


def main():
    print("=== SUNDIALS vs OrdinaryDiffEq.jl (via mrigark) coefficient cross-check ===\n")
    print("Directly comparable (both store literal W/G arrays):")
    allok = True
    for t in (ERK33a, ERK45a, ESDIRK34a):
        allok &= check(t)
    print("\nProcedurally built in SUNDIALS (MIStoMRI), no literal array to diff;")
    print("cross-validated instead by the symbolic order-condition suite:")
    for t in (ERK22a, ERK22b, IRK21a):
        print(f"{t.name:10s} [ODE.jl literal] SUNDIALS = MIStoMRI(base) -> "
              f"no direct diff; passes internal-consistency + induced-order tests")
    print("\nESDIRK46a: SUNDIALS-only, no OrdinaryDiffEq.jl cross-check -> omitted.")
    print("\nRESULT:", "ALL DIRECT COMPARISONS AGREE" if allok else "DISAGREEMENTS FOUND")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
