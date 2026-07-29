# mrigark-prototype

> **Start with [`REPORT.md`](REPORT.md)** ([PDF](REPORT.pdf)) — the pure-Python
> evidence: every claimed order measured, coefficients cross-checked against two
> independent implementations, each failure/surprise stated plainly.
>
> Firedrake/PDE side: **[`REPORT_FIREDRAKE.md`](REPORT_FIREDRAKE.md)**
> ([PDF](REPORT_FIREDRAKE.pdf)) — a prototype MRI driver (`fdemo/`), MMS
> convergence, the MRI-vs-monolithic-vs-DIRK-IMEX solve-count study, the DG/CG
> mass comparison, and a blunt account of where it did **not** pay off.

A pure-Python prototype and **verification harness** for MRI-GARK multirate
infinitesimal integrators (Sandu, *A class of multirate infinitesimal GARK
methods*, SINUM 57:2300–2327, 2019; arXiv:1808.02759).

This repository exists to produce *checkable evidence* for an Irksome
implementation plan: verified coupling tableaux with symbolic order-condition
tests, a reference numpy integrator, and honest convergence studies on the
canonical multirate Kværnø–Prothero–Robinson (KPR) problem. **No Firedrake** —
that is a separate later task.

## What is here

| Path | Contents |
|---|---|
| `mrigark/tableaux.py` | `MRIGARKTableau` class + concrete methods ERK22a/b, ERK33a, ERK45a, IRK21a, ESDIRK34a |
| `mrigark/order_conditions.py` | classical RK order conditions + the (unverified) Thm 3.9 coupling condition |
| `mrigark/integrator.py` | reference numpy MRI-GARK step (pluggable inner solver) |
| `mrigark/kpr.py` | multirate KPR test problem with analytic solution |
| `tests/` | symbolic tableau tests, degenerate-limit tests, convergence tests |
| `scripts/crosscheck.py` | SUNDIALS vs OrdinaryDiffEq.jl coefficient diff |
| `scripts/convergence.py` | convergence studies (Setup A / Setup B / M-sweep / negative control) |
| `REPORT.md` | findings, method-by-method verification table, what failed |

## Install

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[test]"
```

## Run

```bash
pytest -q                          # all symbolic + numeric tests
python scripts/crosscheck.py       # coefficient cross-check
python scripts/convergence.py      # convergence tables + plots (writes figures/)
```

## Provenance

Coefficients transcribed from two independent reference implementations and
cross-checked entry-by-entry:

- **SUNDIALS ARKODE** `src/arkode/arkode_mri_tables.def`
- **OrdinaryDiffEq.jl** `lib/OrdinaryDiffEqMultirate/src/multirate_tableaus.jl`

ERK45a's embedding uses the **arXiv-corrected** coefficients (the SIAM-published
embedding is wrong; noted in the SUNDIALS source).
