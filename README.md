# mrigark-prototype

Groundwork for adding multirate infinitesimal (MRI-GARK) integrators to
[Irksome](https://github.com/firedrakeproject/Irksome). Before writing any
stepper, I wanted the coupling tableaux verified and a reference integrator I
could trust, so this repo is mostly that: the six MRI-GARK methods from Sandu
2019, symbolic order-condition tests, a small numpy integrator, and convergence
studies on the KPR problem. Pure Python — no Firedrake needed to run it.

Reference: A. Sandu, *A class of multirate infinitesimal GARK methods*, SINUM
57:2300–2327, 2019 (arXiv:1808.02759).

Two write-ups, both worth reading before the code:

- [`REPORT.md`](REPORT.md) ([pdf](REPORT.pdf)) — the pure-Python results: every
  claimed order measured, coefficients checked against two implementations, and
  the things that went sideways.
- [`REPORT_FIREDRAKE.md`](REPORT_FIREDRAKE.md) ([pdf](REPORT_FIREDRAKE.pdf)) — a
  prototype MRI driver on top of Firedrake, MMS convergence, the
  MRI/monolithic/DIRK-IMEX solve-count comparison, the DG-vs-CG mass question,
  and where multirate didn't pay.

## Layout

| Path | Contents |
|---|---|
| `mrigark/tableaux.py` | `MRIGARKTableau` + ERK22a/b, ERK33a, ERK45a, IRK21a, ESDIRK34a |
| `mrigark/order_conditions.py` | classical RK order conditions + the Thm 3.9 coupling condition |
| `mrigark/integrator.py` | reference numpy MRI-GARK step (pluggable inner solver) |
| `mrigark/kpr.py` | multirate KPR problem, analytic solution |
| `tests/` | symbolic tableau tests, degenerate-limit checks, convergence |
| `scripts/crosscheck.py` | SUNDIALS vs OrdinaryDiffEq.jl coefficient diff |
| `scripts/convergence.py` | Setup A / Setup B / M-sweep / negative control |
| `fdemo/` | the Firedrake prototype (needs the Docker image, see REPORT_FIREDRAKE.md) |

## Install and run

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"

pytest -q                      # symbolic + numeric tests
python scripts/crosscheck.py   # coefficient cross-check
python scripts/convergence.py  # tables + plots into figures/
```

## Where the coefficients come from

Transcribed from two independent implementations and diffed entry by entry:

- SUNDIALS ARKODE, `src/arkode/arkode_mri_tables.def`
- OrdinaryDiffEq.jl, `lib/OrdinaryDiffEqMultirate/src/multirate_tableaus.jl`

One thing to watch: ERK45a's embedding is taken from the arXiv version, not the
SIAM one, because the journal embedding is wrong (the SUNDIALS source flags this
too).
