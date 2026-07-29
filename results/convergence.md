# Convergence results (KPR, analytic reference)

Parameters: e=0.5, w=10.0, T=2.0, N in [16, 32, 64, 128, 256] (H=T/N).

## Setup A -- exact fast, refine H (pure coupling order)

| method | q | slope stiffness | errors | pairwise orders | final order |
|---|---|---|---|---|---|
| ERK22a | 2 | G=-2 | 2.55e-04 5.77e-05 1.37e-05 3.36e-06 8.29e-07 | 2.14 2.07 2.03 2.02 | 2.02 |
| ERK22b | 2 | G=-2 | 1.36e-04 2.95e-05 6.92e-06 1.68e-06 4.13e-07 | 2.20 2.09 2.04 2.02 | 2.02 |
| ERK33a | 3 | G=-2 | 1.15e-05 1.30e-06 1.55e-07 1.89e-08 2.34e-09 | 3.14 3.07 3.03 3.02 | 3.02 |
| ERK45a | 4 | G=-2 | 5.91e-07 3.41e-08 2.04e-09 1.25e-10 7.75e-12 | 4.12 4.06 4.03 4.01 | 4.01 |
| IRK21a | 2 | G=-100 | 1.04e-04 2.54e-05 6.29e-06 1.57e-06 3.91e-07 | 2.03 2.01 2.01 2.00 | 2.00 |
| ESDIRK34a | 3 | G=-100 | 4.71e-05 1.09e-05 2.34e-06 4.51e-07 7.68e-08 | 2.11 2.22 2.38 2.55 | 2.55 |

## ESDIRK34a stiff order reduction (Setup A, sweep G)

Induced tableau is order 3 symbolically; on the stiff slow problem the DIRK stages show classical order reduction, recovering as H->0.

| stiffness | pairwise orders (N=16..512) | final order |
|---|---|---|
| G=-1 | 2.98 2.99 2.99 3.00 3.00 | 3.00 |
| G=-10 | 2.64 2.77 2.87 2.93 2.96 | 2.96 |
| G=-30 | 2.35 2.52 2.68 2.81 2.90 | 2.90 |
| G=-100 | 2.11 2.22 2.38 2.55 2.72 | 2.72 |

## Setup B -- fixed M=16, matched inner, refine both

| method | qMRI | inner | slope stiffness | errors | pairwise orders | final order |
|---|---|---|---|---|---|---|
| ERK22a | 2 | rk2(q=2) | G=-2 | 2.54e-04 5.74e-05 1.37e-05 3.34e-06 8.25e-07 | 2.14 2.07 2.03 2.02 | 2.02 |
| ERK22b | 2 | rk2(q=2) | G=-2 | 1.62e-04 4.06e-05 1.02e-05 2.54e-06 6.35e-07 | 1.99 2.00 2.00 2.00 | 2.00 |
| ERK33a | 3 | rk3(q=3) | G=-2 | 1.15e-05 1.30e-06 1.55e-07 1.89e-08 2.34e-09 | 3.14 3.07 3.03 3.02 | 3.02 |
| ERK45a | 4 | rk4(q=4) | G=-2 | 5.91e-07 3.41e-08 2.04e-09 1.25e-10 7.74e-12 | 4.12 4.06 4.03 4.01 | 4.01 |
| IRK21a | 2 | rk2(q=2) | G=-100 | 3.80e-06 1.11e-06 3.30e-07 8.88e-08 2.29e-08 | 1.78 1.74 1.90 1.95 | 1.95 |
| ESDIRK34a | 3 | rk3(q=3) | G=-1 | 1.64e-05 2.08e-06 2.62e-07 3.30e-08 4.13e-09 | 2.98 2.99 2.99 3.00 | 3.00 |

## Negative control -- ERK33a + forward-Euler inner

min(qMRI, qinner) = min(3, 1) = 1 expected.

| method | inner | errors | orders |
|---|---|---|---|
| ERK33a | euler | 3.89e-03 1.94e-03 9.71e-04 4.86e-04 2.43e-04 | 1.00 1.00 1.00 1.00 |

## M-refinement plateau at fixed H (ERK33a+rk3, N=64)

| M | error |
|---|---|
| 1 | 3.761e-07 |
| 2 | 1.575e-07 |
| 4 | 1.554e-07 |
| 8 | 1.552e-07 |
| 16 | 1.552e-07 |
| 32 | 1.552e-07 |
| 64 | 1.552e-07 |

Setup A coupling error at N=64: 1.552e-07 (the plateau the M-sweep converges to).
