# MRI-GARK tableau verification and reference-integrator convergence — report

Harsh Singh. Pure-Python side of the Irksome multirate work; no Firedrake here.

This backs up the tableau and verification claims in the plan with numbers you can
re-run. Everything came out of the code in this repo (reproduction in §7), and
anything that broke or is still open is collected in §5.

Source coefficients read at:
- SUNDIALS ARKODE `src/arkode/arkode_mri_tables.def` (github.com/LLNL/sundials, `main`)
- OrdinaryDiffEq.jl `lib/OrdinaryDiffEqMultirate/src/multirate_tableaus.jl` (SciML, `master`)

KPR problem transcribed from SUNDIALS `examples/arkode/C_serial/ark_kpr_mri.c`.

---

## 1. Method-by-method verification summary

| method | claimed q | internal consistency (Thm 3.4) | induced-slow order conds | order-3 coupling (Thm 3.9)¹ | Setup A order | Setup B order |
|---|---|---|---|---|---|---|
| ERK22a | 2 | PASS | PASS (≤2) | n/a — q<3 (value 1/8 ≠ 1/6, correct) | **2.02** | **2.02** |
| ERK22b | 2 | PASS | PASS (≤2) | n/a — q<3 (value 0 ≠ 1/6, correct) | **2.02** | **2.00** |
| ERK33a | 3 | PASS | PASS (≤3) | **PASS** (exactly 1/6) | **3.02** | **3.02** |
| ERK45a | 4 | PASS | PASS (≤4) | **PASS** (exactly 1/6) | **4.01** | **4.01** |
| IRK21a | 2 | PASS | PASS (≤2) | n/a — q<3 (value 0 ≠ 1/6, correct) | **2.00** | **1.95** |
| ESDIRK34a | 3 | PASS | PASS (≤3) | **PASS** (1/6, float) | 2.55 (stiff)² | **3.00** |

¹ The Thm 3.9 order-3 coupling condition was initially mis-transcribed (§5.1),
  reported the flagged as unverified, then **derived from the GARK structure and
  verified**: every method of order ≥3 satisfies `(Δc)ᵀ𝔄c = 1/6` (ERK33a and
  ERK45a exactly as `Fraction(1,6)`), and every order-2 method does not. The test
  now gates on this and includes a negative control. See §5.1.

² Setup A for ESDIRK34a is run at the stiff design point G=−100, where it shows
  **classical stiff order reduction** (2.55 at these H, climbing toward 3 as
  H→0). On a non-stiff slow problem it is a clean 3.00 (§3.2, §5.2). Setup B
  above is at G=−1 to isolate the coupling order from the reduction.

Bold = observed temporal convergence order, final pairwise `log2` ratio. Full
tables in §3 and in `results/convergence.md`.

`pytest` result: **46 passed, 1 skipped** (the skip is the order-4 coupling
conditions, deliberately not implemented — §5.4).

---

## 2. Coefficient cross-check: SUNDIALS vs OrdinaryDiffEq.jl

Script `scripts/crosscheck.py`, output in `scripts/crosscheck_output.txt`.

My `Gamma[k]` excludes the implicit endpoint (pulled into `gamma0`); SUNDIALS
`W`/`G` store the full coupling, so the diff compares SUNDIALS entries against
`full_gamma(k)` (which re-adds `gamma0`).

| method | storage | direct diff | result |
|---|---|---|---|
| ERK33a | exact rational | W0, W1, embedding | **AGREE, worst abs diff = 0** |
| ERK45a | exact rational | W0, W1, embedding | **AGREE, worst abs diff = 0** |
| ESDIRK34a | 34-digit float | G0 stage coupling | **AGREE, worst abs diff = 0** |
| ERK22a, ERK22b, IRK21a | ODE.jl literal | — | SUNDIALS builds these via `MRIStepCoupling_MIStoMRI(base_table)`, so there is **no literal array to diff**. Cross-validated instead by the symbolic order-condition suite (all pass). |

Notes:
- **ERK45a embedding uses the arXiv-corrected coefficients.** The SIAM-published
  embedding is wrong (flagged in the SUNDIALS source). Both ODE.jl and SUNDIALS
  carry the corrected values and they agree to 0.
- **ESDIRK34a is not exact-rational**: β ≈ 0.43586652… is a root of the DIRK3
  cubic and the derived entries are irrational. Stored as 34-digit floats
  exactly as both sources give them. Its stage coupling agrees to 0. The
  *embedding* is SUNDIALS-only (ODE.jl stores none, on a 7-stage+embedding layout
  against ODE.jl's 6-stage) and is **not carried at all**: mapping that layout onto
  the 6-stage representation yields an embedded method of order 1, not the declared
  p=2, and there is no second source to check a corrected mapping. It is dropped
  rather than shipped wrong (§5.6).
- **ESDIRK46a deliberately omitted.** SUNDIALS-only (no ODE.jl cross-check),
  order 4, and its 12-stage layout has a phantom empty stage row whose embedding
  indexing I could not confirm against a second source. Since order-4
  verification is out of scope (§5.4), including it would add unverifiable data.

---

## 3. Convergence study (KPR, analytic reference)

Reference is the **analytic** KPR solution `u=√(1+r), v=√(2+s)`, verified to
satisfy `y' = f_slow + f_fast` (test `test_kpr_exact_satisfies_ode`), so there is
no reference-integration error. Parameters: e=0.5, w=10, T=2, N∈{16,32,64,128,256}.

### 3.1 Setup A — exact fast, refine H (pure coupling order)

Inner solver is `scipy` DOP853 at rtol=atol=1e-13, so the inner error is
negligible and the measured slope is the coupling order.

| method | q | stiffness | final order | pairwise orders |
|---|---|---|---|---|
| ERK22a | 2 | G=−2 | 2.02 | 2.14 2.07 2.03 2.02 |
| ERK22b | 2 | G=−2 | 2.02 | 2.20 2.09 2.04 2.02 |
| ERK33a | 3 | G=−2 | 3.02 | 3.14 3.07 3.03 3.02 |
| ERK45a | 4 | G=−2 | 4.01 | 4.12 4.06 4.03 4.01 |
| IRK21a | 2 | G=−100 | 2.00 | 2.03 2.01 2.01 2.00 |
| ESDIRK34a | 3 | G=−100 | 2.55 | 2.11 2.22 2.38 2.55 (reduced, see §3.2) |

Plots: `figures/setupA_explicit.png`, `figures/setupA_implicit.png`.

Why explicit methods run at G=−2 rather than the G=−100 design point: with G=−100
the explicit-slow methods are unstable at the H used here, and the errors overflow
to ~1e19–1e24 until H·G drops inside the explicit stability region. That's the
expected behaviour (explicit treatment can't take a stiff slow operator), not a
bug, and it's exactly why the stiff design point is kept for the implicit methods.
See §5.3.

### 3.2 ESDIRK34a stiff order reduction

The induced tableau is order 3 *symbolically* (§1) and ESDIRK34a is a clean 3 on
a non-stiff slow problem. On the stiff slow problem its DIRK stages exhibit the
classical stage-order-related reduction, recovering toward 3 as H→0. This is the
phenomenon the plan itself predicts ("a method advertised as order 4 may show 2
on a stiff problem").

| slope stiffness | pairwise orders (N=16…512) | final |
|---|---|---|
| G=−1 | 2.98 2.99 2.99 3.00 3.00 | 3.00 |
| G=−10 | 2.64 2.77 2.87 2.93 2.96 | 2.96 |
| G=−30 | 2.35 2.52 2.68 2.81 2.90 | 2.90 |
| G=−100 | 2.11 2.22 2.38 2.55 2.72 | 2.72 |

The reduction is **independent of w** (identical curves for w=10 and w=100), so
it is a slow-stiffness effect, not a fast-oscillation coupling artefact.

### 3.3 Setup B — fixed M=16, matched inner, refine both

Observed order should be min(q_MRI, q_inner).

| method | q_MRI | inner (q) | stiffness | final order |
|---|---|---|---|---|
| ERK22a | 2 | rk2 (2) | G=−2 | 2.02 |
| ERK22b | 2 | rk2 (2) | G=−2 | 2.00 |
| ERK33a | 3 | rk3 (3) | G=−2 | 3.02 |
| ERK45a | 4 | rk4 (4) | G=−2 | 4.01 |
| IRK21a | 2 | rk2 (2) | G=−100 | 1.95 |
| ESDIRK34a | 3 | rk3 (3) | G=−1 | 3.00 |

Plot: `figures/setupB.png`. IRK21a shows a mild coarse-H droop (1.78→1.95) at
G=−100, converging to 2.

### 3.4 Negative control — ERK33a with forward-Euler inner

min(q_MRI, q_inner) = min(3, 1) = 1.

| method | inner | orders |
|---|---|---|
| ERK33a | euler | **1.00 1.00 1.00 1.00** |

The observed order collapses to exactly 1. This proves the harness can detect
order loss, which is what makes the order-2/3/4 positive results credible.

### 3.5 M-refinement plateau at fixed H

Fix H (N=64), refine M with the rk3 inner. Error must plateau at the Setup A
(exact-fast) coupling error for the same H.

| M | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| error | 3.76e-7 | 1.58e-7 | 1.55e-7 | 1.55e-7 | 1.55e-7 | 1.55e-7 | 1.55e-7 |

Setup A coupling error at N=64 is **1.552e-07** — the plateau matches to 3
figures. Plot: `figures/Msweep.png`. This is strong independent evidence the
forcing construction and the Δc scaling are correct.

### 3.6 The Δc scaling trap did not bite

Sandu writes Δc_i multiplying f_fast; SUNDIALS writes 1/Δc_i dividing the forcing
in physical time. The integrator uses Sandu's form directly. The degenerate-limit
tests confirm it:

| check | result |
|---|---|
| f_fast ≡ 0 → induced slow RK (all 6 methods) | agree to ≤ 4.4e-16 |
| f_slow ≡ 0 → exact fast-only ODE (all 6 methods) | agree to ≤ 4.8e-14 |

A backwards scaling factor would fail both; both pass at machine precision.

---

## 4. What was verified

- All six tableaux satisfy internal consistency (Thm 3.4) exactly.
- All six induce a slow Butcher tableau that satisfies the classical RK order
  conditions to the claimed order (exact symbolic check).
- The order-3 coupling condition (Thm 3.9, derived in §5.1) is satisfied by every
  order-≥3 method (ERK33a, ERK45a exactly 1/6) and by no order-2 method; gated in
  the suite with a negative control.
- ERK33a, ERK45a, ESDIRK34a stage coupling cross-checked entry-by-entry against
  SUNDIALS with zero disagreement; ERK45a embedding matches the arXiv correction.
- The reference integrator reproduces both degenerate limits at machine precision.
- Observed convergence orders match claimed orders in both Setup A and Setup B for
  the non-stiff (explicit) and implicit-at-appropriate-stiffness cases.
- The negative control and the M-plateau both behave exactly as theory requires.

---

## 5. Findings: resolved, surprising, and unresolved

### 5.1 The order-3 coupling condition (Thm 3.9): flagged → derived → verified
This one started as a failure and ended up the result I'm most confident in. How
it went:

**Flagged.** The first implementation computed `(Δc)ᵀ𝔄c` with 𝔄 = Γ̄ +
Σ_{k≥1} ζ_k Γ^k and got a value ≠ 1/6 for *every* method, including the proven
order-3 ones. Correctly concluded the formula was wrong, not the tableaux (the
independent induced-tableau order check passed), and reported it unasserted
rather than tuning anything.

**Derived.** Two bugs, and ζ_k was never one of them:
1. The base matrix must be the **cumulative** induced-Butcher form
   `𝒜_{i,j} = Σ_{l<i} γ̄_{l,j}` (the same relation as `induced_slow()`), not Γ̄
   itself (the row-difference form).
2. The ζ sum must start at **k=0**; the k=0 term (ζ_0 = 1/2) is the leading
   contribution, not optional.

`ζ_k = 1/((k+1)(k+2))` was correct all along, and it is a plain single integral —
the τ-average of the running integral of the coupling polynomial:
```
γ̃_{i,j}(x) = ∫₀ˣ γ_{i,j}(τ)dτ = Σ_k g^k_{i,j} x^{k+1}/(k+1)
∫₀¹ γ̃_{i,j}(τ)dτ = Σ_k g^k_{i,j}/((k+1)(k+2)) = Σ_k ζ_k g^k_{i,j}
```
The object is the GARK order-3 coupling condition `b^{f,T} A^{f,s} c^s = 1/6` in
the infinitesimal limit: **Δc is the fast weight vector b^f**, and
**𝔄_{i,j} is the fast–slow coupling A^{f,s} averaged over sub-interval i** — the
cumulative previous-interval contribution `Σ_{l<i} γ̄_{l,j}` plus the
within-interval running-integral average `Σ_k ζ_k g^k_{i,j}`.

**Verified** in exact `Fraction` arithmetic:

| method | q | value | vs 1/6 |
|---|---|---|---|
| ERK22a | 2 | 1/8 | ≠ (correct — q<3) |
| ERK22b | 2 | 0 | ≠ (correct — q<3) |
| IRK21a | 2 | 0 | ≠ (correct — q<3) |
| ERK33a | 3 | **exactly 1/6** | = |
| ESDIRK34a | 3 | 0.1666666666666666 (float tableau) | = |
| ERK45a | 4 | **exactly 1/6** | = |

Three rival forms were checked and all fail to separate the methods: Γ̄ with k≥1
(the original), Γ̄ with k≥0, and cumulative with k≥1. Only **cumulative + k≥0**
works. The test now gates on this (order-≥3 pass, order-2 must fail) and includes
a **negative control**: perturbing an ERK33a coupling entry by 1e-3 with the row
sum repaired (so internal consistency still holds) breaks the condition, proving
the test discriminates rather than being trivially satisfied by structure.

### 5.2 ESDIRK34a order reduction — expected, but worth stating
At the stiff design point ESDIRK34a shows ~2.5, not 3, at usable H. This is
genuine stiff order reduction (§3.2), not an error: it recovers to 3 as H→0 and is
clean at G=−1. Anyone reading the Setup A table without §3.2 would misread it as a
failing method.

### 5.3 Explicit methods are unstable at the stiff design point
Not a surprise in hindsight, but it forced the split of the convergence study by
method class (explicit at G=−2, implicit at G=−100). Worth flagging to Oxford
because it means a single "run all methods on the same problem" convergence demo
is not possible — the problem stiffness has to be matched to the method class.

### 5.4 Order-4 coupling conditions (Thm 3.10, 3.20a–e) — not implemented
Reconsidered after the order-3 derivation (§5.1) succeeded, since the same
structure — Δc as fast weights, 𝔄 as averaged fast–slow coupling — might make the
order-4 conditions derivable rather than transcribed. It does not carry over
cleanly: the order-3 condition is a single bilinear form with a single-integral
weight ζ_k, whereas the Thm 3.10 conditions are several nested-coupling trees
whose averaging weights involve **cross-terms between the cumulative and
within-sub-interval contributions** (not the single-integral ζ_k analogue), and 𝔄
is non-square so nested products need care about which stage space they act in.
Deriving those with the confidence the standing instruction demands was not
possible here, so the pytest stub is left skipped — **not guessed**. ERK45a's
order-4 behaviour is therefore verified *numerically* (Setup A 4.01, Setup B 4.01)
but not *symbolically*.

### 5.5 IRK21a coarse-H droop
Setup B shows 1.78 at the coarsest H before recovering to 1.95→2. Mild and
converging; noted for completeness.

### 5.6 The ESDIRK34a embedding: dropped, not shipped wrong
The stored ESDIRK34a embedding was wrong, and the way it was wrong is worth
recording. A first pass checked only the embedding row sum (row sum + endpoint =
last Δc), which passed. But that is necessary, not sufficient: the embedded induced
method the coefficients define is only order 1 — it misses b·c = 1/2 by exactly β
(0.4359) — instead of the declared p=2. ERK33a (order 2) and ERK45a (order 3) come
out exactly right as controls, so the check machinery is sound; ESDIRK34a genuinely
fails.

The cause is the column mapping from SUNDIALS' 8-row / 7-stage ESDIRK34a layout onto
this 6-stage representation. I could not resolve it, and SUNDIALS is the only source,
so there is nothing to cross-check a corrected mapping against. Rather than ship a
plausible-but-wrong embedding certified by an insufficient test, I dropped it
(`Gamma_emb=None`; the SUNDIALS coefficients stay in a code comment for anyone who
redoes the reconciliation). The tableau still declares p=2 as the intended embedded
order, with no embedding stored — the same as ERK22a/b and IRK21a.

The guard is now `test_embedding_order_conditions`, which runs the embedded induced
tableau through the classical order conditions up to p (and confirms it is not order
p+1, so the embedding is a genuine lower-order pair). It passes for ERK33a and ERK45a
and would have caught the ESDIRK34a bug directly, which the row-sum check did not.
Same lesson as §5.1: a check that everything passes is not a test.

---

## 6. What is explicitly NOT covered

- Order-4 coupling conditions (§5.4) — not derivable cleanly by the order-3 route.
- ESDIRK46a — omitted, SUNDIALS-only, no cross-check, order-4 (§2).
- Anything Firedrake / PDE / finite-element (separate task, `REPORT_FIREDRAKE.md`).
- Adaptivity, embedded error estimators (embeddings are stored but not exercised).
- Solve-coupled MRI, IMEX-MRI, MERK/MERB.

---

## 7. Reproduction

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"

pytest -q                        # 46 passed, 1 skipped
python scripts/crosscheck.py     # SUNDIALS vs OrdinaryDiffEq.jl -> ALL DIRECT COMPARISONS AGREE
python scripts/convergence.py    # writes results/convergence.{md,json}, figures/*.png
```

Environment used: Python 3.14, numpy 2.5.1, scipy 1.18.0, sympy 1.14.0,
matplotlib. All coefficients exact `sympy.Rational` except ESDIRK34a (34-digit
`sympy.Float`).

---

## 8. What I would want checked before this goes to Oxford

1. **The Thm 3.9 derivation (§5.1) — now closed.** The order-3 coupling condition
   is derived, verified (ERK33a and ERK45a exactly 1/6), gated in the test suite,
   and given a negative control. A reviewer with the paper open may still want to
   confirm the GARK-limit interpretation matches Sandu's exact statement, but the
   condition now separates order-≥3 from order-2 methods perfectly.
2. **The ESDIRK34a embedding.** It is SUNDIALS-only in this prototype. If Irksome
   wants the embedded pair, that row needs a second source or a re-derivation.
3. **The ERK22a/b/IRK21a values**, which I took from OrdinaryDiffEq.jl and
   validated only through the order-condition suite (SUNDIALS builds them via
   MIStoMRI). A direct check would mean implementing MIStoMRI — deferred.
4. **Parameter choices for the demo problem.** The explicit/implicit stiffness
   split (§5.3) is a defensible modelling choice, not the only one; worth a
   second opinion on whether G=−2 / G=−100 is the right pair to present.
