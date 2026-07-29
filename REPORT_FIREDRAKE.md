# MRI-GARK in Firedrake — prototype demo and work-precision report

Harsh Singh · PDE-side evidence for the Irksome multirate plan · **prototype, not a
merged Irksome feature**

Firedrake counterpart to `REPORT.md`. It drives the MRI-GARK stage loop manually
in Python (`fdemo/fdmri.py`) on top of Firedrake assembly, using the coupling
tableaux verified in `REPORT.md`. Purpose: test the cost argument (does multirate
cut implicit solves at matched accuracy) and answer the DG-vs-CG mass question.
Same standing rule: **the numbers are what actually ran; failures are stated.**

## 1. Environment

- Docker image `firedrakeproject/firedrake-vanilla-default:latest` (Irksome CI image)
- Firedrake at `/opt/firedrake`, Python 3.12; Irksome via `pip install irksome`
  → `/usr/local/lib/python3.12/dist-packages/irksome` (stage types: deriv, value,
  dirk, explicit, imex, **dirkimex**)
- The verified `mrigark` package (this repo) installed editable in the container

```bash
docker run -d --name fd -v $PWD:/work -w /work firedrakeproject/firedrake-vanilla-default:latest sleep infinity
docker exec fd /usr/bin/python3 -m pip install -q irksome
docker exec fd /usr/bin/python3 -m pip install -q -e /work --no-deps
docker exec fd /usr/bin/python3 /work/fdemo/mms_convergence.py   # convergence
docker exec fd /usr/bin/python3 /work/fdemo/workprecision.py     # MRI vs monolithic vs DIRK-IMEX
docker exec fd /usr/bin/python3 /work/fdemo/cost_study.py        # M-sweep + mass penalty
docker exec fd /usr/bin/python3 /work/fdemo/brusselator.py       # Brusselator demo
```

## 2. Orientation: Irksome source read (confirmed against installed source)

- `TimeStepper(F, method, t, dt, u0, **kwargs)` dispatches on `stage_type` through a
  flat if/elif chain (deriv/value/dirk/explicit/imex/dirkimex).
- Steppers expose `num_nonlinear_iterations`/`num_linear_iterations` and
  `solver.snes.getIterationNumber()`/`getLinearSolveIterations()` — the counters the
  cost study needs.
- `check_irksome_import_order()` (`irksome/ufl/deriv.py`) really throws
  `IrksomeImportOrderException: A UFL multifunction has already run` if Irksome is
  imported after any UFL multifunction. I hit it (lazy Irksome import inside a
  function, after the MRI driver had assembled forms) and fixed it by importing
  Irksome at module top — first-hand confirmation of the plan's §4.2 note.
- `MultistepTimeStepper.startup()` builds a nested `TimeStepper` on its own
  `startup_t`/`startup_dt` — the precedent for an inner fast integrator.

## 3. The prototype MRI driver

`fdemo/fdmri.py`: `FiredrakeMRI` orchestrates the stage loop keyed on the tableau
exactly as the numpy reference integrator. `M u' = R_slow + R_fast`; tendency
`k = M^{-1} R` via a lumped (diagonal) or consistent mass solve. Fast stages (Δc≠0)
run an explicit inner RK on the fast tendency plus a polynomial forcing built from
frozen slow tendencies; DIRK stages (Δc=0, γ0≠0) solve the slow operator
implicitly. Counters: `n_implicit_solves`, `n_nonlinear_its`, `n_linear_its`,
`n_mass_solves`, `n_fast_assembles`.

**Driver validation (scalar ODE, no spatial error):** on `y' = -a y` with fast≡0,
ERK33a-MRI gives observed order **3.05–3.21** down to 6.7e-7 — the explicit
fast-stage forcing path is correct.

## 4. Temporal convergence (manufactured solution)

Scalar reaction-diffusion on [0,1], u_exact = x(1-x)cos(t) (in CG2 ⇒ zero spatial
error). Split: slow = D u_xx + g_slow, fast = -λu + g_fast, λ=50 (the stiff fast
scale). Each operator's manufactured source is placed in its own sub-integrator
(§4.2 explains why).

### 4.1 Implicit-slow methods — clean

Refine H = T/N at fixed M=16:

| method | q | errors (N = 8,16,32,64) | observed order |
|---|---|---|---|
| IRK21a | 2 | — | **~2.1** (from `mms_convergence.py`) |
| ESDIRK34a | 3 | 2.75e-4, 3.10e-5, 3.23e-6, 3.50e-7 | **~3.0** (8.9×, 9.6×, 9.2× drops) |

### 4.2 Explicit-slow methods — an honest failure on stiff-reaction PDEs

ERK22a/33a/45a hit an **H-independent error floor ≈ 0.12·D** (order → ~0, error
flat across N = 32…256). Diagnosis, in order actually performed:
- Not a driver bug: the scalar-ODE test (§3) gives clean order 3.
- Not stability: with D→0 the error is ~1e-10; the floor is *proportional to D* and
  *flat in H* (measured err/D ≈ 0.12 for D ∈ {0.001, 0.002, 0.004}).
- **Mechanism:** explicit-slow methods carry the diffusion through the fast coupling.
  The **stiff reaction (λ=50) integrated by the explicit inner RK** pins the fast
  solution to a quasi-steady manifold offset by O(D/λ) from the true trajectory. The
  implicit-slow methods avoid it by solving the diffusion *separately* (DIRK),
  keeping it out of the stiff fast path.

This is exactly the "stiff fast component" failure the plan flags in §6.3, and its
resolution is the plan's own recommendation: an **implicit inner solver** (not
implemented in this prototype) or a non-stiff fast operator. Stated, not hidden.

## 5. Work-precision: MRI vs monolithic vs DIRK-IMEX

MMS problem, D=0.1, λ=50, CG2, mesh_n=16. Cost = **implicit solve count** (Docker
wall time is noisy; solve counts are the cost argument). MRI ESDIRK34a at macro
H=T/N, M=16 → fast step h=H/M; baselines at the fast step h (nsteps = N·M).

| method | error range | implicit solves (per N=8,16,32,64) | solves per unit time |
|---|---|---|---|
| **MRI ESDIRK34a** (H, M=16) | 2.75e-4 → 3.50e-7 (order 3) | 24, 48, 96, 192 | **3/H** |
| Monolithic RadauIIA(2) (h) | 1.26e-9 → 2.60e-12 | 128, 256, 512, 1024 | 1/h = M/H |
| DIRK-IMEX ARS(2,3,3) (h)¹ | **floors at 4.77e-4** | 256, 512, 1024, 2048 | 2/h = 2M/H |

MRI's implicit-solve count is `3` per macro-step; monolithic is `1` per fast step
(= M per macro-step); DIRK-IMEX is `2` per fast step (= 2M per macro-step). At the
same fast resolution (N=8, M=16), **MRI does 24 implicit solves vs 128 (monolithic)
vs 256 (DIRK-IMEX)** — a 5× and ~11× reduction in implicit solves.

**The honest reading — and it is nuanced:**
- The **implicit-solve-count reduction is real and measured** (§7 M-sweep makes it
  sharp: MRI's count is independent of M, the baselines' grow with M).
- But on this **linear** reaction, monolithic RadauIIA(2) is extraordinarily
  accurate (2.6e-12 at 1024 steps). At *matched accuracy* it needs very few steps,
  so the fewer-implicit-solves argument does **not** straightforwardly become a
  matched-accuracy win versus *monolithic*. This is precisely the plan's §6.1 point:
  "MRI beats monolithic implicit" is not the interesting claim.
- The interesting claim is **MRI vs DIRK-IMEX**, and here the comparison is
  **incomplete**: see footnote 1.

¹ **DIRK-IMEX caveat (bisected).** The *correctly* split form makes Irksome's
`dirkimex` `advance()` diverge (`ConvergenceError`, 50 nonlinear-iteration failure).
A 7-configuration bisection (`fdemo/dirkimex_bisect.py`) pins the trigger exactly —
and it is **not** what one would first guess:

| config | result |
|---|---|
| unsplit (both sources in `Fexp`) | converges |
| no source anywhere | converges |
| constant source in `Fimp` | converges |
| time-dependent source in `Fimp` **only** | **converges** |
| time-dependent source in `Fexp` **only** | **converges** |
| time-dependent source in **both** `Fimp` and `Fexp` | **diverges** |
| the above + trivial `ARS(1,1,1)` | **diverges** (structural) |

So it is neither "source in the implicit form" nor "time-dependence" — it is a
**time-dependent source in both the implicit and explicit residuals at once**, and
it survives to the trivial tableau (not an ARS(2,3,3) property). Not a solver
setting (ruled out: `snes_type` newtonls/ksponly, `ksp` preonly/gmres all fail
identically). This is *exactly* the configuration the correct MMS split needs
(each operator's manufactured source co-located with its operator), so the bug
**blocks** the clean split — and co-locating both sources in one form to dodge it
reintroduces the cross-integrator cancellation. The row above therefore uses
`Fimp = Dt + diffusion` with **both** sources in `Fexp`: it converges but its
accuracy is capped at 4.77e-4 by the diffusion-in-explicit artifact. DIRK-IMEX
**solve counts are trustworthy** (the point), but a clean matched-accuracy
MRI-vs-IMEX error curve was **not** obtained — the single biggest gap here, and now
a precise, reproducible question for the maintainer rather than a vague failure.

## 6. DG/lumped vs CG/consistent mass (a question I put to Oxford)

Timing `k = M^{-1} R_fast` per fast tendency, averaged over 200 reps:

| mesh_n | ndofs | lumped (diagonal) | consistent (CG solve) | ratio |
|---|---|---|---|---|
| 64 | 129 | 805 µs | 1083 µs | 1.35× |
| 256 | 513 | 806 µs | 1388 µs | 1.72× |
| 1024 | 2049 | 782 µs | 1213 µs | 1.55× |

On 1-D CG2 the CG mass penalty is **mild (~1.3–1.7×)**, not the order-of-magnitude
killer feared. Two honest caveats: (a) the absolute microseconds are dominated by
Python/assembly overhead (~800 µs floor), so the *mass-solve* fraction is small
here and the ratio understates the asymptotic penalty; (b) in 2-D/3-D the consistent
mass solve scales worse than the diagonal apply, so the penalty grows. The lumped
cost is correctly mesh-size-independent (a diagonal apply). Conclusion for a first
demo: **DG/lumped is the safe choice**, but on 1-D CG the penalty would not by
itself sink the demo.

## 7. M-sweep: where multirate starts to pay (N=16 fixed)

| M | error | MRI implicit solves | MRI fast assembles | DIRK-IMEX implicit solves (2·N·M) |
|---|---|---|---|---|
| 1 | 1.84e-5 | 48 | 144 | 32 |
| 2 | 2.99e-5 | 48 | 288 | 64 |
| 5 | 3.09e-5 | 48 | 720 | 160 |
| 10 | 3.10e-5 | 48 | 1440 | 320 |
| 20 | 3.10e-5 | 48 | 2880 | 640 |
| 50 | 3.10e-5 | 48 | 7200 | 1600 |

- **MRI implicit-solve count is flat at 48** (= 3 DIRK stages × 16 macro-steps),
  independent of M — the core structural advantage.
- DIRK-IMEX would need 2·N·M implicit solves, growing linearly. **Crossover at
  M ≈ 2** (48 < 32·M for M ≥ 2): beyond a ratio of 2, MRI does strictly fewer
  implicit solves, and the gap grows like M.
- The error plateaus at ≈ 3.1e-5 (the coupling error) for M ≥ 5 — refining the fast
  solver past M≈5 buys nothing, as the theory predicts.
- The cost that *does* grow with M is fast assembles (144 → 7200). MRI trades
  implicit solves for fast residual assembles; it pays when a solve is much more
  expensive than an assemble (the usual FE regime).

## 8. The Brusselator demo

`fdemo/brusselator.py`: 1-D reaction-diffusion-advection, fast = pointwise reaction,
slow = advection+diffusion, driven by ESDIRK34a-MRI (implicit slow, explicit inner
reaction), periodic CG1, lumped mass. Runs cleanly:

```
Brusselator ESDIRK34a-MRI  T=1.0 N=20 M=20
  implicit solves = 60, nonlinear its = 60, fast assembles = 3600
  final u range [0.7164, 1.0006]  v [2.8975, 3.2126]  w [1.9803, 1.9858]  no NaN
```

60 implicit solves = 3 DIRK stages × 20 macro-steps (independent of M=20). The slow
operator is linear (advection+diffusion), so each is one Newton iteration. This is
a feasibility demonstration — the dynamics are stable and physical; it is **not** a
validated-against-ARKODE quantitative match (that, and a work-precision study on the
Brusselator with a fine reference solution, are follow-on work).

## 9. Where this did not pay off / remains unverified

- **Explicit-slow MRI on stiff-reaction PDEs** (§4.2): does not converge with an
  explicit inner; needs an implicit inner solver.
- **A clean matched-accuracy MRI-vs-DIRK-IMEX curve** (§5 fn 1): Irksome `dirkimex`
  diverges when a time-dependent source sits in both `Fimp` and `Fexp` at once
  (bisected in `fdemo/dirkimex_bisect.py`) — exactly what the correct split needs.
  Solve counts are solid; the accuracy comparison is not. This is a one-line
  question for the maintainer (is simultaneous time-dependent forcing in both parts
  supported?), not a research problem.
- **The monolithic comparison** is, honestly, not where MRI wins on this linear
  problem — RadauIIA is too good. A problem where the fast part genuinely forces
  small steps *and* the slow implicit solve is expensive (a nonlinear or
  larger-3-D slow operator) is where the case must be made; not done here.
- **Brusselator quantitative validation** against ARKODE's shipped reference: not done.
- **DG (true discontinuous) elements**: only CG + lumped tested; DG not run.

## 10. Bottom line

- The MRI driver is **correct** (scalar-ODE order 3; implicit-slow MMS orders 2 and 3).
- The **implicit-solve-count advantage is real and measured**: MRI's count is
  independent of M; DIRK-IMEX's grows as 2M, monolithic's as M. Crossover at M ≈ 2,
  ~11× fewer implicit solves than DIRK-IMEX at M=16.
- **Does multirate pay off here?** For implicit-solve count, yes, clearly, for M ≳ 2.
  For *matched-accuracy wall-clock*, **not demonstrated** on this linear problem —
  monolithic RadauIIA is very strong, and the IMEX baseline that MRI should beat did
  not converge cleanly. So the strongest honest statement is: *MRI cuts implicit
  solves by ~M as claimed; translating that into a matched-accuracy win requires a
  problem where the fast part forces the step and the slow solve is expensive, plus a
  converging IMEX baseline — both are the immediate next tasks.*

**The strongest objection a reviewer could still raise:** the whole cost case rests
on implicit-solve *counts*, but the one baseline that would make the counts
meaningful at matched accuracy (DIRK-IMEX) did not converge in this setup, and the
demo problem (linear reaction, 1-D) is one where monolithic implicit is already
excellent. Until MRI is shown beating a *converging* DIRK-IMEX at matched accuracy
on a problem with a genuinely expensive slow solve, the numbers here establish
*feasibility and the solve-count structure*, not a performance win.
