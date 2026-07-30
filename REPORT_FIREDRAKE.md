# MRI-GARK in Firedrake: prototype demo and work-precision notes

Harsh Singh. This is the PDE side of the multirate work; it's a prototype, not a
merged Irksome feature.

Companion to `REPORT.md`. Here I drive the MRI-GARK stage loop by hand in Python
(`fdemo/fdmri.py`) on top of Firedrake assembly, reusing the tableaux verified in
`REPORT.md`. The two things I wanted to answer: does multirate actually cut
implicit solves at matched accuracy, and how bad is the CG mass matrix compared to
a lumped one. Everything below is measured; where something broke I've said so.

## 1. Environment

- Docker image `firedrakeproject/firedrake-vanilla-default:latest` (the image
  Irksome's CI uses)
- Firedrake at `/opt/firedrake`, Python 3.12; Irksome via `pip install irksome`
  → `/usr/local/lib/python3.12/dist-packages/irksome` (stage types: deriv, value,
  dirk, explicit, imex, dirkimex)
- The `mrigark` package from this repo, installed editable in the container

```bash
docker run -d --name fd -v $PWD:/work -w /work firedrakeproject/firedrake-vanilla-default:latest sleep infinity
docker exec fd /usr/bin/python3 -m pip install -q irksome
docker exec fd /usr/bin/python3 -m pip install -q -e /work --no-deps
docker exec fd /usr/bin/python3 /work/fdemo/mms_convergence.py   # convergence
docker exec fd /usr/bin/python3 /work/fdemo/workprecision.py     # MRI vs monolithic vs DIRK-IMEX
docker exec fd /usr/bin/python3 /work/fdemo/cost_study.py        # M-sweep + mass penalty
docker exec fd /usr/bin/python3 /work/fdemo/brusselator.py       # Brusselator demo
```

## 2. What I checked in the Irksome source

Read against the installed package, to make sure the plan's assumptions still hold:

- `TimeStepper(F, method, t, dt, u0, **kwargs)` dispatches on `stage_type` through a
  flat if/elif chain (deriv/value/dirk/explicit/imex/dirkimex).
- Steppers expose `num_nonlinear_iterations` / `num_linear_iterations`, plus
  `solver.snes.getIterationNumber()` and `getLinearSolveIterations()`. Those are the
  counters the cost study needs.
- `check_irksome_import_order()` in `irksome/ufl/deriv.py` does throw
  `IrksomeImportOrderException: A UFL multifunction has already run` if you import
  Irksome after any UFL multifunction. I walked straight into it (lazy `import
  irksome` inside a function, after the MRI driver had already assembled forms) and
  fixed it by importing at module top. So the plan's §4.2 note is real, not
  hypothetical.
- `MultistepTimeStepper.startup()` builds a nested `TimeStepper` on its own
  `startup_t`/`startup_dt`, which is the precedent for an inner fast integrator.

## 3. The prototype MRI driver

`fdemo/fdmri.py`, class `FiredrakeMRI`, runs the stage loop keyed on the tableau,
the same way the numpy reference integrator does. The problem is `M u' = R_slow +
R_fast`; the tendency `k = M^{-1} R` comes from a lumped (diagonal) or consistent
mass solve. Fast stages (Δc≠0) run an explicit inner RK on the fast tendency plus a
polynomial forcing built from the frozen slow tendencies; DIRK stages (Δc=0, γ0≠0)
solve the slow operator implicitly. It tracks `n_implicit_solves`,
`n_nonlinear_its`, `n_linear_its`, `n_mass_solves`, `n_fast_assembles`.

As a first sanity check I ran it on the scalar ODE `y' = -a y` with fast≡0 (no
spatial error at all). ERK33a-MRI gives order 3.05–3.21 down to 6.7e-7, so the
explicit fast-stage forcing path is doing the right thing.

## 4. Temporal convergence (manufactured solution)

Scalar reaction-diffusion on [0,1], `u_exact = x(1-x)cos(t)`, which sits exactly in
CG2 so the spatial error is zero and the slope I measure is purely temporal. Split:
slow = `D u_xx + g_slow`, fast = `-λu + g_fast`, with λ=50 as the stiff fast scale.
Each operator's manufactured source goes in its own sub-integrator; §4.2 says why
that matters.

### 4.1 Implicit-slow methods

These solve the diffusion implicitly (the DIRK stages) and integrate the stiff
reaction with the inner RK. Refining H = T/N at fixed M=16:

| method | q | errors (N = 8,16,32,64) | observed order |
|---|---|---|---|
| IRK21a | 2 | — | ~2.1 (from `mms_convergence.py`) |
| ESDIRK34a | 3 | 2.75e-4, 3.10e-5, 3.23e-6, 3.50e-7 | ~3.0 (8.9×, 9.6×, 9.2× drops) |

Both hit their design order, which is the main thing I wanted from the Firedrake
side before trusting the rest.

### 4.2 Explicit-slow methods don't converge on the stiff-reaction PDE

ERK22a/33a/45a hit an H-independent error floor of about 0.12·D (the order collapses
to ~0, and the error is flat across N = 32…256). I chased this down before believing
it:

What I actually measured:
- It isn't a driver bug — the scalar-ODE test in §3 gives a clean order 3.
- It isn't stability — with D→0 the error drops to ~1e-10.
- The floor is proportional to D and flat in H: err/D ≈ 0.12 for D ∈ {0.001, 0.002,
  0.004}, and the error is flat across N = 32…256.
- The implicit-slow methods don't show it at all.

Likely mechanism, and I want to be clear this part is *inferred, not verified*: the
explicit-slow methods carry the diffusion through the fast coupling, and the stiff
reaction (λ=50) integrated by the explicit inner RK holds the fast solution near a
quasi-steady manifold offset from the true trajectory. That picture predicts an
O(D/λ) error. The D half matches what I measured, and it also explains why the
implicit-slow methods are fine (they solve the diffusion in a separate DIRK stage,
so it never enters the stiff fast path). But I did **not** confirm the 1/λ half — a
λ-sweep would settle it, and I aborted that run for runtime. So treat O(D/λ) as a
hypothesis consistent with the evidence, not an established scaling.

The shape of it — a stiff fast component integrated explicitly — is the case the
plan warns about in §6.3. If the mechanism is right, the fix is the one the plan
already names: an implicit inner solver (this prototype doesn't have one yet) or a
fast operator that isn't stiff.

## 5. Work-precision: MRI vs monolithic vs DIRK-IMEX

Same MMS problem, D=0.1, λ=50, CG2, mesh_n=16. I'm counting implicit solves rather
than wall time — wall time in Docker on a laptop is too noisy to trust, and solve
counts are what the cost argument is actually about. MRI ESDIRK34a runs at macro
step H=T/N, M=16, so h=H/M; the baselines run at that fast step h (nsteps = N·M).

| method | error range | implicit solves (N=8,16,32,64) | solves per unit time |
|---|---|---|---|
| MRI ESDIRK34a (H, M=16) | 2.75e-4 → 3.50e-7 (order 3) | 24, 48, 96, 192 | 3/H |
| Monolithic RadauIIA(2) (h) | 1.26e-9 → 2.60e-12 | 128, 256, 512, 1024 | 1/h = M/H |
| DIRK-IMEX ARS(2,3,3) (h)¹ | floors at 4.77e-4 | 256, 512, 1024, 2048 | 2/h = 2M/H |

MRI does 3 implicit solves per macro-step; monolithic does 1 per fast step (M per
macro-step); DIRK-IMEX does 2 per fast step (2M per macro-step). At the same fast
resolution (N=8, M=16) that's 24 implicit solves for MRI against 128 for monolithic
and 256 for DIRK-IMEX — a 5× and roughly 11× reduction.

The reading is not as clean as I'd like, though:

- The solve-count reduction is real and measured (the M-sweep in §7 makes it sharp:
  MRI's count doesn't move with M, the baselines' grow with it).
- But on this *linear* reaction, monolithic RadauIIA(2) is extremely accurate
  (2.6e-12 at 1024 steps). At matched accuracy it needs very few steps, so fewer
  implicit solves doesn't automatically turn into a win over monolithic. That's the
  plan's §6.1 point — "MRI beats monolithic implicit" was never the interesting
  claim.
- The claim that matters is MRI vs DIRK-IMEX, and that comparison is incomplete. See
  the footnote.

¹ **On the DIRK-IMEX baseline.** The correctly-split form makes Irksome's `dirkimex`
`advance()` diverge (`ConvergenceError` after 50 nonlinear iterations). I bisected it
across seven configurations (`fdemo/dirkimex_bisect.py`), and the trigger isn't the
obvious one:

| config | result |
|---|---|
| unsplit (both sources in `Fexp`) | converges |
| no source anywhere | converges |
| constant source in `Fimp` | converges |
| time-dependent source in `Fimp` only | converges |
| time-dependent source in `Fexp` only | converges |
| time-dependent source in both `Fimp` and `Fexp` | diverges |
| the above + trivial `ARS(1,1,1)` | diverges (structural) |

So it's not "a source in the implicit form" and it's not "time-dependence" on its
own. It's a time-dependent source in *both* the implicit and explicit residuals at
the same time, and it survives down to the trivial tableau, so it's not something
peculiar to ARS(2,3,3). Not a solver setting either — newtonls/ksponly and
preonly/gmres all fail the same way. The catch is that this is precisely what a
manufactured-solution split wants (each operator's forcing next to its operator), so
the bug blocks the clean split, and folding both sources into one form to get around
it just brings back the cross-integrator cancellation. The row above therefore keeps
`Fimp = Dt + diffusion` and puts both sources in `Fexp`: that converges, but its
accuracy is capped at 4.77e-4 by the diffusion-in-explicit artifact. So I trust the
DIRK-IMEX solve counts (which is what the baseline is for), but I did not get a clean
matched-accuracy MRI-vs-IMEX error curve. That's the biggest hole in this report,
and it's now a specific, reproducible question for the maintainer rather than a
shrug.

## 6. DG/lumped vs CG/consistent mass

This was one of the questions I put to Oxford. Timing `k = M^{-1} R_fast` per fast
tendency, averaged over 200 reps:

| mesh_n | ndofs | lumped (diagonal) | consistent (CG solve) | ratio |
|---|---|---|---|---|
| 64 | 129 | 805 µs | 1083 µs | 1.35× |
| 256 | 513 | 806 µs | 1388 µs | 1.72× |
| 1024 | 2049 | 782 µs | 1213 µs | 1.55× |

On 1-D CG2 the CG penalty is mild, about 1.3–1.7×, not the order-of-magnitude hit I
was braced for. Two caveats worth stating: the absolute microseconds are dominated
by Python/assembly overhead (there's an ~800 µs floor), so the mass-solve fraction is
small here and the ratio probably understates the real penalty; and in 2-D/3-D the
consistent solve scales worse than a diagonal apply, so the gap widens. The lumped
cost is flat in mesh size, as it should be for a diagonal apply. For a first demo I'd
still reach for DG or lumped mass, but on 1-D CG the penalty on its own wouldn't sink
it.

## 7. M-sweep: where multirate starts to pay (N=16 fixed)

| M | error | MRI implicit solves | MRI fast assembles | DIRK-IMEX implicit solves (2·N·M) |
|---|---|---|---|---|
| 1 | 1.84e-5 | 48 | 144 | 32 |
| 2 | 2.99e-5 | 48 | 288 | 64 |
| 5 | 3.09e-5 | 48 | 720 | 160 |
| 10 | 3.10e-5 | 48 | 1440 | 320 |
| 20 | 3.10e-5 | 48 | 2880 | 640 |
| 50 | 3.10e-5 | 48 | 7200 | 1600 |

- MRI's implicit-solve count sits at 48 (3 DIRK stages × 16 macro-steps) for every M.
  That flatness is the whole structural advantage.
- DIRK-IMEX would need 2·N·M, which grows linearly. The crossover is around M ≈ 2
  (48 < 32·M once M ≥ 2); past that MRI does strictly fewer implicit solves and the
  gap widens like M.
- The error plateaus at ≈ 3.1e-5 (the coupling error) once M ≥ 5, so pushing the
  inner solver past M≈5 buys nothing — which is what the theory says should happen.
- The cost that does grow with M is fast assembles (144 → 7200). MRI is trading
  implicit solves for fast residual assembles, so it pays off when a solve costs a lot
  more than an assemble, which is the usual finite-element situation.

## 8. The Brusselator demo

`fdemo/brusselator.py`: 1-D reaction-diffusion-advection, fast = pointwise reaction,
slow = advection+diffusion, run with ESDIRK34a-MRI (implicit slow, explicit inner
reaction) on periodic CG1 with lumped mass. It runs:

```
Brusselator ESDIRK34a-MRI  T=1.0 N=20 M=20
  implicit solves = 60, nonlinear its = 60, fast assembles = 3600
  final u range [0.7164, 1.0006]  v [2.8975, 3.2126]  w [1.9803, 1.9858]  no NaN
```

60 implicit solves is 3 DIRK stages × 20 macro-steps, independent of M=20. The slow
operator is linear (advection+diffusion) so each solve is a single Newton iteration.
This is a feasibility check — the dynamics are stable and physical — but it's not yet
a quantitative match against ARKODE's shipped reference. That, plus a proper
work-precision study on the Brusselator with a fine reference solution, is follow-on
work.

## 9. Where it didn't pay off, and what's still open

- Explicit-slow MRI on the stiff-reaction PDE (§4.2): doesn't converge with an
  explicit inner solver. The measured facts are err ∝ D and flat in H; the O(D/λ)
  manifold mechanism (and so the "use an implicit inner" fix) is inferred, and the
  λ-sweep that would confirm it wasn't run.
- A clean matched-accuracy MRI-vs-DIRK-IMEX curve (§5, footnote): Irksome `dirkimex`
  diverges when a time-dependent source is in both `Fimp` and `Fexp` at once, which
  is exactly the split I need. Solve counts are solid, the accuracy comparison isn't.
  This looks like a one-line question for the maintainer (is simultaneous
  time-dependent forcing in both parts meant to work?), not a research problem.
- The monolithic comparison isn't where MRI wins on this problem; RadauIIA is just too
  good on a linear reaction. Making the case really needs a problem where the fast
  part forces the step *and* the slow implicit solve is expensive (nonlinear, or a
  bigger 3-D operator). Not done here.
- No quantitative Brusselator validation against ARKODE.
- Only CG + lumped tested; true DG elements not run.

## 10. Bottom line

The driver is correct — order 3 on the scalar ODE, orders 2 and 3 on the
implicit-slow MMS. The implicit-solve-count advantage is real and measured: MRI's
count doesn't depend on M, DIRK-IMEX grows as 2M, monolithic as M, crossover around
M ≈ 2, about 11× fewer solves than DIRK-IMEX at M=16.

So, does multirate pay off here? For implicit-solve count, clearly yes for M ≳ 2. For
a matched-accuracy wall-clock win I can't claim it on this problem: monolithic
RadauIIA is very strong, and the IMEX baseline MRI is supposed to beat didn't
converge cleanly. The honest summary is that MRI cuts implicit solves by roughly M as
advertised, but turning that into a matched-accuracy win needs a problem where the
fast part forces the step size and the slow solve is genuinely expensive, plus a
DIRK-IMEX baseline that converges. Both are the immediate next steps.

The strongest objection a reviewer could still make: the whole cost case leans on
solve *counts*, and the one baseline that would make the counts meaningful at matched
accuracy (DIRK-IMEX) didn't converge in this setup, on a problem (linear reaction,
1-D) where monolithic implicit is already excellent. Until MRI beats a converging
DIRK-IMEX at matched accuracy on a problem with a genuinely expensive slow solve,
what's here shows feasibility and the solve-count structure, not a performance win.
