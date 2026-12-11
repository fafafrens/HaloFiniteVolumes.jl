# HaloFiniteVolumes: the model contract 

This note was written while the kernel was part of GrossiSolver. Paths such as `src/models/…`,
`src/matrici_…`, `src/generate_frame_master.nb`, `test/test_dnmr_…`, `test/legacy/…` and the driver
`relativistic_hydro_Tmu_viscous_2d_ft.jl` are in that repository; the kernel is `src/HaloFiniteVolumes.jl`
here, with `test/test_toolkit.jl` and `test/test_kernel_linear.jl`.

Status: 2026-11-28. The toolkit, the contract, the kernel and the first model exist in
`src/HaloFiniteVolumes.jl` and `src/models/DNMRMilne2D.jl`, and the Milne driver
runs on them (2026-11-30). Sections 2-3 are the original design, 4-4d what implementing it
changed. **The contract as it stands is section 4e, with the change of section 4f** (no volume
factor); the `Coupled` pair and the two `…Part` types of sections 2 and 4b-4c no longer exist. The kernel started as a
submodule of GrossiSolver and became this package on 2026-12-11.

The aim is to write the scheme of `relativistic_hydro_Tmu_viscous_2d_ft.jl` once, so that the
2-D Milne system, the only-T system and the radial background of FluidPerturbations.jl are
three *models* on one *kernel*. This page fixes what a model must provide and what the kernel
does with it. Everything not on this page (reconstruction, threads, linear perturbations,
sectors) is deliberately left out of the first version.

## 1. The equations the contract assumes

Primitives `q` (NQ fields), dissipative fields `W` (NW fields), D space dimensions.

Conserved rows:

$$
\partial_t C + \partial_i F^i + S_C = 0, \qquad
C = C_0(q) + C_1(q, W), \quad F^i = F_0^i(q) + F_1^i(q, W), \quad S_C = S_{C,0}(q) + S_{C,1}(q, W)
$$

Dissipative rows:

$$
H\,\partial_t W + E_t\,\partial_t q + a^i\,\partial_i W + B^i\,\partial_i q + S_W = 0
$$

Sources are on the left, as in the generated files. The index-0 pieces belong to the
*conservative part* and never see `W`. The index-1 pieces and the whole second equation belong
to the *non-conservative part*.

`H` and `a^i` may be vectors (acting entry-wise) or matrices. In every system we have today
they are vectors: each dissipative field is advected with the flow and has its own relaxation
time, and all coupling between sectors goes through `q`.

## 2. What a model provides

All functions are pure and return static arrays. They are declared in the kernel module and
are **not exported**; a model extends them with a qualified name (`HFV.flux(c::MyModel, ...)`).

```julia
abstract type ConservativePart{NQ}    end
abstract type NonConservativePart{NW} end
struct Coupled{C,R}; cons::C; relax::R; end          # relax may be `nothing`

# conservative part
conserved(c, q, par)                 -> SVector{NQ}        # C0            required
conserved_jacobian(c, q, par)        -> SMatrix{NQ,NQ}     # dC0/dq        required
flux(c, q, par, dim)                 -> SVector{NQ}        # F0            required
source(c, q, par)                    -> SVector{NQ}        # S_C0          default: zero

# non-conservative part
local_terms(r, q, W, par)            -> (; H, Et, S, SC)   # H, S required; Et, SC may be `nothing`
directional_terms(r, q, W, par, dim) -> (; a, B, F)        # a, B required; F may be `nothing`
conserved_correction(r, q, W, par)   -> SVector{NQ}        # C1            default: zero
correction_jacobians(r, q, W, par)   -> (dC1/dq, dC1/dW)   # default: automatic differentiation of C1

# on the pair
closure(sys, q, x, t)                -> par                # default: ()
max_speed(sys, q, W, par, dim)       -> Real               # default: 1 (light cone)
admissible(sys, q)                   -> Bool               # default: true
fallback_state(sys, U, W, seed)      -> q                  # default: error
```

Counts: an ideal model needs 3 functions, a simple coupled one 5, the DNMR Milne system 11.

Notes on individual entries:

- `closure` is the only place the equation of state, the transport model and any explicit
  dependence on position or time enter. Milne's proper time is passed through it.
- `conserved_correction` is general in `q` and `W`. A model whose correction is linear,
  `C1 = K(q) W` (all of ours), may supply only `K`; a helper fills in the general functions.
- The default of `correction_jacobians` is correct only if the `q`-dependence does not pass
  through a precomputed `par`. Generated models override it.
- `max_speed` belongs to the pair because it is a property of the coupled system. An acausal
  state should be reported by the model, not silently capped.

## 3. What the kernel does

With $J = \partial C/\partial q$ and $K = \partial C/\partial W$ (both parts summed),
$\tilde E = H^{-1} E_t$ and $G = J - K \tilde E$:

- **Recovery.** Newton on $C_0(q) + C_1(q, W) = U$ at fixed `W`, Jacobian `J`, warm-started
  from the previous primitives, backtracking on `admissible`, `fallback_state` when `U` is not
  invertible.
- **Face, conserved rows.** Rusanov: $\hat F = \tfrac12(F_L + F_R) - \tfrac12\alpha\,(C_R - C_L)$,
  $\alpha$ the larger `max_speed` of the two sides.
- **Face, dissipative rows.** Blocks at the midpoint state:
  $r_q = F_R - F_L$, $r_W = a\,\Delta W + B\,\Delta q$, $b = H^{-1} r_W$, $z = G^{-1}(r_q - K b)$,
  $N = b - \tilde E z$; the two neighbours receive $D^\mp = \tfrac12 (N \mp \alpha\,\Delta W)$.
- **Cell.** The same reduction with $(S_C, S_W)$ in place of $(r_q, r_W)$ gives the local source
  of `W`; $S_C$ goes to the conserved rows.

If `Et` and the corrections are `nothing`, the linear solve is skipped by dispatch and
$N = H^{-1} r_W$.

The kernel guarantees one `closure` call per cell and one per face, no allocation in the
right-hand side, and a `check_model(sys)` that verifies sizes, the Jacobians against finite
differences and `max_speed` against the eigenvalues of the assembled pencil.

## 4. Choices

Decided (Eduardo, 2026-11-28):

1. **$r_q$ is the flux difference.** The conserved rows are exact derivatives, so their part of
   the path integral is $F_R - F_L$: no flux Jacobians, and the Rusanov fluxes are reused. In
   the present Milne driver the generated blocks are normalised without $\sqrt{-g}$, so the
   input is $(F_R - F_L)/t$; checked numerically, $A^{qq}\Delta q + A^{qW}\Delta W = \Delta F/t$
   up to a relative $O(\Delta^2)$. In the kernel `C` and `F` both carry $\sqrt{-g}$ and no
   division appears. The driver keeps the midpoint form behind `flux_difference = false`, which
   reproduces the previous results bit for bit. Measured difference of the two forms:
   $\partial_t W$ converges like $\Delta x^2$ (`test/test_flux_difference.jl`), and a Gaussian
   64×64 run from $t=5$ to $10$ differs by at most $2\cdot10^{-6}$ in the primitives and
   $2\cdot10^{-4}$ in `W` (relative to the field maximum), at the same cost.
2. **`H` and `a` are diagonal static matrices**, `Diagonal(SVector)`. The kernel only ever
   multiplies by them, so a model with genuine cross terms returns a full `SMatrix` and nothing
   else changes. Verified diagonal in `src/matrici_shur_general.jl`
   (`AxWW[k,k] = tau_k qx`, `Hm1[k] = 1/(gamma tau_k)`); to be confirmed for the radial matrices.

Deferred:

3. **Additive split of the flux and sources.** The notebook export must emit the ideal part
   (`W = 0`) and the remainder separately. Until it does, the first model module returns the
   full flux from the non-conservative part and zero from the conservative one.

Default taken until someone objects:

4. **Position argument.** `closure(sys, q, x, t)` receives the cell centre for cell calls and
   the face centre for face calls. A Cartesian model ignores it; the radial model needs it
   (face area $\tau r$, zero on the axis).

## 4b. What implementing the first model changed (2026-11-28)

The contract in section 2 is the *part-level* form (a conservative and a non-conservative part,
added together). Writing the first model against it showed that the kernel should program
against a *system-level* form, of which the additive pair is one implementation:

- `HaloFiniteVolumes.NonConservativeSystem{NQ,NW,D}` is the abstract type the kernel sees. Its functions take
  `(sys, q, W, par)`: `closure`, `conserved`, `conserved_jacobian`, `flux`, `time_blocks`
  (`Hm1`, `E = H⁻¹Eₜ`, `K`), `space_rows` (`a`, `B`), `sources` (`SC`, `SW`), and the hooks
  `max_speed`, `admissible`, `recovery_seed`, `fallback_state`. `Coupled(cons, relax)` with the
  additive defaults will be a subtype, added with the kernel.
- **Volume factor.** The conserved equation is `∂ₜ(V C) + ∂ᵢFⁱ + S_C = 0` with
  `volume_factor(sys, x, t)` and `volume_rate` (`V = t`, `∂ₜV = 1` in Milne). `conserved`
  returns the density per unit `V`, `flux` includes its area factor. The kernel recovers from
  `u/V` and feeds the Schur reduction with `(F_R − F_L)/V`.
- **Two quantities are derived, not supplied.** Checked to rounding on the generated code:
  `G = ∂C/∂q − K E`, and the quasilinear source of the conserved rows is
  `S_q = (S_C + C ∂ₜV)/V`. The kernel always calls the general functions
  `schur_complement(sys, tb, q, W, par)` and `quasilinear_source(sys, src, C, V, dV)`; a model
  that has either in closed form opts in by defining the function for its own type (the bridge
  does, which also keeps it bit-identical to the driver). The kernel never inspects what a
  model returns beyond the documented fields.
- **`par` carries the front speed.** The closure appends the rest-frame front speed² to the
  parameter tuple, so `max_speed` is free wherever `par` is cached.
- `check_model` and `characteristic_speeds` exist and are used by `test/test_dnmr_model.jl`.

The first model is `src/models/DNMRMilne2D.jl`, a bridge over the generated routines.

### Defect found and fixed in `src/matrici_shur_general.jl` (2026-11-28)

The symmetry test of the model showed that the **π^xy row was not symmetric under x ↔ y**: at
rest `AxWq[π^xy, q_y] = 2η` while `AyWq[π^xy, q_x] = 0`, and the π^xy row of `E` likewise.

**Cause.** In `generate_matrici_shur_general.nb` the shear projector is

    del4index = 1/2 transpose[deldel, {1,3,2,4}] + 1/2 transpose[deldel, {1,4,2,3}] - 1/3 deldel

with `deldel = Δ^{μν}Δ^{αβ}`. diffgeo.m's `transpose[t, {i1, i2, …}]` puts index `i1` of `t`
*into the first position*, `i2` into the second, … — the inverse of the built-in `Transpose`.
Under that convention `{1,4,2,3}` gives `Δ^{μα}Δ^{βν}`, the same tensor as the first term, so
the projector came out as `Δ^{μα}Δ^{νβ} − ⅓Δ^{μν}Δ^{αβ}`, not symmetrised in `(α, β)`. The
shear tensor was then `∇^μu^ν` minus its trace, and the π^xy equation contained `2η ∂ₓu_y`
instead of `η (∂ₓu_y + ∂_y u_x)`.

**Fix.** The second index list is `{1,3,4,2}` (`Δ^{μβ}Δ^{να}`); one token in the notebook. The
radial notebook and the later redefinition in the only-T notebook already had it. The notebook
was run headless with the Wolfram kernel: unmodified it reproduces the previously committed
`matrici_shur_general.jl` byte for byte, and with the fix it changes `AxWq[3,2:3]`,
`AyWq[3,2:3]`, `E[3,2:3]`, the entries of `G` that depend on them and `c[4]` (the transverse
shear speed², `2η/(τ_π w)` → `η/(τ_π w)`).

**Before and after**, on the generated blocks (IdealQCD, Cτ = 0.2):

| | before | after |
|---|---|---|
| speeds at rest along x | ±0.894, ±0.632, ±0.447, 0⁴ | ±0.894, ±0.447, ±0.447, 0⁴ |
| speeds at rest along y | ±0.894, ±0.447, 0⁶ | ±0.894, ±0.447, ±0.447, 0⁴ |
| largest imaginary part of a speed, random states with W ~ 0.05 p | 0.10 | 3·10⁻¹⁶ |
| x ↔ y mirror of the spectrum | broken | exact |

The old system was not hyperbolic for `π^xx − π^yy > 0` (`λ² ≈ −0.19 (π^xx − π^yy)/w` along y
at rest). On Glauber events the effect on observables is small, because without δf the shear
stress acts only through the flow: for a central and a b = 8 fm Pb+Pb event the thermal π⁺ and
proton yields are unchanged and their integrated v₂ moves by at most 0.6%.

Still open: `src/matrici_shur.jl` (the older, μ-independent-pressure matrices used by
`relativistic_hydro_Tmu_viscous_2d.jl` and two examples) has the same asymmetry and was not
regenerated. `viscous_hydro_2d_perturbations.nb` in FluidPerturbations.jl contains the index
list `{1,4,2,3}` and should be checked.

**The speed bound is not strict away from equilibrium.** Independent of the above: `max_speed`
is the equilibrium front speed, boosted, and is exact in equilibrium at any flow velocity.
With dissipative fields the fastest characteristic moves linearly with `W` and exceeds the
bound in about half of random states, by up to 2% at `W ~ 0.05 p` and 16% at `W ~ 0.2 p`.

## 4c. The kernel (2026-11-28)

`HaloFiniteVolumes` now contains the generic solver: `allocate`, `rhs!`, `recover_primitives!`,
`max_dt`, `ssprk2_step!`, and `Coupled(cons, relax; dims)` with the part-level functions of
section 2. What was settled while writing it:

- **Geometry is HaloArrays' `CellGeometry`** (`cell_geometry(grid, axes; system)`), not a type
  of the kernel. The model's position `x` is `cell_center` or `face_center`; the conserved rows
  are updated with `face_area / cell_volume`, the non-conservative rows with `1 / cell_width`.
  The coordinate metric (the `r` of cylindrical coordinates) is therefore HaloArrays' job and
  the model's `volume_factor` only carries what the grid does not know (`t` in Milne).
  Angular directions of a curvilinear grid still need the metric scale factor in the
  non-conservative rows; radial directions do not.
- **Only the flux-difference form** exists in the kernel: the contract has no flux Jacobians.
- **The recovery evaluates the closure before the residual** at each trial state and keeps it
  when the trial is accepted, so `conserved(sys, q, W, par)` may use `par`. The number of
  closure calls is unchanged (one per accepted Newton step).
- **Field names** come from the model (`conserved_names`, `dissipative_names`,
  `primitive_names`, `parameter_names`), with `(:c1, …)` style defaults.
- **Defaults of the parts are untyped in `q`, `W`**, so a model's own method is always more
  specific (the first user-style model hit an ambiguity otherwise).

Tests:

- `test/test_kernel_dnmr.jl`: the kernel with `DNMRMilne2D.Model` against the hand-written
  driver, one right-hand side and 25 SSP-RK2 steps, `==` on every interior value, the
  primitives, the cached parameters and every time step; no allocation. The kernel's
  right-hand side costs about 1.08 times the driver's (the closure also computes the front
  speed at faces, and the widths are read from the geometry).
- `test/test_kernel_coupled.jl` (now `test/test_kernel_linear.jl`, see 4e): a linear system in one dimension with periodic boundaries,
  built as `Coupled(Advection, Relaxation)`, with the relaxing field in the conserved density
  and `∂ₜρ` in the relaxation row. Every Fourier mode is an exact solution; both sectors
  converge at order 0.99, and `ρ + κσ` is conserved to rounding. It runs on the defaults:
  empty closure, no cache, assembled Schur complement, derived source, light-cone speed.

Not yet in the kernel: a purely conservative system (`NW = 0`), skipping the linear solve when
`Et` and `K` vanish, reconstruction, threads. The driver still has its own sweeps; replacing
them by the kernel is the next step.

## 4d. The driver runs on the kernel (2026-11-30)

`relativistic_hydro_Tmu_viscous_2d_ft.jl` no longer contains a solver. `run_milne_2d` and
`run_milne_2d_ode` build `DNMRMilne2D.Model(fluid)`, allocate with `HFV.allocate`, and call
`HFV.ssprk2_step!` or `HFV.rhs!`; the file keeps the initial conditions, diagnostics, the
freeze-out surface, the run functions and the plots (about 840 lines before, 528 now). The
generated routines are no longer included into `Main`; they live inside the model module.
`cons_from_prim` is the model's and is imported by the driver for the initial conditions.

The hand-written sweeps moved verbatim to `test/legacy/milne_sweeps.jl`. They are the reference
of `test_kernel_dnmr.jl` and `test_dnmr_model.jl`, and carry the midpoint-versus-flux-difference
switch that `test_flux_difference.jl` measures; the run functions lost that keyword, since the
kernel has only the flux-difference form.

Checked against the run functions as they were: with grid spacings that are powers of two the
results are identical, including the freeze-out surface and the OrdinaryDiffEq run (state,
primitives, history, snapshots, number of surface elements, `Σ dΣ_τ`); with `dx = 0.3 fm/ħc`
they agree to `2·10⁻¹⁴`, because the kernel divides by HaloArrays' cell widths and volumes
where the old code divided by `dx`.

## 4e. Two kinds of system, nothing else (2026-11-30)

The two-piece construction (`ConservativePart`, `NonConservativePart`, `Coupled`) was removed.
It presented the two halves as equal partners, which they are not: conservation laws are a
closed system by themselves, the non-conservative rows are not (every coefficient depends on
`q`). The module now has exactly two abstract types, and a model is a struct that subtypes one
of them.

**`ConservativeSystem{NQ,D}`** — $\partial_t(V C) + \partial_i F^i + S_C = 0$

| function | returns | |
|---|---|---|
| `conserved(sys, q, par)` | `SVector{NQ}` | required |
| `conserved_jacobian(sys, q, par)` | `SMatrix{NQ,NQ}` | required |
| `flux(sys, q, par, dim)` | `SVector{NQ}` | required |
| `source(sys, q, par)` | `SVector{NQ}` | default zero |
| `max_speed(sys, q, par, dim)` | `Real` | default 1 |
| `fallback_state(sys, U, seed)` | `q` or `nothing` | default `nothing` |

**`NonConservativeSystem{NQ,NW,D}`** — the same, coupled to
$H\,\partial_t W + E_t\,\partial_t q + a^i\,\partial_i W + B^i\,\partial_i q + S_W = 0$

| function | returns | |
|---|---|---|
| `conserved(sys, q, W, par)` | `SVector{NQ}` | required |
| `conserved_jacobian(sys, q, W, par)` | `SMatrix{NQ,NQ}` | required |
| `flux(sys, q, W, par, dim)` | `SVector{NQ}` | required |
| `time_blocks(sys, q, W, par)` | `(; Hm1, E, K)` | required |
| `space_rows(sys, q, W, par, dim)` | `(; a, B)` | required |
| `sources(sys, q, W, par)` | `(; SC, SW)` | required |
| `max_speed(sys, q, W, par, dim)` | `Real` | default 1 |
| `fallback_state(sys, U, W, seed)` | `q` or `nothing` | default `nothing` |
| `schur_complement(sys, tb, q, W, par)` | `SMatrix{NQ,NQ}` | general method assembles it; opt in to override |
| `quasilinear_source(sys, src, C, V, dV)` | `SVector{NQ}` | general method derives it; opt in to override |

**Shared by both:** `closure(sys, q, x, t)` (default `()`), `volume_factor`, `volume_rate`,
`admissible`, `recovery_seed`, and the field names `conserved_names`, `primitive_names`,
`parameter_names` (plus `dissipative_names` for the second kind).

The kernel has one `allocate`, `rhs!`, `recover_primitives!`, `max_dt` and `check_model` per
kind, and one `ssprk2_step!` for both. For a conservative system the state `u` is the grid of
densities itself; for a non-conservative one it has the two parts `u.c` and `u.w`.

**Building on a conservative system is ordinary delegation**, written in the model:

```julia
struct RelaxingAdvection <: HFV.NonConservativeSystem{1,1,1}
    ideal::Advection                      # a ConservativeSystem
    ...
end
HFV.flux(r::RelaxingAdvection, q, W, par, dim) = HFV.flux(r.ideal, q, par, dim)
```

`test/test_kernel_linear.jl` does exactly this. The advection runs alone (first order to the
exact solution, total conserved to rounding), the relaxing system built on it converges at
first order in both sectors, and with the couplings switched off its conserved row reproduces
the advection alone bit for bit. A generated model such as `DNMRMilne2D.Model` is written
whole and needs none of it.

What this replaces in the plan: ideal hydrodynamics is now simply a `ConservativeSystem`, so the
separate ideal finite-volume file of the package can go in the clean-up; "sectors as separate
parts" would be models holding models, with no new machinery in the kernel.

## 4f. No geometry in the kernel (2026-12-10)

`volume_factor`, `volume_rate` and `quasilinear_source` were removed. The kernel solves

$$
\partial_t C + \partial_i F^i + S_C = 0, \qquad
H\,\partial_t W + E_t\,\partial_t q + a^i\,\partial_i W + B^i\,\partial_i q + S_W = 0 ,
$$

and nothing else. `C`, `F`, the blocks and the sources may depend on position and time through
`par` (the closure receives `x` and `t`). A metric factor is part of them: for Milne the
generated `conserved` returns $t\,(T^{00},T^{0x},T^{0y},N^0)$, and `J`, `K`, `G` carry the same
factor. All the geometry is in `src/generate_frame_master.nb`, which writes the file the model
includes.

What changes in section 4e:

- **`sources` returns `(; SC, Sq, SW)`.** `Sq` is the source of the conserved rows in quasilinear
  form, $J\,\partial_t q + K\,\partial_t W + \partial_i F^i + S_q = 0$, that is
  $S_q = S_C + \partial_t C|_{q,W}$. The Schur reduction needs $\partial_t q$ from the conserved
  rows, and with a density that depends explicitly on time the extra term cannot be derived by
  the kernel. For a time-independent density `Sq = SC`. `check_model` compares `Sq − SC` with a
  finite difference of `conserved` in `t`.
- **The face jump of the conserved rows is `F_R − F_L`**, with no division.
- **The recovery tolerance is `tol · max(1, max|U|)`**, so it does not depend on the
  normalisation of the densities.
- The tables of 4e are otherwise unchanged; the line "Shared by both" loses `volume_factor` and
  `volume_rate`, and the non-conservative table loses `quasilinear_source`.

- **`HFV.cons_from_prim(sys, q, W, x, t)`** is `conserved` at the model's own closure, for any
  model. Initial data use it; the driver no longer multiplies by `t` or knows the Milne
  factor. The hand-written Milne map, per unit `t`, lives only in `test/legacy/milne_sweeps.jl`
  as the reference for the generated `conserved`.

- **The closure returns a named tuple** of `Float64` (default `(;)`), and `parameter_names`
  must be its names in the same order; `check_model` verifies both. The kernel still treats it
  as opaque: it stores the values per cell and rebuilds the named tuple from
  `parameter_names`. The generated functions start with `(; p, dtp, …, tau) = parameters` and
  the model reads `par.cs2`, so nothing depends on the order of the entries and extra entries
  are ignored. No cost: the right-hand side still does not allocate and its time is unchanged
  (3.5-3.6 ms on 64×64, before and after).

Known limit: the Rusanov term uses the difference of the stored densities of two neighbouring
cells. For a factor that depends only on time (Milne) this is exact. For a factor that varies
in space it contains the jump of the factor, a consistent first-order error; evaluating both
sides at the face would remove it at the cost of two more closure calls per face. A grid
factor that HaloArrays knows (the `r` of a cylindrical grid) can still be left to
`CellGeometry`, as before.

**Generated code returns static arrays** (2026-12-10). The notebook writes pure functions
with no output arguments: `conserved`, `conserved_jacobian`, `time_blocks` (`Hm1` and the
Schur complement `G` included), `sources` (`SC`, `Sq`, `SW`), `characteristic_rest`,
`space_rows_x`, `space_rows_y` (`a`, `B`; the diagonal blocks are `Diagonal`s) and `flux_x`,
`flux_y`. A model method is one line calling one of them, so `DNMRMilne2D` has no buffers and
can be shared between threads. The right-hand side does not allocate and takes the same time
as with the in-place routines (3.6 ms on 64×64).

**Four models from the same notebook.**

- `DNMRMilne2D` (`src/matrici_frame_milne2d.jl`), a `NonConservativeSystem{4,6,2}`.
- `IdealMilne2D` (`src/matrici_frame_milne2d_ideal.jl`), a `ConservativeSystem{4,2}`: the
  conserved rows with the dissipative fields set to zero, with its own closure (the pressure
  derivatives only).
- `DNMRCartesian3D` (`src/matrici_frame_cartesian3d.jl`), a `NonConservativeSystem{5,9,3}`
  in Minkowski space: $q=(T,u^1,u^2,u^3,\mu)$,
  $W=(\pi^{11},\pi^{22},\pi^{12},\pi^{13},\pi^{23},\Pi,\nu^1,\nu^2,\nu^3)$, no sources on
  the conserved rows.
- `DNMRMilne3D` (`src/matrici_frame_milne3d.jl`), the same fields in Milne coordinates
  $(\tau,x,y,\eta)$. The rapidity has scale factor $\tau$, which the generated functions
  contain: the derivatives along $\eta$ carry $1/\tau$, and the row of the longitudinal
  momentum is multiplied by $\tau$ once more, so its density is $\tau^2T^{0\hat\eta}$ and it
  has no source. `max_speed` along $\eta$ is the frame speed divided by $\tau$, the speed in
  the coordinates of the grid; this is the one place where the model, not the generated
  file, knows about the geometry.

The modules are independent; each includes its generated file privately. In the notebook a
geometry is one association (connection, $\sqrt{-g}$, scale factors of the evolved
directions), `withGeometry` builds the system and `code` writes the file.

**Open: the shear equations are not symmetric around the flow.** A one-dimensional pulse along
$z$ in `DNMRCartesian3D` differs from the same pulse along $x$ by a few $10^{-4}$ (relative),
and the difference does not decrease with the cell size; along $y$ it agrees to rounding. In
the run along $x$, $\pi^{zz}$ obtained from the constraints is not $\pi^{yy}$. So the five
evolved shear rows are not equivalent to the row that is eliminated. The likely cause is the
vorticity term of the shear equation, which uses the unprojected antisymmetric gradient of
$u$ (and has no $\tau_\pi$): for a flow along $x$ it adds $-2\,\omega_{x0}\,\pi^{0x}$ to
the $xx$ row and nothing to the $yy$ row. Not verified by removing the term. It affects the
2+1 Milne model in the same way (there $\pi^{\eta\eta}$ is the eliminated component).
`test/test_dnmr_3d.jl` has it as a broken test.

Tests. The older `src/matrici_shur_general.jl` is used only by `test/legacy/milne_sweeps.jl`,
the reference: `test/test_dnmr_model.jl` compares every block of the new file with the old one
(up to the factor `t`), and `test/test_kernel_dnmr.jl` compares the kernel with the
hand-written sweeps. These comparisons hold to rounding and no longer bit for bit, because the
factor `t` is multiplied in a different place. `test/test_ideal_model.jl` checks the ideal
model against the DNMR one at `W = 0`, the contract, Bjorken cooling (second order in the time
step) and the conservation of momentum and charge. `test/test_dnmr_3d.jl` checks the two 3+1 models:
the contract, Milne 3+1 with nothing along the rapidity against Milne 2+1 (functions, and a
run uniform in $\eta$ against the 2+1 run, equal to rounding), Milne against Minkowski times
the weights, conservation on periodic boxes, and a fluid at rest in Minkowski space seen from
Milne coordinates ($u^{\hat\eta}=-\sinh\eta$), which must stay as it is.

## 4g. A third kind of system, tile storage, a third-order stepper (2026-12-11)

**`DirectSystem{N,D}`**, for `∂ₜU + ∂ᵢFⁱ(U) + S(U, x, t) = 0` when the evolved fields are the
state itself (Maxwell, advection, waves). The model defines

    flux(sys, U, dim)            required
    source(sys, U, x, t)         default zero
    max_speed(sys, U, dim)       default 1
    conserved_names(sys)         default (:u1, …)

`allocate` returns `(; u, u1, du, primitive = nothing, cache = nothing)`, and `rhs!`, `max_dt` and
the steppers take the same arguments as for the other two kinds, so a driver does not change.
The right-hand side is one loop over the cells: each cell computes the Rusanov flux on its own
faces and is written once. Every face is computed twice; for a cheap flux that costs less than
writing each face into both neighbours, and since no cell is written from another the loop runs
through `tile_foreach`. This is the opposite choice from the two systems with primitives, where
a face costs a closure and (for the non-conservative rows) a Schur solve: there each face is
computed once and scattered. Measured on Maxwell with eleven fields (one core, ns per cell):
49 in 2-D and 155 in 3-D as a `DirectSystem`, against 330 and 397 as a `ConservativeSystem`
whose primitives are the densities. For DNMR the face sweep is 2/3 to 3/4 of the right-hand
side (about 720 ns per cell in 2+1, 1850 in 3+1), so computing faces twice would lose there.

**Tile storage.** Every sweep now takes the storage of a tile once, outside its loop
(`tile_parent(u, tile)`, ranges from `CellRanges(u, tile)`, geometry with the tile argument).
On HaloArrays 0.17.1 this makes the hydro right-hand sides 7 to 17% faster; on the code of
0.17.2, where site access on a collection is already static, it is about 3% slower than before.
The scatter sweeps loop over the tiles serially. Only `LocalHaloArray` grids (one tile) are
built by `allocate` and tested.

**`ssprk3_step!`**, the three-stage third-order scheme of Shu and Osher, with the arguments and
work arrays of `ssprk2_step!` (stages at `t`, `t + dt`, `t + dt/2`; same stability limit). The
space discretisation is first order, so on a hydro run it changes the stability margin and the
cost (three right-hand sides instead of two), not the order of the result.

Tests: `test/test_direct_maxwell.jl` — Maxwell as a `DirectSystem` against the same equations as
a `ConservativeSystem`, equal right-hand sides to rounding in one, two and three dimensions with
and without external charges; a plane wave (first order in space, damping as predicted); the
order in time of the two steppers on a system without fluxes (2.0 and 3.1).

## 5. Mapping from the current generated file

| `matrici_shur_general.jl` | Contract |
|---|---|
| `jacobian_qq!` | `conserved_jacobian` + first entry of `correction_jacobians` |
| `time_shur_complement!` | `H`, `Et`, second entry of `correction_jacobians`; `G` assembled by the kernel |
| `Ax!`, `Ay!` | `a`, `B` (the two q-row blocks are no longer needed, choice 1) |
| `FluxX!`, `FluxY!` | `flux` + `F` |
| `Source!`, `SourceC!` | `S`, `source` + `SC` |
| `characteristic_rest!` | `max_speed` |

## 6. Order of work

1. Toolkit: move recovery, Schur reduction, fluctuation split and the wave-speed boost out of
   the driver into plain functions; driver output unchanged.
2. First model module: wrap `matrici_shur_general.jl` against this contract (internal bridge
   from the in-place routines to static arrays, no regeneration).
3. Kernel right-hand side on HaloArrays; `test/test_ft_cache.jl` must pass unchanged.
4. Radial background of FluidPerturbations.jl as the second model. Whatever has to change in
   the kernel to fit it is a correction to this page.
5. Remove the duplicated drivers and matrix files; extract `HaloFiniteVolumes.jl`.

Later, each justified separately: pure regenerated matrices, reconstruction with the volume
term (`notes/path_conservative_reconstruction.md`), threaded gather-form sweeps, the linear
column kernel for perturbations, sectors as separate parts, an in-place path for large systems.
