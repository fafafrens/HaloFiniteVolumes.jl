"""
    HaloFiniteVolumes

Finite volumes on HaloArrays grids for three kinds of systems, written against a small model
contract:

- a [`DirectSystem`](@ref), `∂ₜU + ∂ᵢFⁱ(U) + S = 0` with the evolved fields as the state:
  Rusanov fluxes, nothing to invert and nothing to cache;
- a [`ConservativeSystem`](@ref), `∂ₜC + ∂ᵢFⁱ + S_C = 0`: Rusanov fluxes;
- a [`NonConservativeSystem`](@ref), the same conservation laws coupled to non-conservative
  (relaxation) rows `H ∂ₜW + Eₜ ∂ₜq + aⁱ ∂ᵢW + Bⁱ ∂ᵢq + S_W = 0`: Rusanov fluxes for the
  conserved rows, path-conservative fluctuations of the Schur-reduced jump for the others.

A model is a struct that subtypes one of the two and defines the contract's functions for
itself. The kernel (`allocate`, `rhs!`, `max_dt`, `ssprk2_step!`, `ssprk3_step!`, `recover_primitives!`) knows
no physics and no geometry: densities, fluxes and blocks may depend on position and time
through the model's `closure`, and a metric factor such as `√-g` is simply part of them. The
toolkit at the top of the file (`newton_recover`, `schur_reduce`,
`rusanov_flux`, `fluctuations`, `boosted_speed`) is what it is made of.
See `notes/contract.md`. Nothing is exported; use
`import HaloFiniteVolumes as HFV`.
"""
module HaloFiniteVolumes

using StaticArrays
using LinearAlgebra
using HaloArrays
using HaloArrays: CellGeometry, Dim, map_dims, cell_center, cell_width, cell_volume, face_center, face_area,
                  tile_count, tile_parent, tile_foreach

"""
    newton_recover(conserved, jacobian, closure, U, q0; admissible, tol, maxit) -> (q, par, r)

Solve `conserved(q, par) = U` for the primitives `q` by Newton's method, starting from `q0`.

- `closure(q)` returns the parameters `par` at `q` (equation of state, transport, geometry),
- `conserved(q, par)` returns the conserved vector at `q` (the dissipative state is fixed and
  captured by the caller),
- `jacobian(q, par)` returns `∂conserved/∂q` as a static matrix,
- `admissible(q)` rejects trial states (for example a non-positive temperature) before the
  closure is evaluated there.

The step is halved until the trial state is admissible and reduces the residual; below a step
fraction of `1e-3` it is accepted anyway so a flat region cannot stall the loop. Convergence is
tested before a Jacobian is evaluated, so a good warm start costs one residual and one closure,
and every accepted step costs one closure: the parameters of a trial state are kept when the
trial is accepted.

Returns the last iterate, the parameters at it, and the residual `r = max|conserved(q) − U|`.
The caller decides what `r ≥ tol` means.
"""
function newton_recover(conserved::FC, jacobian::FJ, closure::FP, U, q0;
        admissible::FA = q -> true, tol = 1.0e-12, maxit = 20) where {FC,FJ,FP,FA}
    q = q0
    par = closure(q)
    R = conserved(q, par) - U
    r = maximum(abs, R)
    for _ in 1:maxit
        r < tol && return q, par, r
        δq = jacobian(q, par) \ R
        λ = 1.0
        while true
            qn = q - λ * δq
            if admissible(qn)
                parn = closure(qn)
                Rn = conserved(qn, parn) - U
                rn = maximum(abs, Rn)
                if rn < r || λ < 1.0e-3
                    q, par, R, r = qn, parn, Rn, rn
                    break
                end
            end
            λ *= 0.5
            λ < 1.0e-6 && break          # no acceptable step at all: give up this iteration
        end
    end
    return q, par, r
end

"""
    schur_reduce(Hm1, E, K, G, rq, rW) -> N

Eliminate `∂ₜq` from the non-conservative rows. With the time blocks of the system written as

    q-rows:  (G + K E) ∂ₜq + K ∂ₜW = −r_q,        W-rows:  ∂ₜW + E ∂ₜq = −H⁻¹ r_W,

this returns `N` such that `∂ₜW = −N`:

    b = H⁻¹ r_W,    G z = r_q − K b,    N = b − E z.

`Hm1` is `H⁻¹` as a matrix (a `Diagonal` of a static vector when every dissipative field has its
own relaxation time, which costs no more than the vector), `E = H⁻¹Eₜ`, `K = ∂C/∂W` and `G = ∂C/∂q − K E` is
the Schur complement. `(rq, rW)` are either the jumps of the spatial operator across a face or
the local sources.
"""
@inline function schur_reduce(Hm1, E, K, G, rq, rW)
    b = Hm1 * rW
    z = G \ (rq - K * b)
    return b - E * z
end

"""
    rusanov_flux(FL, FR, CL, CR, α)

Local Lax–Friedrichs flux `½(F_L + F_R) − ½ α (C_R − C_L)`.
"""
@inline rusanov_flux(FL, FR, CL, CR, α) = 0.5 * (FL + FR) - 0.5 * α * (CR - CL)

"""
    fluctuations(N, α, ΔW) -> (D⁻, D⁺)

Split the path integral `N` across a face between its two neighbours, with Rusanov viscosity:
`D∓ = ½(N ∓ α ΔW)`. The left cell receives `D⁻`, the right cell `D⁺`, and `D⁻ + D⁺ = N`.
"""
@inline fluctuations(N, α, ΔW) = (0.5 .* (N .- α .* ΔW), 0.5 .* (N .+ α .* ΔW))

"""
    boosted_speed(c2_rest, vn, v2)

Largest coordinate speed, along one direction, of a front that moves at `√c2_rest` in every
direction in the rest frame of a fluid with three-velocity component `vn` along that direction
and squared velocity `v2`. `c2_rest` is clamped to `[0, 1]`.
"""
@inline function boosted_speed(c2_rest, vn, v2)
    cs2  = clamp(c2_rest, 0.0, 1.0)
    root = sqrt(max((1.0 - v2) * ((1.0 - v2 * cs2) - vn^2 * (1.0 - cs2)), 0.0) * cs2)
    den  = 1.0 - v2 * cs2
    return max(abs((vn * (1.0 - cs2) + root) / den), abs((vn * (1.0 - cs2) - root) / den))
end

# ════════════════════════════════════════════════════════════════════════════
# The model contract (notes/contract.md)
# ════════════════════════════════════════════════════════════════════════════

"""
    ConservativeSystem{NQ,D}

`NQ` conservation laws in `D` space dimensions:

    ∂ₜC + ∂ᵢFⁱ + S_C = 0.

`C(q, par)` is the evolved density as a function of the primitives `q`, `Fⁱ` the flux. Both may
depend on position and time through `par` (a model in curved coordinates puts `√-g` in them).
A model is a subtype with methods

    conserved(sys, q, par)            -> SVector{NQ}        required
    conserved_jacobian(sys, q, par)   -> SMatrix{NQ,NQ}     required
    flux(sys, q, par, dim)            -> SVector{NQ}        required
    source(sys, q, par)               -> SVector{NQ}        default zero
    max_speed(sys, q, par, dim)       -> Real               default 1
    fallback_state(sys, U, seed)      -> q or nothing       default nothing

and the hooks shared with [`NonConservativeSystem`](@ref): `closure`, `admissible`,
`recovery_seed` and the field names. All are pure and return static arrays.
"""
abstract type ConservativeSystem{NQ,D} end

"""
    NonConservativeSystem{NQ,NW,D}

`NQ` conservation laws coupled to `NW` non-conservative rows in `D` space dimensions:

    ∂ₜC + ∂ᵢFⁱ + S_C = 0,            H ∂ₜW + Eₜ ∂ₜq + aⁱ ∂ᵢW + Bⁱ ∂ᵢq + S_W = 0.

`C(q, W, par)` is the evolved density, `Fⁱ` the flux. Both, and every block, may depend on
position and time through `par` (a model in curved coordinates puts `√-g` in them). The
non-conservative rows are not a closed system by themselves (their coefficients depend on `q`);
a model of this type is the whole coupled system. It is a subtype with methods for the
functions below, all pure and returning static arrays. To build on a
[`ConservativeSystem`](@ref), hold it in the model and call its functions.
"""
abstract type NonConservativeSystem{NQ,NW,D} end

"""
    DirectSystem{N,D}

`N` conservation laws in `D` space dimensions whose evolved fields are the state itself:

    ∂ₜU + ∂ᵢFⁱ(U) + S(U, x, t) = 0.

There are no primitives to recover and no closure to cache, so `allocate` builds only the state
and its work copies, and `primitive` and `cache` are `nothing` in every call. It is meant for
linear systems and others with a cheap flux (Maxwell, advection, waves): the right-hand side is
one loop over the cells that evaluates the flux on both faces of each cell and writes the cell
once. A model is a subtype with methods

    flux(sys, U, dim)            -> SVector{N}        required
    source(sys, U, x, t)         -> SVector{N}        default zero
    max_speed(sys, U, dim)       -> Real              default 1
    conserved_names(sys)         -> NTuple{N,Symbol}  default (:u1, …)

A system that needs an equation of state or an inversion is a [`ConservativeSystem`](@ref).
"""
abstract type DirectSystem{N,D} end

"A system with primitives: what the recovery hooks and the closure are defined for."
const AnySystem = Union{ConservativeSystem,NonConservativeSystem}

nq(::DirectSystem{N}) where {N} = N
nw(::DirectSystem) = 0
ndirections(::DirectSystem{N,D}) where {N,D} = D
conserved_names(sys::DirectSystem) = ntuple(i -> Symbol(:u, i), nq(sys))
nq(::ConservativeSystem{NQ}) where {NQ} = NQ
nq(::NonConservativeSystem{NQ}) where {NQ} = NQ
nw(::ConservativeSystem) = 0
nw(::NonConservativeSystem{NQ,NW}) where {NQ,NW} = NW
ndirections(::ConservativeSystem{NQ,D}) where {NQ,D} = D
ndirections(::NonConservativeSystem{NQ,NW,D}) where {NQ,NW,D} = D

"""
    conserved_names(sys), dissipative_names(sys), primitive_names(sys), parameter_names(sys)

Field names of the grids `allocate` builds, as tuples of symbols. The first three default to
`(:c1, …)`, `(:w1, …)`, `(:q1, …)`. `parameter_names` must be the names of the named tuple
`closure` returns, in the same order; a model whose closure is not empty must define it.
"""
conserved_names(sys::AnySystem) = ntuple(i -> Symbol(:c, i), nq(sys))
dissipative_names(sys::NonConservativeSystem) = ntuple(i -> Symbol(:w, i), nw(sys))
primitive_names(sys::AnySystem) = ntuple(i -> Symbol(:q, i), nq(sys))
parameter_names(::AnySystem) = ()
@doc (@doc conserved_names) dissipative_names
@doc (@doc conserved_names) primitive_names
@doc (@doc conserved_names) parameter_names

"""
    closure(sys, q, x, t) -> par

Everything the other functions need at the state `q`, position `x` and time `t`: equation of
state, transport coefficients, geometry. A named tuple of `Float64`: the kernel never looks
inside it, it only caches it per cell and hands it back, and the model's functions read its
entries by name (`par.p`, or `(; p, tau) = par`), so nothing depends on their order.
"""
closure(::AnySystem, q, x, t) = (;)

"`conserved(sys, q, W, par) -> SVector{NQ}`: the evolved densities `C` (`conserved(sys, q, par)` for a `ConservativeSystem`)."
function conserved end

"""
    cons_from_prim(sys, q, W, x, t) -> SVector{NQ}
    cons_from_prim(sys::ConservativeSystem, q, x, t)

The evolved densities of the state with primitives `q` (and dissipative fields `W`) at position
`x` and time `t`: `conserved` at the model's own closure. This is what initial data and tests
should call. It is the same forward map the recovery inverts, whatever the model puts in its
densities (a metric factor, for instance).
"""
cons_from_prim(sys::NonConservativeSystem, q, W, x, t) = conserved(sys, q, W, closure(sys, q, x, t))
cons_from_prim(sys::ConservativeSystem, q, x, t) = conserved(sys, q, closure(sys, q, x, t))

"`conserved_jacobian(sys, q, W, par) -> SMatrix{NQ,NQ}`: `∂C/∂q` at fixed `W`."
function conserved_jacobian end

"`flux(sys, q, W, par, dim) -> SVector{NQ}`: the flux `F` along `dim` (`flux(sys, q, par, dim)` for a `ConservativeSystem`)."
function flux end

"""
    time_blocks(sys, q, W, par) -> (; Hm1, E, K)

Time blocks of the non-conservative rows and their coupling to the conserved ones:
`Hm1 = H⁻¹` (a `Diagonal` when every field has its own relaxation time), `E = H⁻¹Eₜ` and
`K = ∂C/∂W`. The kernel reads these three fields and hands the whole value back to the model's
hooks ([`schur_complement`](@ref)), so a model may carry more in it.
"""
function time_blocks end

"""
    space_rows(sys, q, W, par, dim) -> (; a, B)

Spatial blocks of the non-conservative rows along `dim`: `a` multiplies `∂W` (a `Diagonal`
when each field is only advected) and `B` multiplies `∂q`.
"""
function space_rows end

"""
    sources(sys, q, W, par) -> (; SC, Sq, SW)

`SC` is the source of the conserved equation as written above (on the left), `SW` the source
of the non-conservative rows. `Sq` is the source of the conserved rows in quasilinear form,

    (∂C/∂q) ∂ₜq + (∂C/∂W) ∂ₜW + ∂ᵢFⁱ + Sq = 0,

that is `SC` plus the explicit time derivative of `C` at fixed `q` and `W`. For densities that
do not depend on time `Sq = SC`. The Schur reduction of the non-conservative rows needs it;
[`check_model`](@ref) compares it with a finite difference in time.
"""
function sources end

"`source(sys::ConservativeSystem, q, par) -> SVector{NQ}`: the source `S_C`, on the left. Default zero."
source(::ConservativeSystem, q, par) = zero(q)
"`source(sys::DirectSystem, U, x, t) -> SVector{N}`: the source `S`, on the left. Default zero."
source(::DirectSystem, U, x, t) = zero(U)
"`flux(sys::DirectSystem, U, dim) -> SVector{N}`: the flux along `dim`."
flux(::DirectSystem, U, dim) = error("HaloFiniteVolumes: a DirectSystem must define flux(sys, U, dim)")

"`max_speed(sys, q, W, par, dim)`: an upper bound on the signal speed along `dim`. Default 1."
max_speed(::NonConservativeSystem, q, W, par, dim) = 1.0
max_speed(::ConservativeSystem, q, par, dim) = 1.0
max_speed(::DirectSystem, U, dim) = 1.0

"`admissible(sys, q)`: whether a trial state of the primitive recovery is acceptable."
admissible(::AnySystem, q) = true

"`recovery_seed(sys, seed)`: the starting point of the recovery from the previous primitives."
recovery_seed(::AnySystem, seed) = seed

"""
    fallback_state(sys, U, W, seed) -> q or nothing

The primitives to use when the conserved state `U` cannot be inverted (vacuum), or `nothing`
(the default) to run the Newton recovery.
"""
fallback_state(::NonConservativeSystem, U, W, seed) = nothing
fallback_state(::ConservativeSystem, U, seed) = nothing

"""
    schur_complement(sys, tb, q, W, par) -> SMatrix{NQ,NQ}

The Schur complement `G = ∂C/∂q − K E` of the time matrix, from the time blocks `tb` of the
same state. The general method assembles it, which costs one `conserved_jacobian`. A model that
has `G` in closed form opts in by defining this function for its own type (and may read it
from extra fields it put in `tb`); [`check_model`](@ref) compares the two.
"""
@inline schur_complement(sys::NonConservativeSystem, tb, q, W, par) = conserved_jacobian(sys, q, W, par) - tb.K * tb.E

"""
    check_model(sys, q, W; x = nothing, t = 1.0, rtol = 1e-6, step = 1e-6, Wscale = nothing,
                speed_rtol = 1e-6, spectrum = true) -> report

Test a model against the contract at one state: return types and sizes, `conserved_jacobian`
and `K` against finite differences of `conserved`, the model's own `schur_complement` (if it
defines one) against the general formula, `Sq − SC` against the time derivative of `conserved`
at fixed state, and `max_speed` against the spectrum of the assembled system (the generalised
eigenvalues of the spatial matrix against the time matrix, with flux Jacobians by finite
differences). The finite-difference step is `step` times the size of each variable, with
`0.1 max|q|` and `Wscale` (default `0.1 max|C|`) as floors for components that vanish.
`max_speed` may fall short of the fastest characteristic by the fraction `speed_rtol`: a bound
derived in equilibrium is not strict away from it. `spectrum = false` skips the spectrum.
Throws an `ArgumentError` listing every failure; returns the measured errors.
"""
function check_model(sys::NonConservativeSystem{NQ,NW,D}, q, W; x = nothing, t = 1.0, rtol = 1.0e-6, step = 1.0e-6,
                     Wscale = nothing, speed_rtol = 1.0e-6, spectrum::Bool = true) where {NQ,NW,D}
    failures = String[]
    fail(msg) = push!(failures, msg)
    q, W = SVector{NQ,Float64}(q), SVector{NW,Float64}(W)
    par = closure(sys, q, x, t)
    par isa NamedTuple{<:Any,<:Tuple{Vararg{Float64}}} || fail("closure must return a named tuple of Float64, got $(typeof(par))")
    par isa NamedTuple && keys(par) != parameter_names(sys) && fail("parameter_names is $(parameter_names(sys)) but closure returns $(keys(par))")

    C  = conserved(sys, q, W, par)
    J  = conserved_jacobian(sys, q, W, par)
    tb = time_blocks(sys, q, W, par)
    src = sources(sys, q, W, par)
    C isa SVector{NQ,Float64}  || fail("conserved must return SVector{$NQ,Float64}, got $(typeof(C))")
    size(J) == (NQ, NQ)        || fail("conserved_jacobian must be $NQ×$NQ, got $(size(J))")
    size(tb.Hm1) == (NW, NW)   || fail("time_blocks.Hm1 must be $NW×$NW, got $(size(tb.Hm1))")
    size(tb.E) == (NW, NQ)     || fail("time_blocks.E must be $NW×$NQ, got $(size(tb.E))")
    size(tb.K) == (NQ, NW)     || fail("time_blocks.K must be $NQ×$NW, got $(size(tb.K))")
    length(src.SC) == NQ       || fail("sources.SC must have length $NQ")
    hasproperty(src, :Sq) && length(src.Sq) == NQ || fail("sources.Sq must have length $NQ")
    length(src.SW) == NW       || fail("sources.SW must have length $NW")
    isempty(failures) || throw(ArgumentError("check_model: " * join(failures, "; ")))

    # Relative to the larger of the two, with `floor` the natural size of an entry so that a
    # block that vanishes at this state (K at rest) is compared absolutely.
    relerr(a, b, floor) = maximum(abs, a - b) / max(maximum(abs, a), maximum(abs, b), floor, floatmin())
    # Central differences with a step relative to each variable; the closure is re-evaluated,
    # so the derivative sees the equation of state.
    # `scale` is the natural size of the variables, so that a component that happens to vanish
    # (W = 0 in equilibrium, μ = 0) still gets a step well above rounding.
    function fd(f, v::SVector{N}, scale) where {N}
        cols = ntuple(N) do k
            h  = step * max(abs(v[k]), scale)
            e  = SVector{N,Float64}(ntuple(i -> i == k ? h : 0.0, N))
            (f(v + e) - f(v - e)) / (2h)
        end
        return hcat(cols...)
    end
    qscale = 0.1 * maximum(abs, q)
    Wscale = Wscale === nothing ? 0.1 * maximum(abs, C) : Wscale
    cons_q(qq) = conserved(sys, qq, W, closure(sys, qq, x, t))
    cons_W(WW) = conserved(sys, q, WW, par)
    Cscale = maximum(abs, C)
    err_J = relerr(J, fd(cons_q, q, qscale), Cscale / qscale)
    err_K = relerr(tb.K, fd(cons_W, W, Wscale), Cscale / Wscale)
    err_J < rtol || fail("conserved_jacobian differs from finite differences by $err_J")
    err_K < rtol || fail("time_blocks.K differs from ∂C/∂W by $err_K")

    G = schur_complement(sys, tb, q, W, par)
    err_G = relerr(G, J - tb.K * tb.E, 0.0)
    err_G < rtol || fail("the model's schur_complement differs from J − K E by $err_G")
    ht  = step * max(abs(t), 1.0)
    dCt = (conserved(sys, q, W, closure(sys, q, x, t + ht)) - conserved(sys, q, W, closure(sys, q, x, t - ht))) / (2ht)
    err_Sq = relerr(src.Sq - src.SC, dCt, Cscale / max(abs(t), 1.0))
    err_Sq < rtol || fail("sources.Sq − sources.SC differs from the explicit time derivative of conserved by $err_Sq")

    speeds = spectrum ? characteristic_speeds(sys, q, W; x, t, step, Wscale) : nothing
    spectrum && foreach(1:D) do dim
        λ = speeds[dim]
        # Only the fastest speed is tested for reality. Degenerate inner ones (the advected fields
        # share the flow velocity) split under the finite-difference noise ε like ε^(1/k), which
        # says nothing about the system; use `characteristic_speeds` to look at those.
        fastest   = maximum(abs, real.(λ))
        outer     = filter(z -> abs(real(z)) > 0.99 * fastest, λ)
        imaginary = isempty(outer) ? 0.0 : maximum(abs, imag.(outer)) / max(fastest, floatmin())
        imaginary < 1.0e-6 ||
            fail("complex fastest characteristic speed along dim $dim (relative imaginary part $imaginary): the state is not hyperbolic")
        bound   = max_speed(sys, q, W, par, dim)
        fastest <= bound * (1 + speed_rtol) + 1.0e-12 ||
            fail("max_speed = $bound along dim $dim is below the fastest characteristic $fastest")
    end
    isempty(failures) || throw(ArgumentError("check_model: " * join(failures, "; ")))
    bounds = spectrum ? ntuple(dim -> (; fastest = maximum(abs, real.(speeds[dim])),
                                         bound = max_speed(sys, q, W, par, dim)), D) : nothing
    return (; err_J, err_K, err_G, err_Sq, speeds = bounds)
end

"""
    characteristic_speeds(sys, q, W; x = nothing, t = 1.0, step = 1e-6, Wscale = nothing)

The characteristic speeds of the system at one state, one vector of `NQ + NW` (complex)
numbers per direction: the generalised eigenvalues of the spatial matrix
`[∂F/∂q ∂F/∂W]` over `[H⁻¹B H⁻¹a]` against the time matrix `[J K; E 1]`. The flux Jacobians
are finite differences with the closure re-evaluated. A diagnostic, not for inner loops.

Degenerate speeds split under the finite-difference noise ε like ε^(1/k); small imaginary
parts of a multiple speed are therefore not evidence of anything.
"""
function characteristic_speeds(sys::NonConservativeSystem{NQ,NW,D}, q, W; x = nothing, t = 1.0, step = 1.0e-6, Wscale = nothing) where {NQ,NW,D}
    q, W = SVector{NQ,Float64}(q), SVector{NW,Float64}(W)
    par = closure(sys, q, x, t)
    C   = conserved(sys, q, W, par)
    tb  = time_blocks(sys, q, W, par)
    qscale = 0.1 * maximum(abs, q)
    Wscale = Wscale === nothing ? 0.1 * maximum(abs, C) : Wscale
    function fd(f, v::SVector{N}, scale) where {N}
        cols = ntuple(N) do k
            h = step * max(abs(v[k]), scale)
            e = SVector{N,Float64}(ntuple(i -> i == k ? h : 0.0, N))
            (f(v + e) - f(v - e)) / (2h)
        end
        return hcat(cols...)
    end
    At = [Matrix(conserved_jacobian(sys, q, W, par)) Matrix(tb.K); Matrix(tb.E) Matrix{Float64}(I, NW, NW)]
    return ntuple(D) do dim
        sr = space_rows(sys, q, W, par, dim)
        Fq = fd(qq -> flux(sys, qq, W, closure(sys, qq, x, t), dim), q, qscale)
        FW = fd(WW -> flux(sys, q, WW, par, dim), W, Wscale)
        eigvals(At \ [Matrix(Fq) Matrix(FW); Matrix(tb.Hm1 * sr.B) Matrix(tb.Hm1 * sr.a)])
    end
end

# ════════════════════════════════════════════════════════════════════════════
# The kernel: a `NonConservativeSystem` on HaloArrays grids
# ════════════════════════════════════════════════════════════════════════════

"""
    allocate(sys, n; halo = 1, boundary_condition = :repeating) -> (; u, u1, du, primitive, cache)

Grids for the system on `n` cells per direction: the state `u` with its two parts `u.c` (the
conserved densities) and `u.w` (the dissipative fields), two work copies for
the time stepper, the primitives (the warm start of the recovery) and the per-cell cache of
the closure's parameters (`nothing` if the closure is empty).

The geometry is HaloArrays' own: build it on these grids with
`cell_geometry(grids.primitive, axes; system)` and pass it to `rhs!`.
"""
function allocate(sys::NonConservativeSystem{NQ,NW,D}, n::NTuple{D,Integer}; halo::Integer = 1, boundary_condition = :repeating) where {NQ,NW,D}
    grid(names) = MultiHaloArray(LocalHaloArray, Float64, n, halo; fields = names, boundary_condition)
    u = MultiHaloArray((; c = grid(conserved_names(sys)), w = grid(dissipative_names(sys))))
    names = parameter_names(sys)
    return (; u, u1 = similar(u), du = similar(u), primitive = grid(primitive_names(sys)),
              cache = isempty(names) ? nothing : grid(names))
end

# The cache stores the values; the names are the model's `parameter_names`, a constant of its
# type, so rebuilding the named tuple is a relabelling.
@inline load_parameters(sys, ::Nothing, I) = (;)
@inline load_parameters(sys, cache, I) = NamedTuple{parameter_names(sys)}(Tuple(sitevector(cache, I)))
@inline store_parameters!(::Nothing, I, par) = nothing
@inline store_parameters!(cache, I, par) = (siteview(cache, I) .= SVector(Tuple(par)); nothing)
# The sweeps look the storage of a tile up once, outside the loop over its cells or faces.
@inline cache_tile(::Nothing, tile) = nothing
@inline cache_tile(cache, tile) = tile_parent(cache, tile)

"""
    recover(sys, U, W, seed, x, t; tol = 1e-12, maxit = 20) -> (q, par)

Primitives and closure parameters of the cell with densities `U` and dissipative state `W`:
the model's `fallback_state` if it gives one, otherwise Newton from `recovery_seed(sys, seed)`.
The residual `max|C − U|` must fall below `tol · max(1, max|U|)`, so the test does not depend
on how the model normalises its densities. A stall is an error: a silent fallback would hide a
bad state.
"""
@inline function recover(sys::NonConservativeSystem, U, W, seed, x, t; tol = 1.0e-12, maxit = 20)
    fb = fallback_state(sys, U, W, seed)
    fb === nothing || return fb, closure(sys, fb, x, t)
    tol *= max(1.0, maximum(abs, U))
    q, par, r = newton_recover((q, par) -> conserved(sys, q, W, par),
                               (q, par) -> conserved_jacobian(sys, q, W, par),
                               q -> closure(sys, q, x, t),
                               U, recovery_seed(sys, seed);
                               admissible = q -> admissible(sys, q), tol, maxit)
    r < tol && return q, par
    error("HaloFiniteVolumes.recover: Newton did not converge, residual $r at U = $U, W = $W")
end

"""
    rhs!(du, u, sys, primitive, cache, geo, t)

Right-hand side `du = d(u)/dt` of the system at time `t` on the grid with HaloArrays geometry
`geo` (a `CellGeometry`, from `cell_geometry`):

    dC/dt = −Σ_faces ± A F̂ / Vol − S_C,       dW/dt = −Σ_dim (D⁻₊ + D⁺₋)/h − s_W

with Rusanov fluxes `F̂` through faces of area `A` of a cell of volume `Vol`, the
path-conservative fluctuations `D∓ = ½(N ∓ αΔW)` of the Schur-reduced jump `N` (blocks at the
midpoint state of the face, conserved rows by their exact flux jump) over the cell width `h`,
and the Schur-reduced local source `s_W`. The cell sweep recovers the primitives into
`primitive` (warm-started from its previous content) and stores the closure's parameters in
`cache`; the face sweep reads both for the two neighbours, halo included, so the closure is
evaluated once per cell and once per face. The model receives the cell centre or the face
centre as its position `x`.

The Rusanov term uses the difference of the stored densities of the two cells. If the densities
depend on position at fixed state (a `√-g` that varies in space), that difference contains the
jump of the factor: a consistent first-order error, of the order of the scheme's own diffusion,
but a uniform state is then not preserved exactly.

`du`'s halo is not written consistently; only its interior is meaningful.
"""
function rhs!(du, u, sys::NonConservativeSystem{NQ,NW,D}, primitive, cache, geo::CellGeometry, t) where {NQ,NW,D}
    synchronize_halo!(u)

    @inbounds for tile in 1:tile_count(u.c)
        c, w, p, k = tile_parent(u.c, tile), tile_parent(u.w, tile), tile_parent(primitive, tile), cache_tile(cache, tile)
        dc, dw     = tile_parent(du.c, tile), tile_parent(du.w, tile)
        for I in interior_cells(CellRanges(u.c, tile))
            x = cell_center(geo, I, tile)
            W = sitevector(w, I)
            q, par = recover(sys, sitevector(c, I), W, sitevector(p, I), x, t)
            siteview(p, I) .= q
            store_parameters!(k, I, par)

            src = sources(sys, q, W, par)
            tb  = time_blocks(sys, q, W, par)
            G   = schur_complement(sys, tb, q, W, par)
            siteview(dc, I) .= .-src.SC
            siteview(dw, I) .= .-schur_reduce(tb.Hm1, tb.E, tb.K, G, src.Sq, src.SW)
        end
    end
    synchronize_halo!(primitive)
    cache === nothing || synchronize_halo!(cache)

    fr = FaceRanges(u.c)
    map_dims(d -> face_sweep!(du, u, sys, primitive, cache, geo, t, fr, d), Val(D))
    return du
end

# All faces normal to one direction. The direction is a static `Dim`, so the geometry helpers
# resolve at compile time; the model sees it as an integer.
function face_sweep!(du, u, sys::NonConservativeSystem, primitive, cache, geo::CellGeometry, t, fr, d::Dim{dim}) where {dim}
    e = unit_vector(fr, dim)
    @inbounds for tile in 1:tile_count(u.c)
        c, w, p, k = tile_parent(u.c, tile), tile_parent(u.w, tile), tile_parent(primitive, tile), cache_tile(cache, tile)
        dc, dw     = tile_parent(du.c, tile), tile_parent(du.w, tile)
        for IL in interior_faces(fr, dim)
            IR = IL + e
            CL = sitevector(c, IL); CR = sitevector(c, IR)
            WL = sitevector(w, IL); WR = sitevector(w, IR)
            qL = sitevector(p, IL); qR = sitevector(p, IR)
            parL = load_parameters(sys, k, IL); parR = load_parameters(sys, k, IR)

            α  = max(max_speed(sys, qL, WL, parL, dim), max_speed(sys, qR, WR, parR, dim))
            FL = flux(sys, qL, WL, parL, dim)
            FR = flux(sys, qR, WR, parR, dim)
            F  = rusanov_flux(FL, FR, CL, CR, α)
            A  = face_area(geo, d, IL, tile)
            siteview(dc, IL) .-= (A / cell_volume(geo, IL, tile)) .* F
            siteview(dc, IR) .+= (A / cell_volume(geo, IR, tile)) .* F

            # Non-conservative rows: blocks at the midpoint of the straight path.
            x   = face_center(geo, d, IL, tile)
            qs  = 0.5 * (qL + qR)
            Ws  = 0.5 * (WL + WR)
            par = closure(sys, qs, x, t)
            tb  = time_blocks(sys, qs, Ws, par)
            sr  = space_rows(sys, qs, Ws, par, dim)
            G   = schur_complement(sys, tb, qs, Ws, par)
            ΔW  = WR - WL
            N   = schur_reduce(tb.Hm1, tb.E, tb.K, G, FR - FL, sr.B * (qR - qL) + sr.a * ΔW)
            Dm, Dp = fluctuations(N, α, ΔW)
            siteview(dw, IL) .-= inv(cell_width(geo, IL, tile)[dim]) .* Dm
            siteview(dw, IR) .-= inv(cell_width(geo, IR, tile)[dim]) .* Dp
        end
    end
    return nothing
end

"""
    recover_primitives!(primitive, u, sys, geo, t)

Recover the primitives of `u` into `primitive`, outside a right-hand side: after a time step
`primitive` holds those of the last stage, not of the new state.
"""
function recover_primitives!(primitive, u, sys::NonConservativeSystem, geo::CellGeometry, t)
    @inbounds for tile in 1:tile_count(u.c)
        c, w, p = tile_parent(u.c, tile), tile_parent(u.w, tile), tile_parent(primitive, tile)
        for I in interior_cells(CellRanges(u.c, tile))
            q, _ = recover(sys, sitevector(c, I), sitevector(w, I), sitevector(p, I), cell_center(geo, I, tile), t)
            siteview(p, I) .= q
        end
    end
    synchronize_halo!(primitive)
    return primitive
end

"""
    max_dt(u, sys, primitive, cache, geo, cfl)

Time step `cfl / max_cells Σ_dim max_speed/h`. Reads the primitives and parameters the last
`rhs!` left: call it right after one, at the same state.
"""
function max_dt(u, sys::NonConservativeSystem{NQ,NW,D}, primitive, cache, geo::CellGeometry, cfl) where {NQ,NW,D}
    amax = 0.0
    @inbounds for tile in 1:tile_count(primitive)
        w, p, k = tile_parent(u.w, tile), tile_parent(primitive, tile), cache_tile(cache, tile)
        for I in interior_cells(CellRanges(primitive, tile))
            q, W, par = sitevector(p, I), sitevector(w, I), load_parameters(sys, k, I)
            h = cell_width(geo, I, tile)
            a = 0.0
            for dim in 1:D
                a += max_speed(sys, q, W, par, dim) / h[dim]
            end
            amax = max(amax, a)
        end
    end
    return cfl / max(amax, 1.0e-14)
end

"""
    ssprk2_step!(u, u1, du, sys, primitive, cache, geo, t, cfl; dt_max = Inf) -> dt

One strong-stability-preserving two-stage step from `t`: stage 1 at `t`, stage 2 at `t + dt`.
The step comes from the first stage's speeds. Returns the `dt` taken.
"""
function ssprk2_step!(u, u1, du, sys, primitive, cache, geo::CellGeometry, t, cfl; dt_max = Inf)
    rhs!(du, u, sys, primitive, cache, geo, t)
    dt = min(max_dt(u, sys, primitive, cache, geo, cfl), dt_max)
    @. u1 = u + dt * du
    rhs!(du, u1, sys, primitive, cache, geo, t + dt)
    @. u = 0.5 * u + 0.5 * (u1 + dt * du)
    return dt
end

"""
    ssprk3_step!(u, u1, du, sys, primitive, cache, geo, t, cfl; dt_max = Inf) -> dt

One strong-stability-preserving three-stage, third-order step (Shu and Osher) from `t`, with
the same arguments and work arrays as [`ssprk2_step!`](@ref): stages at `t`, `t + dt` and
`t + dt/2`. The step comes from the first stage's speeds; the scheme has the same stability
limit as the two-stage one, so the same `cfl` applies.
"""
function ssprk3_step!(u, u1, du, sys, primitive, cache, geo::CellGeometry, t, cfl; dt_max = Inf)
    rhs!(du, u, sys, primitive, cache, geo, t)
    dt = min(max_dt(u, sys, primitive, cache, geo, cfl), dt_max)
    @. u1 = u + dt * du
    rhs!(du, u1, sys, primitive, cache, geo, t + dt)
    @. u1 = 0.75 * u + 0.25 * (u1 + dt * du)
    rhs!(du, u1, sys, primitive, cache, geo, t + 0.5 * dt)
    @. u = (1 / 3) * u + (2 / 3) * (u1 + dt * du)
    return dt
end

# ════════════════════════════════════════════════════════════════════════════
# The kernel: a `ConservativeSystem` on HaloArrays grids
# ════════════════════════════════════════════════════════════════════════════

"""
    allocate(sys::ConservativeSystem, n; halo = 1, boundary_condition = :repeating)
        -> (; u, u1, du, primitive, cache)

Grids for a conservative system: the state `u` (the densities), two work
copies, the primitives and the parameter cache (`nothing` if the closure is empty).
"""
function allocate(sys::ConservativeSystem{NQ,D}, n::NTuple{D,Integer}; halo::Integer = 1, boundary_condition = :repeating) where {NQ,D}
    grid(names) = MultiHaloArray(LocalHaloArray, Float64, n, halo; fields = names, boundary_condition)
    u = grid(conserved_names(sys))
    names = parameter_names(sys)
    return (; u, u1 = similar(u), du = similar(u), primitive = grid(primitive_names(sys)),
              cache = isempty(names) ? nothing : grid(names))
end

"""
    recover(sys::ConservativeSystem, U, seed, x, t; tol = 1e-12, maxit = 20) -> (q, par)

Primitives and closure parameters of the cell with densities `U`.
"""
@inline function recover(sys::ConservativeSystem, U, seed, x, t; tol = 1.0e-12, maxit = 20)
    fb = fallback_state(sys, U, seed)
    fb === nothing || return fb, closure(sys, fb, x, t)
    tol *= max(1.0, maximum(abs, U))
    q, par, r = newton_recover((q, par) -> conserved(sys, q, par),
                               (q, par) -> conserved_jacobian(sys, q, par),
                               q -> closure(sys, q, x, t),
                               U, recovery_seed(sys, seed);
                               admissible = q -> admissible(sys, q), tol, maxit)
    r < tol && return q, par
    error("HaloFiniteVolumes.recover: Newton did not converge, residual $r at U = $U")
end

"""
    rhs!(du, u, sys::ConservativeSystem, primitive, cache, geo, t)

Right-hand side `dC/dt = −Σ_faces ± A F̂ / Vol − S_C` with Rusanov fluxes `F̂`. The cell
sweep recovers the primitives and caches the closure's parameters; the face sweep reads them.
"""
function rhs!(du, u, sys::ConservativeSystem{NQ,D}, primitive, cache, geo::CellGeometry, t) where {NQ,D}
    synchronize_halo!(u)
    @inbounds for tile in 1:tile_count(u)
        c, p, k, dc = tile_parent(u, tile), tile_parent(primitive, tile), cache_tile(cache, tile), tile_parent(du, tile)
        for I in interior_cells(CellRanges(u, tile))
            q, par = recover(sys, sitevector(c, I), sitevector(p, I), cell_center(geo, I, tile), t)
            siteview(p, I) .= q
            store_parameters!(k, I, par)
            siteview(dc, I) .= .-source(sys, q, par)
        end
    end
    synchronize_halo!(primitive)
    cache === nothing || synchronize_halo!(cache)

    fr = FaceRanges(u)
    map_dims(d -> face_sweep!(du, u, sys, primitive, cache, geo, fr, d), Val(D))
    return du
end

function face_sweep!(du, u, sys::ConservativeSystem, primitive, cache, geo::CellGeometry, fr, d::Dim{dim}) where {dim}
    e = unit_vector(fr, dim)
    @inbounds for tile in 1:tile_count(u)
        c, p, k, dc = tile_parent(u, tile), tile_parent(primitive, tile), cache_tile(cache, tile), tile_parent(du, tile)
        for IL in interior_faces(fr, dim)
            IR = IL + e
            qL = sitevector(p, IL); qR = sitevector(p, IR)
            parL = load_parameters(sys, k, IL); parR = load_parameters(sys, k, IR)
            α = max(max_speed(sys, qL, parL, dim), max_speed(sys, qR, parR, dim))
            F = rusanov_flux(flux(sys, qL, parL, dim), flux(sys, qR, parR, dim),
                             sitevector(c, IL), sitevector(c, IR), α)
            A = face_area(geo, d, IL, tile)
            siteview(dc, IL) .-= (A / cell_volume(geo, IL, tile)) .* F
            siteview(dc, IR) .+= (A / cell_volume(geo, IR, tile)) .* F
        end
    end
    return nothing
end

function recover_primitives!(primitive, u, sys::ConservativeSystem, geo::CellGeometry, t)
    @inbounds for tile in 1:tile_count(u)
        c, p = tile_parent(u, tile), tile_parent(primitive, tile)
        for I in interior_cells(CellRanges(u, tile))
            q, _ = recover(sys, sitevector(c, I), sitevector(p, I), cell_center(geo, I, tile), t)
            siteview(p, I) .= q
        end
    end
    synchronize_halo!(primitive)
    return primitive
end

function max_dt(u, sys::ConservativeSystem{NQ,D}, primitive, cache, geo::CellGeometry, cfl) where {NQ,D}
    amax = 0.0
    @inbounds for tile in 1:tile_count(primitive)
        p, k = tile_parent(primitive, tile), cache_tile(cache, tile)
        for I in interior_cells(CellRanges(primitive, tile))
            q, par = sitevector(p, I), load_parameters(sys, k, I)
            h = cell_width(geo, I, tile)
            a = 0.0
            for dim in 1:D
                a += max_speed(sys, q, par, dim) / h[dim]
            end
            amax = max(amax, a)
        end
    end
    return cfl / max(amax, 1.0e-14)
end

# ════════════════════════════════════════════════════════════════════════════
# The kernel: a `DirectSystem` on HaloArrays grids
# ════════════════════════════════════════════════════════════════════════════

"""
    allocate(sys::DirectSystem, n; halo = 1, boundary_condition = :repeating)
        -> (; u, u1, du, primitive = nothing, cache = nothing)

Grids for a direct system: the state `u` and two work copies. `primitive` and `cache` are
`nothing`, there to be passed on to `rhs!`, `max_dt` and the time steppers, which take the same
arguments for every kind of system. Build the geometry on `u`: `cell_geometry(grids.u, axes)`.
"""
function allocate(sys::DirectSystem{N,D}, n::NTuple{D,Integer}; halo::Integer = 1, boundary_condition = :repeating) where {N,D}
    u = MultiHaloArray(LocalHaloArray, Float64, n, halo; fields = conserved_names(sys), boundary_condition)
    return (; u, u1 = similar(u), du = similar(u), primitive = nothing, cache = nothing)
end

"""
    rhs!(du, u, sys::DirectSystem, nothing, nothing, geo, t)

Right-hand side `dU/dt = −Σ_faces ± A F̂ / Vol − S` with Rusanov fluxes `F̂`, in one loop over
the cells: each cell evaluates the flux on its own faces and is written once. Every face is
therefore computed twice, which for a cheap flux costs less than writing it into both
neighbours, and no cell is written from another one.
"""
function rhs!(du, u, sys::DirectSystem{N,D}, ::Nothing, ::Nothing, geo::CellGeometry, t) where {N,D}
    synchronize_halo!(u)
    tile_foreach(u) do tile
        s, d = tile_parent(u, tile), tile_parent(du, tile)
        @inbounds for I in interior_cells(CellRanges(u, tile))
            U = sitevector(s, I)
            V = cell_volume(geo, I, tile)
            div = sum(map_dims(Val(D)) do dd
                dim = direction(dd)
                e   = unit_vector(Val(D), dim)
                UL  = sitevector(s, I - e); UR = sitevector(s, I + e)
                a   = max_speed(sys, U, dim)
                FU  = flux(sys, U, dim)
                Fm  = rusanov_flux(flux(sys, UL, dim), FU, UL, U, max(max_speed(sys, UL, dim), a))
                Fp  = rusanov_flux(FU, flux(sys, UR, dim), U, UR, max(a, max_speed(sys, UR, dim)))
                (face_area(geo, dd, I, tile) / V) * Fp - (face_area(geo, dd, I - e, tile) / V) * Fm
            end)
            siteview(d, I) .= .-div .- source(sys, U, cell_center(geo, I, tile), t)
        end
    end
    return du
end
@inline direction(::Dim{dim}) where {dim} = dim

function max_dt(u, sys::DirectSystem{N,D}, ::Nothing, ::Nothing, geo::CellGeometry, cfl) where {N,D}
    amax = 0.0
    @inbounds for tile in 1:tile_count(u)
        s = tile_parent(u, tile)
        for I in interior_cells(CellRanges(u, tile))
            U = sitevector(s, I)
            h = cell_width(geo, I, tile)
            a = 0.0
            for dim in 1:D
                a += max_speed(sys, U, dim) / h[dim]
            end
            amax = max(amax, a)
        end
    end
    return cfl / max(amax, 1.0e-14)
end

"""
    check_model(sys::ConservativeSystem, q; x = nothing, t = 1.0, rtol = 1e-6, step = 1e-6,
                speed_rtol = 1e-6) -> report

Test a conservative model at one state: sizes, `conserved_jacobian` against finite differences
of `conserved` (closure re-evaluated), and `max_speed` against the characteristic speeds, the
eigenvalues of `(∂C/∂q)⁻¹ ∂F/∂q`. Throws an `ArgumentError` listing every failure.
"""
function check_model(sys::ConservativeSystem{NQ,D}, q; x = nothing, t = 1.0, rtol = 1.0e-6, step = 1.0e-6, speed_rtol = 1.0e-6) where {NQ,D}
    failures = String[]
    fail(msg) = push!(failures, msg)
    q   = SVector{NQ,Float64}(q)
    par = closure(sys, q, x, t)
    par isa NamedTuple{<:Any,<:Tuple{Vararg{Float64}}} || fail("closure must return a named tuple of Float64, got $(typeof(par))")
    par isa NamedTuple && keys(par) != parameter_names(sys) && fail("parameter_names is $(parameter_names(sys)) but closure returns $(keys(par))")
    C, J = conserved(sys, q, par), conserved_jacobian(sys, q, par)
    C isa SVector{NQ,Float64} || fail("conserved must return SVector{$NQ,Float64}, got $(typeof(C))")
    size(J) == (NQ, NQ)       || fail("conserved_jacobian must be $NQ×$NQ, got $(size(J))")
    length(source(sys, q, par)) == NQ || fail("source must have length $NQ")
    isempty(failures) || throw(ArgumentError("check_model: " * join(failures, "; ")))

    scale = 0.1 * maximum(abs, q)
    function fd(f)
        cols = ntuple(NQ) do k
            h = step * max(abs(q[k]), scale)
            e = SVector{NQ,Float64}(ntuple(i -> i == k ? h : 0.0, NQ))
            (f(q + e) - f(q - e)) / (2h)
        end
        return hcat(cols...)
    end
    Jfd   = fd(qq -> conserved(sys, qq, closure(sys, qq, x, t)))
    err_J = maximum(abs, J - Jfd) / max(maximum(abs, J), maximum(abs, Jfd), floatmin())
    err_J < rtol || fail("conserved_jacobian differs from finite differences by $err_J")
    speeds = ntuple(D) do dim
        λ = eigvals(Matrix(J) \ Matrix(fd(qq -> flux(sys, qq, closure(sys, qq, x, t), dim))))
        fastest = maximum(abs, real.(λ))
        bound   = max_speed(sys, q, par, dim)
        fastest <= bound * (1 + speed_rtol) + 1.0e-12 ||
            fail("max_speed = $bound along dim $dim is below the fastest characteristic $fastest")
        (; fastest, bound)
    end
    isempty(failures) || throw(ArgumentError("check_model: " * join(failures, "; ")))
    return (; err_J, speeds)
end

end # module HaloFiniteVolumes
