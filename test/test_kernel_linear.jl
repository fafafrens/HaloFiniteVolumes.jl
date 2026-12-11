# The kernel on two models that have nothing to do with hydrodynamics, in one dimension with
# periodic boundaries:
#
#   a ConservativeSystem      ∂ₜρ + c ∂ₓρ = 0
#   a NonConservativeSystem   ∂ₜ(ρ + κσ) + c ∂ₓρ = 0,     τ ∂ₜσ + ε ∂ₜρ + τ v ∂ₓσ + β ∂ₓρ + σ = 0
#
# The second holds the first and calls it for the ideal part, which is how a non-conservative
# model builds on a conservative one. Together they exercise what the DNMR bridge does not:
# a conservative system running alone, one dimension, periodic boundaries, an empty closure (no
# parameter cache), the general Schur complement, and every default (light-cone speed, no
# recovery hooks). Fourier modes are exact solutions
# of both, so the scheme must converge to them at first order.
#
#   julia --project test/test_kernel_linear.jl

using Test, StaticArrays, LinearAlgebra, HaloArrays
import HaloFiniteVolumes as HFV

# ─── The conservative system: three functions ─────────────────────────────────
struct Advection <: HFV.ConservativeSystem{1,1}
    c::Float64
end
HFV.conserved(::Advection, q, par) = q
HFV.conserved_jacobian(::Advection, q, par) = SMatrix{1,1}(1.0)
HFV.flux(a::Advection, q, par, dim) = a.c * q

# ─── The non-conservative system, built on it ─────────────────────────────────
struct RelaxingAdvection <: HFV.NonConservativeSystem{1,1,1}
    ideal::Advection
    τ::Float64
    v::Float64
    β::Float64
    ε::Float64      # coupling of the relaxing field to ∂ₜρ
    κ::Float64      # weight of the relaxing field in the conserved density
end
HFV.conserved(r::RelaxingAdvection, q, W, par) = HFV.conserved(r.ideal, q, par) + r.κ * W
HFV.conserved_jacobian(r::RelaxingAdvection, q, W, par) = HFV.conserved_jacobian(r.ideal, q, par)
HFV.flux(r::RelaxingAdvection, q, W, par, dim) = HFV.flux(r.ideal, q, par, dim)
HFV.time_blocks(r::RelaxingAdvection, q, W, par) =
    (; Hm1 = Diagonal(SVector(1 / r.τ)), E = SMatrix{1,1}(r.ε / r.τ), K = SMatrix{1,1}(r.κ))
HFV.space_rows(r::RelaxingAdvection, q, W, par, dim) = (; a = Diagonal(SVector(r.τ * r.v)), B = SMatrix{1,1}(r.β))
HFV.sources(::RelaxingAdvection, q, W, par) = (; SC = zero(q), Sq = zero(q), SW = W)

# The slow Fourier mode of wavenumber k: w = Re(ŵ e^{ikx + λt}) with (λ A_t + ik A_x + S) ŵ = 0.
function exact_mode(r::RelaxingAdvection, k)
    At = ComplexF64[1 r.κ; r.ε r.τ]
    Ax = ComplexF64[r.ideal.c 0; r.β r.τ*r.v]
    S  = ComplexF64[0 0; 0 1]
    F  = eigen(-(At \ (im * k * Ax + S)))
    i  = argmin(abs.(real.(F.values)))
    ŵ  = F.vectors[:, i] / F.vectors[1, i]
    return (x, t) -> (z = cis(k * x) * exp(F.values[i] * t); (real(z), real(ŵ[2] * z)))
end

function evolve!(g, sys, geo, tend, cfl)
    t = 0.0; steps = 0
    while t < tend - 1e-12
        t += HFV.ssprk2_step!(g.u, g.u1, g.du, sys, g.primitive, g.cache, geo, t, cfl; dt_max = tend - t)
        steps += 1
    end
    HFV.recover_primitives!(g.primitive, g.u, sys, geo, t)
    return t, steps
end

# L¹ error of the advected profile sin(x) at time `tend` on `n` cells of the periodic box [0, 2π).
function run_advection(sys::Advection, n; tend = 1.5, cfl = 0.4)
    g   = HFV.allocate(sys, (n,); boundary_condition = :periodic)
    geo = cell_geometry(g.primitive, (UniformAxis(0.0, 2π),))
    @inbounds for I in interior_cells(CellRanges(g.u))
        ρ = SVector(sin(cell_center(geo, I)[1]))
        siteview(g.u, I) .= ρ; siteview(g.primitive, I) .= ρ
    end
    t, steps = evolve!(g, sys, geo, tend, cfl)
    err = sum(abs(sitevector(g.primitive, I)[1] - sin(cell_center(geo, I)[1] - sys.c * t))
              for I in interior_cells(CellRanges(g.u))) / n
    return (; err, steps, g, geo)
end

# L¹ errors of the slow mode at time `tend`.
function run_mode(sys::RelaxingAdvection, n; L = 2π, tend = 1.5, cfl = 0.4)
    g   = HFV.allocate(sys, (n,); boundary_condition = :periodic)
    geo = cell_geometry(g.primitive, (UniformAxis(0.0, L),))
    sol = exact_mode(sys, 2π / L)
    @inbounds for I in interior_cells(CellRanges(g.u.c))
        ρ, σ = sol(cell_center(geo, I)[1], 0.0)
        siteview(g.u.c, I) .= HFV.conserved(sys, SVector(ρ), SVector(σ), ())
        siteview(g.u.w, I) .= SVector(σ)
        siteview(g.primitive, I) .= SVector(ρ)
    end
    t, steps = evolve!(g, sys, geo, tend, cfl)
    eρ = eσ = 0.0
    @inbounds for I in interior_cells(CellRanges(g.u.c))
        ρ, σ = sol(cell_center(geo, I)[1], t)
        eρ += abs(sitevector(g.primitive, I)[1] - ρ) / n
        eσ += abs(sitevector(g.u.w, I)[1] - σ) / n
    end
    return (; eρ, eσ, steps, g, geo)
end

orders(errs) = [log2(errs[i] / errs[i+1]) for i in 1:length(errs)-1]

# Bytes allocated by one right-hand side and one time step (measured inside a function, after
# a first call: at test scope the measurement would include the dispatch on untyped locals).
function allocations(g, sys, geo)
    HFV.rhs!(g.du, g.u, sys, g.primitive, g.cache, geo, 0.0)
    HFV.ssprk2_step!(g.u, g.u1, g.du, sys, g.primitive, g.cache, geo, 0.0, 0.4)
    return (@allocated HFV.rhs!(g.du, g.u, sys, g.primitive, g.cache, geo, 0.0)) +
           (@allocated HFV.ssprk2_step!(g.u, g.u1, g.du, sys, g.primitive, g.cache, geo, 0.0, 0.4))
end
const NS = (32, 64, 128, 256)

@testset "kernel on linear systems" begin
    @testset "a conservative system alone" begin
        sys = Advection(0.6)
        @test sys isa HFV.ConservativeSystem{1,1}
        @test (HFV.nq(sys), HFV.nw(sys), HFV.ndirections(sys)) == (1, 0, 1)
        r = HFV.check_model(sys, SVector(0.7))
        @test r.err_J < 1e-8
        @test r.speeds[1].fastest ≈ 0.6 && r.speeds[1].bound == 1.0      # the light-cone default bounds it

        runs = [run_advection(sys, n) for n in NS]
        o = orders(getproperty.(runs, :err))
        @info "advection alone" errors = getproperty.(runs, :err) orders = o
        @test all(x -> 0.85 < x < 1.15, o[2:end])
        @test runs[end].err < 0.02

        g, geo = runs[1].g, runs[1].geo
        @test g.cache === nothing                                         # empty closure, no cache
        @test propertynames(g.u) == (:c1,)                                # the state is the densities themselves
        @test allocations(g, sys, geo) == 0

        # the total is conserved to rounding
        g   = HFV.allocate(sys, (48,); boundary_condition = :periodic)
        geo = cell_geometry(g.primitive, (UniformAxis(0.0, 2π),))
        for I in interior_cells(CellRanges(g.u))
            ρ = SVector(1.0 + 0.3 * sin(cell_center(geo, I)[1])); siteview(g.u, I) .= ρ; siteview(g.primitive, I) .= ρ
        end
        m0 = sum(interior_view(g.u.c1)); t = 0.0
        for _ in 1:100
            t += HFV.ssprk2_step!(g.u, g.u1, g.du, sys, g.primitive, g.cache, geo, t, 0.4)
        end
        @test abs(sum(interior_view(g.u.c1)) - m0) < 1e-12 * abs(m0)
    end

    for (label, pars) in (("uncoupled time blocks", (0.0, 0.0)), ("σ in the density and ∂ₜρ in the σ row", (0.15, 0.1)))
        @testset "non-conservative system: $label" begin
            sys = RelaxingAdvection(Advection(0.6), 0.5, 0.3, 0.2, pars...)
            @test sys isa HFV.NonConservativeSystem{1,1,1}
            r = HFV.check_model(sys, SVector(0.7), SVector(0.2))
            @test r.err_J < 1e-8 && r.err_K < 1e-8
            @test all(s -> s.fastest <= 1.0, r.speeds)

            runs = [run_mode(sys, n) for n in NS]
            oρ, oσ = orders(getproperty.(runs, :eρ)), orders(getproperty.(runs, :eσ))
            @info label errors_ρ = getproperty.(runs, :eρ) errors_σ = getproperty.(runs, :eσ) orders_ρ = oρ orders_σ = oσ
            @test all(x -> 0.85 < x < 1.15, oρ[2:end])        # first order in both sectors
            @test all(x -> 0.85 < x < 1.15, oσ[2:end])
            @test runs[end].eρ < 0.02 && runs[end].eσ < 0.02

            g, geo = runs[1].g, runs[1].geo
            @test g.cache === nothing
            @test allocations(g, sys, geo) == 0
        end
    end

    @testset "with κ = ε = β = 0 the conserved row is the advection alone" begin
        # The non-conservative system then evolves ρ exactly as the conservative one does.
        n = 64
        a = run_advection(Advection(0.6), n)
        sys = RelaxingAdvection(Advection(0.6), 0.5, 0.3, 0.0, 0.0, 0.0)
        g   = HFV.allocate(sys, (n,); boundary_condition = :periodic)
        geo = cell_geometry(g.primitive, (UniformAxis(0.0, 2π),))
        for I in interior_cells(CellRanges(g.u.c))
            ρ = SVector(sin(cell_center(geo, I)[1])); siteview(g.u.c, I) .= ρ; siteview(g.primitive, I) .= ρ
            siteview(g.u.w, I) .= SVector(0.1 * cos(cell_center(geo, I)[1]))
        end
        evolve!(g, sys, geo, 1.5, 0.4)
        @test interior_view(g.u.c.c1) == interior_view(a.g.u.c1)
    end

    @testset "the density ρ + κσ is conserved to rounding" begin
        sys = RelaxingAdvection(Advection(0.6), 0.5, 0.3, 0.2, 0.15, 0.1)
        g   = HFV.allocate(sys, (48,); boundary_condition = :periodic)
        geo = cell_geometry(g.primitive, (UniformAxis(0.0, 2π),))
        @inbounds for I in interior_cells(CellRanges(g.u.c))
            x = cell_center(geo, I)[1]
            ρ, σ = 1.0 + 0.3 * sin(x) + 0.1 * cos(3x), 0.2 * cos(2x)
            siteview(g.u.c, I) .= SVector(ρ + 0.1 * σ); siteview(g.u.w, I) .= SVector(σ); siteview(g.primitive, I) .= SVector(ρ)
        end
        total() = sum(interior_view(g.u.c.c1))
        m0 = total(); t = 0.0
        for _ in 1:100
            t += HFV.ssprk2_step!(g.u, g.u1, g.du, sys, g.primitive, g.cache, geo, t, 0.4)
        end
        @test abs(total() - m0) < 1e-12 * abs(m0)
    end
end
