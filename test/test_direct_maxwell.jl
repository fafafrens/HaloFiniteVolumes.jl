# A DirectSystem, and the third-order time stepper.
#
# Maxwell's equations in an eleven-field first-order form, U = (A₀, A, E, H, B) with H = ∇×A:
#
#   ∂ₜA₀ = ∇·A − ξB            ∂ₜE = −∇×H + ∇B − J          ∂ₜB = ∇·E − ρ
#   ∂ₜA  = ∇A₀ + E             ∂ₜH =  ∇×E
#
# written twice: as a DirectSystem, and as a ConservativeSystem whose primitives are the
# densities. The two go through different sweeps of the kernel (one loop over cells against a
# cell sweep with recovery followed by face sweeps), so their right-hand sides must agree to
# rounding in one, two and three dimensions. Then a plane wave, and the order in time of the
# two steppers on a system without fluxes.
#
#   julia --project test/test_direct_maxwell.jl

using Test, StaticArrays, LinearAlgebra, HaloArrays
import HaloFiniteVolumes as HFV

const NF = 11                                   # 1 = A₀, 2:4 = A, 5:7 = E, 8:10 = H, 11 = B
const MAXWELL_NAMES = (:A0, :A1, :A2, :A3, :E1, :E2, :E3, :H1, :H2, :H3, :B)

# e_d × v, and s e_d
@inline function cross_unit(d, v1, v2, v3)
    d == 1 && return SVector(zero(v1), -v3, v2)
    d == 2 && return SVector(v3, zero(v1), -v1)
    return SVector(-v2, v1, zero(v1))
end
@inline unit3(d, s) = SVector(d == 1 ? s : zero(s), d == 2 ? s : zero(s), d == 3 ? s : zero(s))

@inline function maxwell_flux(q, d)
    FA = unit3(d, -q[1])
    FE = cross_unit(d, q[8], q[9], q[10]) - unit3(d, q[11])
    FH = -cross_unit(d, q[5], q[6], q[7])
    return SVector(-q[1+d], FA[1], FA[2], FA[3], FE[1], FE[2], FE[3], FH[1], FH[2], FH[3], -q[4+d])
end
@inline maxwell_source(ξ, q, ρ, J) =
    SVector(ξ * q[11], -q[5], -q[6], -q[7], J[1], J[2], J[3], zero(ρ), zero(ρ), zero(ρ), ρ)

# `charges(x, t) -> (ρ, J)`: external charge density and current.
struct MaxwellDirect{D,S} <: HFV.DirectSystem{NF,D}
    ξ::Float64
    charges::S
end
HFV.conserved_names(::MaxwellDirect) = MAXWELL_NAMES
HFV.flux(::MaxwellDirect, U, dim) = maxwell_flux(U, dim)
HFV.source(m::MaxwellDirect, U, x, t) = maxwell_source(m.ξ, U, m.charges(x, t)...)

struct MaxwellConservative{D,S} <: HFV.ConservativeSystem{NF,D}
    ξ::Float64
    charges::S
end
HFV.conserved_names(::MaxwellConservative) = MAXWELL_NAMES
HFV.primitive_names(::MaxwellConservative) = MAXWELL_NAMES
HFV.parameter_names(::MaxwellConservative) = (:rho, :J1, :J2, :J3)
HFV.conserved(::MaxwellConservative, q, par) = q
HFV.conserved_jacobian(::MaxwellConservative, q, par) = SMatrix{NF,NF,Float64}(I)
HFV.fallback_state(::MaxwellConservative, U, seed) = U
HFV.flux(::MaxwellConservative, q, par, dim) = maxwell_flux(q, dim)
HFV.source(m::MaxwellConservative, q, par) = maxwell_source(m.ξ, q, par.rho, SVector(par.J1, par.J2, par.J3))
function HFV.closure(m::MaxwellConservative, q, x, t)
    ρ, J = m.charges(x, t)
    return (; rho = ρ, J1 = J[1], J2 = J[2], J3 = J[3])
end

no_charges(x, t) = (0.0, SVector(0.0, 0.0, 0.0))
some_charges(x, t) = (0.3 * sin(2π * x[1] + t), SVector(0.2 * cos(2π * x[1]), 0.1 * t, -0.4 * sin(2π * x[end])))

# A system without fluxes, du/dt = −u + sin t: only the time stepper acts.
struct Relaxation <: HFV.DirectSystem{1,1} end
HFV.flux(::Relaxation, U, dim) = zero(U)
HFV.source(::Relaxation, U, x, t) = U .- sin(t)
relaxation_exact(t) = 0.5 * (sin(t) - cos(t)) + 1.5 * exp(-t)          # u(0) = 1

direct_grid(sys::HFV.DirectSystem{N,D}, n, len = 1.0) where {N,D} = begin
    g = HFV.allocate(sys, ntuple(_ -> n, D); boundary_condition = :periodic)
    g, cell_geometry(g.u, ntuple(_ -> UniformAxis(0.0, len), D))
end

function set_fields!(u, geo, f::F) where {F}
    for I in interior_cells(CellRanges(u))
        siteview(u, I) .= f(cell_center(geo, I))
    end
    return u
end
interior_max(f, u) = maximum(I -> f(sitevector(u, I)), interior_cells(CellRanges(u)))
allocated(g, sys, geo) = (HFV.rhs!(g.du, g.u, sys, g.primitive, g.cache, geo, 0.3);
                          @allocated HFV.rhs!(g.du, g.u, sys, g.primitive, g.cache, geo, 0.3))

@testset "DirectSystem and ssprk3" begin
    @testset "grids and defaults" begin
        sys = MaxwellDirect{2,typeof(no_charges)}(1.0, no_charges)
        g = HFV.allocate(sys, (4, 4))
        @test g.primitive === nothing && g.cache === nothing
        @test propertynames(g.u) == MAXWELL_NAMES
        @test (HFV.nq(sys), HFV.nw(sys), HFV.ndirections(sys)) == (11, 0, 2)
        @test HFV.conserved_names(Relaxation()) == (:u1,)
        @test HFV.max_speed(Relaxation(), SVector(1.0), 1) == 1.0
    end

    @testset "same right-hand side as the ConservativeSystem, D = $D, $(nameof(charges))" for D in 1:3, charges in (no_charges, some_charges)
        n   = D == 3 ? 12 : 24
        dir = MaxwellDirect{D,typeof(charges)}(0.7, charges)
        con = MaxwellConservative{D,typeof(charges)}(0.7, charges)
        g, geo = direct_grid(dir, n)
        h   = HFV.allocate(con, ntuple(_ -> n, D); boundary_condition = :periodic)
        state(x) = SVector{NF}(ntuple(i -> sin(2π * x[1] + i) * cos(2π * x[end] - 0.3i) + 0.1i, NF))
        set_fields!(g.u, geo, state); set_fields!(h.u, geo, state)
        HFV.rhs!(g.du, g.u, dir, g.primitive, g.cache, geo, 0.3)
        HFV.rhs!(h.du, h.u, con, h.primitive, h.cache, geo, 0.3)
        scale = interior_max(v -> maximum(abs, v), h.du)
        worst = maximum(I -> maximum(abs, sitevector(g.du, I) - sitevector(h.du, I)), interior_cells(CellRanges(g.du)))
        @test worst < 1.0e-12 * scale
        @test HFV.max_dt(g.u, dir, g.primitive, g.cache, geo, 0.4) ≈ HFV.max_dt(h.u, con, h.primitive, h.cache, geo, 0.4)
        @test allocated(g, dir, geo) == 0
        @test allocated(h, con, geo) == 0
    end

    @testset "plane wave" begin
        # E = (0, cos k(x − t), 0), H = (0, 0, −cos k(x − t)), A = (0, −sin k(x − t)/k, 0): exact.
        k = 2π
        wave(x, t) = SVector(0.0, 0.0, -sin(k * (x - t)) / k, 0.0, 0.0, cos(k * (x - t)), 0.0, 0.0, 0.0, -cos(k * (x - t)), 0.0)
        sys = MaxwellDirect{1,typeof(no_charges)}(1.0, no_charges)
        energy(u) = sum(I -> sum(abs2, sitevector(u, I)[SVector(5, 6, 7, 8, 9, 10, 11)]), interior_cells(CellRanges(u)))
        errors = map((32, 64, 128)) do n
            g, geo = direct_grid(sys, n)
            set_fields!(g.u, geo, x -> wave(x[1], 0.0))
            e0 = energy(g.u)
            t = 0.0
            while t < 0.5 - 1.0e-12
                t += HFV.ssprk3_step!(g.u, g.u1, g.du, sys, g.primitive, g.cache, geo, t, 0.4; dt_max = 0.5 - t)
            end
            @test energy(g.u) < e0                      # the Rusanov term can only remove energy
            maximum(I -> maximum(abs, sitevector(g.u, I) - wave(cell_center(geo, I)[1], t)), interior_cells(CellRanges(g.u)))
        end
        orders = log2.(errors[1:end-1] ./ errors[2:end])
        @info "Maxwell plane wave with ssprk3" errors orders
        @test all(>(0.8), orders)                       # first order in space
        # the Rusanov term damps the wave by k² h t / 2 at leading order: 0.077 at n = 128
        @test isapprox(errors[end], k^2 * (1 / 128) * 0.5 / 2; rtol = 0.1)
    end

    @testset "order in time" begin
        sys = Relaxation()
        g, geo = direct_grid(sys, 4, 400.0)             # wide cells: the step is dt_max
        function run(step!, dt)
            set_fields!(g.u, geo, x -> SVector(1.0))
            t = 0.0
            while t < 1.0 - 1.0e-12
                t += step!(g.u, g.u1, g.du, sys, g.primitive, g.cache, geo, t, 0.4; dt_max = min(dt, 1.0 - t))
            end
            return abs(sitevector(g.u, first(interior_cells(CellRanges(g.u))))[1] - relaxation_exact(1.0))
        end
        steps = (0.1, 0.05, 0.025)
        e2 = map(dt -> run(HFV.ssprk2_step!, dt), steps)
        e3 = map(dt -> run(HFV.ssprk3_step!, dt), steps)
        o2 = log2.(e2[1:end-1] ./ e2[2:end]); o3 = log2.(e3[1:end-1] ./ e3[2:end])
        @info "order in time" e2 o2 e3 o3
        @test all(o -> 1.85 < o < 2.15, o2)             # measured 2.07, 2.04
        @test all(o -> 2.85 < o < 3.15, o3)             # measured 3.11, 3.05
    end
end
