# Unit tests of the model-independent toolkit.
# They use no physics: random blocks and a toy nonlinear map.
#
#   julia --project test/test_toolkit.jl

using Test, StaticArrays, LinearAlgebra, Random
import HaloFiniteVolumes as HFV

@testset "HaloFiniteVolumes toolkit" begin
    rng = MersenneTwister(1)

    @testset "schur_reduce solves the coupled time system" begin
        # q-rows: J q̇ + K Ẇ = −r_q,   W-rows: H Ẇ + Et q̇ = −r_W.  N must equal −Ẇ.
        for _ in 1:20
            J  = @SMatrix(randn(rng, 4, 4)) + 4I
            K  = 0.3 * @SMatrix(randn(rng, 4, 6))
            H  = 1.0 .+ @SVector(rand(rng, 6))
            Et = 0.3 * @SMatrix(randn(rng, 6, 4))
            rq, rW = @SVector(randn(rng, 4)), @SVector(randn(rng, 6))
            full = [Matrix(J) Matrix(K); Matrix(Et) Diagonal(Vector(H))]
            rate = full \ -[Vector(rq); Vector(rW)]
            Hm1 = Diagonal(1.0 ./ H)
            E   = Hm1 * Et
            N   = HFV.schur_reduce(Hm1, E, K, J - K * E, rq, rW)
            @test N ≈ -rate[5:10] rtol = 1e-11
        end
    end

    @testset "newton_recover" begin
        A = @SMatrix [2.0 0.3 0.0; 0.1 1.5 0.2; 0.0 0.4 3.0]
        conserved(q, par = nothing) = A * q + 0.1 * q .^ 3
        jacobian(q, par) = A + 0.3 * SMatrix{3,3}(Diagonal(q .^ 2))
        qtrue = SVector(0.7, -0.4, 1.2)
        q, par, r = HFV.newton_recover(conserved, jacobian, q -> sum(q), conserved(qtrue), SVector(1.0, 0.0, 1.0))
        @test r < 1e-12
        @test q ≈ qtrue rtol = 1e-10
        @test par == sum(q)                      # parameters are those of the returned state

        # A converged seed returns at once, untouched, without evaluating a Jacobian.
        q2, _, r2 = HFV.newton_recover(conserved, (q, p) -> error("no Jacobian needed"), q -> nothing, conserved(qtrue), qtrue)
        @test q2 === qtrue && r2 == 0.0

        # `admissible` is respected: every accepted iterate keeps the first entry positive.
        seen = SVector{3,Float64}[]
        HFV.newton_recover((q, par) -> (push!(seen, q); conserved(q)), jacobian, q -> nothing, conserved(qtrue),
                           SVector(1e-3, 3.0, -3.0); admissible = q -> q[1] > 0)
        @test all(q -> q[1] > 0, seen)

        # No convergence is reported through the residual, not hidden.
        _, _, r3 = HFV.newton_recover(conserved, jacobian, q -> nothing, conserved(qtrue), SVector(5.0, 5.0, 5.0); maxit = 1)
        @test r3 > 1e-12
    end

    @testset "rusanov_flux and fluctuations" begin
        FL, FR, CL, CR = (@SVector(randn(rng, 4)) for _ in 1:4)
        @test HFV.rusanov_flux(FL, FL, CL, CL, 0.7) ≈ FL                     # consistency
        @test HFV.rusanov_flux(FL, FR, CL, CR, 0.0) ≈ (FL + FR) / 2
        N, ΔW = @SVector(randn(rng, 6)), @SVector(randn(rng, 6))
        Dm, Dp = HFV.fluctuations(N, 0.6, ΔW)
        @test Dm + Dp ≈ N                                                     # the full path integral
        @test Dp - Dm ≈ 0.6 * ΔW
    end

    @testset "boosted_speed" begin
        @test HFV.boosted_speed(1 / 3, 0.0, 0.0) ≈ sqrt(1 / 3)                # fluid at rest
        @test HFV.boosted_speed(1.0, 0.3, 0.2) ≈ 1.0                          # light stays light
        @test HFV.boosted_speed(2.0, 0.0, 0.0) == 1.0                         # acausal input is capped
        @test HFV.boosted_speed(0.0, 0.4, 0.16) ≈ 0.4                         # dust: the flow speed
        # Flow along the direction: relativistic addition of velocities.
        v, c = 0.5, sqrt(1 / 3)
        @test HFV.boosted_speed(c^2, v, v^2) ≈ (v + c) / (1 + v * c)
        @test all(HFV.boosted_speed(rand(rng), v, v^2 + 0.1 * rand(rng)) <= 1 + 1e-14 for v in -0.9:0.1:0.9)
    end

    @testset "no allocation" begin
        J = @SMatrix(randn(rng, 4, 4)) + 4I; K = @SMatrix(randn(rng, 4, 6)); E = @SMatrix(randn(rng, 6, 4))
        Hm1 = Diagonal(@SVector(rand(rng, 6))); rq = @SVector(randn(rng, 4)); rW = @SVector(randn(rng, 6))
        f(Hm1, E, K, J, rq, rW) = HFV.schur_reduce(Hm1, E, K, J, rq, rW)
        f(Hm1, E, K, J, rq, rW)
        @test (@allocated f(Hm1, E, K, J, rq, rW)) == 0
    end
end
