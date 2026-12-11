using Test

@testset "HaloFiniteVolumes" begin
    include("test_toolkit.jl")
    include("test_kernel_linear.jl")
    include("test_direct_maxwell.jl")
end
