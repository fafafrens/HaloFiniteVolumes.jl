# HaloFiniteVolumes.jl

Finite volumes on [HaloArrays.jl](https://github.com/fafafrens/HaloArrays.jl) grids for three kinds of systems:

- a `DirectSystem`, `∂ₜU + ∂ᵢFⁱ(U) + S = 0` with the evolved fields as the state (Maxwell,
  advection, waves): Rusanov fluxes, no primitives to recover and nothing to cache;
- a `ConservativeSystem`, `∂ₜC + ∂ᵢFⁱ + S_C = 0`, with Rusanov fluxes;
- a `NonConservativeSystem`, the same conservation laws coupled to relaxation rows
  `H ∂ₜW + Eₜ ∂ₜq + aⁱ ∂ᵢW + Bⁱ ∂ᵢq + S_W = 0`, with path-conservative fluctuations of the
  Schur-reduced jump.

A model is a struct that subtypes one of the three and defines a few pure functions returning
static arrays. The kernel (`allocate`, `rhs!`, `max_dt`, `ssprk2_step!`, `ssprk3_step!`,
`recover_primitives!`)
knows no physics and no geometry, and works in any number of dimensions. Nothing is exported:

```julia
import HaloFiniteVolumes as HFV
```

The contract a model must satisfy is in `notes/contract.md`; `test/test_kernel_linear.jl` has two
small complete models (linear advection, and advection coupled to a relaxing field), and
`test/test_direct_maxwell.jl` has Maxwell's equations as a `DirectSystem`.
