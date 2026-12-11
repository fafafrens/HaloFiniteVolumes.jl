# HaloFiniteVolumes.jl

Finite volumes on [HaloArrays.jl](https://github.com/fafafrens/HaloArrays.jl) grids for two kinds of systems:

- a `ConservativeSystem`, `∂ₜC + ∂ᵢFⁱ + S_C = 0`, with Rusanov fluxes;
- a `NonConservativeSystem`, the same conservation laws coupled to relaxation rows
  `H ∂ₜW + Eₜ ∂ₜq + aⁱ ∂ᵢW + Bⁱ ∂ᵢq + S_W = 0`, with path-conservative fluctuations of the
  Schur-reduced jump.

A model is a struct that subtypes one of the two and defines a few pure functions returning
static arrays. The kernel (`allocate`, `rhs!`, `max_dt`, `ssprk2_step!`, `recover_primitives!`)
knows no physics and no geometry, and works in any number of dimensions. Nothing is exported:

```julia
import HaloFiniteVolumes as HFV
```

The contract a model must satisfy is in `notes/contract.md`; `test/test_kernel_linear.jl` has two
small complete models (linear advection, and advection coupled to a relaxing field).
