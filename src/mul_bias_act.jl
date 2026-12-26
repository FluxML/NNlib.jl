"""
    mul_bias_act(W, x, b=false, σ=identity)

Compute `σ.(W * x .+ b)` for a matrix `W`, a vector or matrix `x`, and a bias vector `b`,
or `b = false` for no bias. This is the forward pass of a `Dense` layer.

It is equivalent to `bias_act!(σ, W * x, b)`, and like [`bias_act!`](@ref) it replaces
`sigmoid` & `tanh` with `sigmoid_fast` & `tanh_fast`. On CUDA, cuBLASLt adds the bias while it
writes the product, and in half precision applies `gelu` too, which saves a pass over the
output. This also saves a rounding: for `Float16` and `BFloat16` the result can differ from
that of the separate steps by about the precision of the type. The exception is `relu`, for
which nothing is fused, as cuBLASLt's version returns 0 for `NaN`.

See also [`mul_bias_act!`](@ref).

# Examples
```jldoctest
julia> W = [1.0 2.0; 3.0 -4.0]; x = [1.0 0.0; 1.0 1.0]; b = [0.5, 0.0];

julia> mul_bias_act(W, x, b, relu)
2×2 Matrix{Float64}:
 3.5  2.5
 0.0  0.0
```
"""
mul_bias_act(W::AbstractMatrix, x::AbstractVecOrMat, b=false, σ=identity) =
    bias_act!(σ, W * x, b)

"""
    mul_bias_act!(y, W, x, b=false, σ=identity)

Like [`mul_bias_act`](@ref), but store the result in `y`, which must not alias the other arrays.
"""
function mul_bias_act!(y::AbstractVecOrMat, W::AbstractMatrix, x::AbstractVecOrMat, b=false, σ=identity)
    z = bias_act!(σ, mul!(y, W, x), b)
    return z === y ? y : copyto!(y, z)  # `bias_act!` overwrites only arrays of floats
end
