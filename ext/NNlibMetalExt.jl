module NNlibMetalExt


using Metal: Metal, MtlArray, MtlDeviceArray, MPSGraphs
using NNlib: NNlib, BatchedAdjoint, BatchedTranspose, BatchedAdjOrTrans,
             batched_transpose, batched_adjoint, batched_mul_generic!
using Adapt: adapt, WrappedArray
using BFloat16s: BFloat16

# Atomix's Metal atomics only support a subset of reduction ops: they raise a
# compile-time error for float `max`/`min` and silently no-op for `*`/`/`. Route
# scatter atomics through `Metal.@atomic` instead, which falls back to a generic
# compare-and-swap loop for ops without a native atomic.
# See https://github.com/FluxML/NNlib.jl/issues/534.
@inline function NNlib._atomic_scatter!(dst::MtlDeviceArray, idx, op::OP, val) where OP
    @inbounds Metal.@atomic dst[idx...] = op(dst[idx...], val)
    return nothing
end

# Batched matrix multiplication, see https://github.com/FluxML/NNlib.jl/issues/581.
#
# The first argument is produced by `NNlib.storage_type(A)`. By the time
# `_batched_gemm!` is reached, NNlib's stride analysis has reduced each strided
# operand to a plain `MtlArray` plus a BLAS-style transpose flag (`transA`/`transB`).
#
# `MPSGraphs.matmul!` (Metal ≥ 1.12) natively handles 3D (batched) inputs, transposition
# and conjugation. `MPSGraphs.supports` tells whether it accepts a call, which depends on
# the Metal version: the operands must be plain `MtlArray`s of a supported eltype, and
# Metal 1.12 cannot broadcast a size-1 batch. Everything else — such as operands that did
# not reduce to a plain `MtlArray` (including a destination that is a strided view) — is
# routed through NNlib's generic per-slice `mul!`, which stays correct.

# Re-apply a BLAS transpose flag as the lazy batched wrapper understood by
# `batched_mul_generic!`.
_rewrap_batched(t::Char, X) = t == 'N' ? X : t == 'T' ? batched_transpose(X) : batched_adjoint(X)

function NNlib._batched_gemm!(::Type{<:MtlArray}, transA::Char, transB::Char,
                              α::Number, A, B, β::Number, C)
    if MPSGraphs.supports(MPSGraphs.matmul!, C, A, B, α, β; tA=transA, tB=transB)
        MPSGraphs.matmul!(C, A, B, α, β; tA=transA, tB=transB)
    else
        batched_mul_generic!(C, _rewrap_batched(transA, A), _rewrap_batched(transB, B), α, β)
    end
    return C
end

# NNlib only tries a single gemm call for `BlasFloat`s, and multiplies every other eltype
# slice by slice. Send them all through the same stride analysis instead, so that
# `_batched_gemm!` above gets to ask Metal whether it can do the multiplication.
function NNlib._batched_mul(::Type{<:MtlArray{T}}, A, B) where {T}
    C = similar(A, T, (size(A, 1), size(B, 2), max(size(A, 3), size(B, 3))))
    return NNlib.batched_mul!(C, NNlib._copy_if_faster(A), NNlib._copy_if_faster(B))
end

# `α` and `β` must promote to this type for the single call to be tried. Half precision
# takes `Float32` coefficients too, as `MPSGraphs.matmul!` converts them to the eltype.
_scalar_type(::Type{T}) where {T} = T
_scalar_type(::Type{<:Union{Float16, BFloat16}}) = Float32

# Arrays of different eltypes do not match `MtlArray{T}`, and keep NNlib's generic method.
NNlib._batched_mul!(::Type{DT}, C, A, B, α::Number, β::Number) where {T, DT<:MtlArray{T}} =
    NNlib._batched_try_gemm!(DT, C, A, B, α, β, _scalar_type(T))

# Pretty-printing and conversion of a batched adjoint/transpose of an `MtlArray`,
# mirroring `NNlibCUDAExt`: route through the CPU to avoid scalar indexing.
const MtlBatchedAdjoint{T} = BatchedAdjoint{T, <:MtlArray{T}}
const MtlBatchedTranspose{T} = BatchedTranspose{T, <:MtlArray{T}}
const MtlBatchedAdjOrTrans{T} = Union{MtlBatchedAdjoint{T}, MtlBatchedTranspose{T}}
const WrappedMtlBatchedAdjOrTrans{T, N} = WrappedArray{T, N, MtlBatchedAdjOrTrans{T}, MtlBatchedAdjOrTrans{T}}

Base.print_array(io::IO, b::Union{MtlBatchedAdjOrTrans, WrappedMtlBatchedAdjOrTrans}) =
    Base.print_array(io, adapt(Array, b))
Base._show_nonempty(io::IO, b::Union{MtlBatchedAdjOrTrans, WrappedMtlBatchedAdjOrTrans}, prefix::String) =
    Base._show_nonempty(io, adapt(Array, b), prefix)
Base.show_vector(io::IO, b::Union{MtlBatchedAdjOrTrans, WrappedMtlBatchedAdjOrTrans}, opn, cls) =
    Base.show_vector(io, adapt(Array, b), opn, cls)

Base.convert(::Type{T}, b::Union{MtlBatchedAdjOrTrans, WrappedMtlBatchedAdjOrTrans}) where {T<:Array} =
    Base.convert(T, adapt(Array, b))
Base.Array{T, N}(b::Union{MtlBatchedAdjOrTrans, WrappedMtlBatchedAdjOrTrans}) where {T, N} =
    Array{T, N}(adapt(Array, b))
Base.collect(b::Union{MtlBatchedAdjOrTrans, WrappedMtlBatchedAdjOrTrans}) =
    collect(adapt(Array, b))

# The eltypes MPSGraph takes. Methods must bound `T` in their own `where` clause too:
# `MtlFloatArray{T, N} where {T, N}` introduces an unbounded `T` and matches any eltype.
const MtlFloat = Union{Float16, Float32}
const MtlFloatArray{T, N} = MtlArray{T, N} where {T<:MtlFloat, N}

function supports_mpsgraph_softmax(x::MtlArray, dims)
    return dims isa Integer && 1 <= dims <= ndims(x)
end

function NNlib.softmax!(y::MtlFloatArray{T, N}, x::MtlFloatArray{T, N};
                        dims = 1) where {T<:MtlFloat, N}
    supports_mpsgraph_softmax(x, dims) || return NNlib._softmax!(y, x; dims)
    return Metal.MPSGraphs.graph_softmax!(y, x; dims)
end

function NNlib.logsoftmax!(y::MtlFloatArray{T, N}, x::MtlFloatArray{T, N};
                           dims = 1) where {T<:MtlFloat, N}
    supports_mpsgraph_softmax(x, dims) || return NNlib._logsoftmax!(y, x; dims)
    return Metal.MPSGraphs.graph_logsoftmax!(y, x; dims)
end

function NNlib.∇softmax!(dx::MtlFloatArray{T, N}, dy::MtlFloatArray{T, N},
                         y::MtlFloatArray{T, N}; dims = 1) where {T<:MtlFloat, N}
    supports_mpsgraph_softmax(y, dims) || return NNlib._∇softmax!(dx, dy, y; dims)
    return Metal.MPSGraphs.graph_softmax_grad!(dx, dy, y; dims)
end

function NNlib.∇logsoftmax!(dx::MtlFloatArray{T, N}, dy::MtlFloatArray{T, N},
                            y::MtlFloatArray{T, N}; dims = 1) where {T<:MtlFloat, N}
    supports_mpsgraph_softmax(y, dims) || return NNlib._∇logsoftmax!(dx, dy, y; dims)
    return Metal.MPSGraphs.graph_logsoftmax_grad!(dx, dy, y; dims)
end

function supports_mpsgraph_conv(cdims)
    return cdims isa NNlib.DenseConvDims{2}
end

function NNlib.conv!(y::MtlFloatArray{T, 4}, x::MtlFloatArray{T, 4},
                     w::MtlFloatArray{T, 4}, cdims::NNlib.DenseConvDims{2};
                     kwargs...) where {T<:MtlFloat}
    if supports_mpsgraph_conv(cdims) && isempty(kwargs)
        return Metal.MPSGraphs.graph_conv!(y, x, w; stride=NNlib.stride(cdims),
                                           padding=NNlib.padding(cdims),
                                           dilation=NNlib.dilation(cdims),
                                           groups=NNlib.groupcount(cdims),
                                           flipkernel=NNlib.flipkernel(cdims))
    else
        return NNlib.conv_im2col!(y, x, w, cdims; kwargs...)
    end
end

function NNlib.∇conv_data!(dx::MtlFloatArray{T, 4}, dy::MtlFloatArray{T, 4},
                            w::MtlFloatArray{T, 4}, cdims::NNlib.DenseConvDims{2};
                            kwargs...) where {T<:MtlFloat}
    if supports_mpsgraph_conv(cdims) && isempty(kwargs)
        return Metal.MPSGraphs.graph_conv_data_grad!(dx, dy, w; stride=NNlib.stride(cdims),
                                                     padding=NNlib.padding(cdims),
                                                     dilation=NNlib.dilation(cdims),
                                                     groups=NNlib.groupcount(cdims),
                                                     flipkernel=NNlib.flipkernel(cdims))
    else
        return NNlib.∇conv_data_im2col!(dx, dy, w, cdims; kwargs...)
    end
end

function NNlib.∇conv_filter!(dw::MtlFloatArray{T, 4}, x::MtlFloatArray{T, 4},
                              dy::MtlFloatArray{T, 4}, cdims::NNlib.DenseConvDims{2};
                              kwargs...) where {T<:MtlFloat}
    if supports_mpsgraph_conv(cdims) && isempty(kwargs)
        return Metal.MPSGraphs.graph_conv_filter_grad!(dw, x, dy; stride=NNlib.stride(cdims),
                                                       padding=NNlib.padding(cdims),
                                                       dilation=NNlib.dilation(cdims),
                                                       groups=NNlib.groupcount(cdims),
                                                       flipkernel=NNlib.flipkernel(cdims))
    else
        return NNlib.∇conv_filter_im2col!(dw, x, dy, cdims; kwargs...)
    end
end

# 1D convolutions as 2D convolutions with a singleton second spatial dimension, so they also use
# MPSGraph (the im2col fallback calls CPU BLAS with Metal pointers).
_as_2d(a::MtlArray{T, 3}) where {T} = reshape(a, size(a, 1), 1, size(a, 2), size(a, 3))

function _cdims_2d(cdims::NNlib.DenseConvDims{1}, x4, w4)
    return NNlib.DenseConvDims(x4, w4; stride=(NNlib.stride(cdims)..., 1),
                               padding=(NNlib.padding(cdims)..., 0, 0),
                               dilation=(NNlib.dilation(cdims)..., 1),
                               groups=NNlib.groupcount(cdims),
                               flipkernel=NNlib.flipkernel(cdims))
end

function NNlib.conv!(y::MtlFloatArray{T, 3}, x::MtlFloatArray{T, 3},
                     w::MtlFloatArray{T, 3}, cdims::NNlib.DenseConvDims{1};
                     kwargs...) where {T}
    isempty(kwargs) || return NNlib.conv_im2col!(y, x, w, cdims; kwargs...)
    x4, w4 = _as_2d(x), _as_2d(w)
    NNlib.conv!(_as_2d(y), x4, w4, _cdims_2d(cdims, x4, w4))
    return y
end

function NNlib.∇conv_data!(dx::MtlFloatArray{T, 3}, dy::MtlFloatArray{T, 3},
                            w::MtlFloatArray{T, 3}, cdims::NNlib.DenseConvDims{1};
                            kwargs...) where {T}
    isempty(kwargs) || return NNlib.∇conv_data_im2col!(dx, dy, w, cdims; kwargs...)
    dx4, w4 = _as_2d(dx), _as_2d(w)
    NNlib.∇conv_data!(dx4, _as_2d(dy), w4, _cdims_2d(cdims, dx4, w4))
    return dx
end

function NNlib.∇conv_filter!(dw::MtlFloatArray{T, 3}, x::MtlFloatArray{T, 3},
                              dy::MtlFloatArray{T, 3}, cdims::NNlib.DenseConvDims{1};
                              kwargs...) where {T}
    isempty(kwargs) || return NNlib.∇conv_filter_im2col!(dw, x, dy, cdims; kwargs...)
    x4, dw4 = _as_2d(x), _as_2d(dw)
    NNlib.∇conv_filter!(dw4, x4, _as_2d(dy), _cdims_2d(cdims, x4, dw4))
    return dw
end

function supports_mpsgraph_pool(pdims)
    return pdims isa NNlib.PoolDims{2} && !NNlib.ceil_mode(pdims)
end

function NNlib.maxpool!(y::MtlFloatArray{T, 4}, x::MtlFloatArray{T, 4},
                        pdims::NNlib.PoolDims{2}; kwargs...) where {T<:MtlFloat}
    if supports_mpsgraph_pool(pdims) && isempty(kwargs)
        return Metal.MPSGraphs.graph_maxpool!(y, x; kernel=NNlib.kernel_size(pdims),
                                              stride=NNlib.stride(pdims),
                                              padding=NNlib.padding(pdims),
                                              dilation=NNlib.dilation(pdims))
    else
        return NNlib.maxpool_direct!(y, x, pdims; kwargs...)
    end
end

function NNlib.∇maxpool!(dx::MtlFloatArray{T, 4}, dy::MtlFloatArray{T, 4},
                         y::MtlFloatArray{T, 4}, x::MtlFloatArray{T, 4},
                         pdims::NNlib.PoolDims{2}; kwargs...) where {T<:MtlFloat}
    if supports_mpsgraph_pool(pdims) && isempty(kwargs)
        return Metal.MPSGraphs.graph_maxpool_grad!(dx, dy, x; kernel=NNlib.kernel_size(pdims),
                                                   stride=NNlib.stride(pdims),
                                                   padding=NNlib.padding(pdims),
                                                   dilation=NNlib.dilation(pdims))
    else
        return NNlib.∇maxpool_direct!(dx, dy, y, x, pdims; kwargs...)
    end
end

function NNlib.meanpool!(y::MtlFloatArray{T, 4}, x::MtlFloatArray{T, 4},
                         pdims::NNlib.PoolDims{2}; count_include_pad = true,
                         kwargs...) where {T<:MtlFloat}
    if supports_mpsgraph_pool(pdims) && isempty(kwargs)
        return Metal.MPSGraphs.graph_meanpool!(y, x; kernel=NNlib.kernel_size(pdims),
                                               stride=NNlib.stride(pdims),
                                               padding=NNlib.padding(pdims),
                                               dilation=NNlib.dilation(pdims),
                                               count_include_pad)
    else
        return NNlib.meanpool_direct!(y, x, pdims; count_include_pad, kwargs...)
    end
end

function NNlib.∇meanpool!(dx::MtlFloatArray{T, 4}, dy::MtlFloatArray{T, 4},
                          y::MtlFloatArray{T, 4}, x::MtlFloatArray{T, 4},
                          pdims::NNlib.PoolDims{2}; count_include_pad = true,
                          kwargs...) where {T<:MtlFloat}
    if supports_mpsgraph_pool(pdims) && isempty(kwargs)
        return Metal.MPSGraphs.graph_meanpool_grad!(dx, dy, x;
                                                    kernel=NNlib.kernel_size(pdims),
                                                    stride=NNlib.stride(pdims),
                                                    padding=NNlib.padding(pdims),
                                                    dilation=NNlib.dilation(pdims),
                                                    count_include_pad)
    else
        return NNlib.∇meanpool_direct!(dx, dy, y, x, pdims; count_include_pad,
                                       kwargs...)
    end
end

end
