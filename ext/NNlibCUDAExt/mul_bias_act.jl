# The epilogue of a cuBLASLt product adds the bias, and can apply `gelu`, as the product is
# written.

const LtFloat = Union{Float16,BFloat16,Float32,Float64}

# `nothing` for an activation to apply after the product. cuBLASLt's GELU is `gelu_tanh`, but
# with an error of 4e-6 in Float32 and 3e-10 in Float64: it is used in half precision only.
lt_epilogue(σ, ::Type) = nothing
lt_epilogue(::typeof(identity), ::Type) = CUBLAS.CUBLASLT_EPILOGUE_BIAS
lt_epilogue(::typeof(NNlib.gelu_tanh), ::Type{<:Union{Float16,BFloat16}}) =
    CUBLAS.CUBLASLT_EPILOGUE_GELU_BIAS

# cuBLASLt's RELU returns 0 for NaN, and so does cuDNN's, which `relu.(y)` calls when cuDNN is
# loaded. `relu.(y .+ b)` keeps NaN, so nothing is fused for `relu`.
lt_fuses(σ) = true
lt_fuses(::typeof(relu)) = false

lt_scale_type(::Type{T}) where {T} = T
lt_scale_type(::Type{BFloat16}) = Float32

# An upper bound: most algorithms need no workspace. Without one, products with a long inner
# dimension and a small output are up to 18× slower.
const LT_MAX_WORKSPACE = UInt64(32 * 2^20)

lt_set!(set, object, attribute, value) = set(object[], attribute, Ref(value), sizeof(value))

lt_destroy(destroy, object) = object[] == C_NULL || destroy(object[])

lt_alignment(A) = UInt32(1) << min(8, trailing_zeros(UInt(pointer(A))))

# `y .= σ.(W * x .+ b)`, or return `false` with `y` untouched where cuBLASLt does not apply.
# The algorithm is not cached here, as cuBLASLt has a cache of its own.
function lt_mul_bias_act!(y::DenseCuMatrix{T}, W::DenseCuMatrix{T}, x::DenseCuMatrix{T},
                          b::DenseCuVector{T}, σ) where {T<:LtFloat}
    m, k = size(W)
    n = size(x, 2)
    size(x, 1) == k && size(y) == (m, n) && length(b) == m || return false
    # `mul!` is faster for a single row
    m > 1 && k > 0 && n > 0 || return false
    compute_type = CUBLAS.gemmExComputeType(T, T, T, m, k, n)  # that of `mul!`
    compute_type === nothing && return false
    S = lt_scale_type(T)

    desc = Ref{CUBLAS.cublasLtMatmulDesc_t}(C_NULL)
    layoutW, layoutx, layouty = ntuple(_ -> Ref{CUBLAS.cublasLtMatrixLayout_t}(C_NULL), 3)
    pref = Ref{CUBLAS.cublasLtMatmulPreference_t}(C_NULL)
    try
        CUBLAS.cublasLtMatmulDescCreate(desc, compute_type, S)
        CUBLAS.cublasLtMatrixLayoutCreate(layoutW, T, m, k, m)
        CUBLAS.cublasLtMatrixLayoutCreate(layoutx, T, k, n, k)
        CUBLAS.cublasLtMatrixLayoutCreate(layouty, T, m, n, m)
        CUBLAS.cublasLtMatmulPreferenceCreate(pref)

        set_desc!(args...) = lt_set!(CUBLAS.cublasLtMatmulDescSetAttribute, desc, args...)
        set_desc!(CUBLAS.CUBLASLT_MATMUL_DESC_EPILOGUE, lt_epilogue(σ, T))
        set_desc!(CUBLAS.CUBLASLT_MATMUL_DESC_BIAS_POINTER, pointer(b))

        set_pref!(args...) = lt_set!(CUBLAS.cublasLtMatmulPreferenceSetAttribute, pref, args...)
        set_pref!(CUBLAS.CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, LT_MAX_WORKSPACE)
        # Don't accumulate parts of a product in BFloat16.
        S === T || set_pref!(CUBLAS.CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                             UInt32(CUBLAS.CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE))
        # Views can be aligned to less than the 256 bytes that cuBLASLt assumes.
        set_pref!(CUBLAS.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, lt_alignment(W))
        set_pref!(CUBLAS.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, lt_alignment(x))
        set_pref!(CUBLAS.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, lt_alignment(y))
        set_pref!(CUBLAS.CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, lt_alignment(y))

        cublas_handle = CUBLAS.handle()
        GC.@preserve cublas_handle b begin
            # A cuBLAS handle is valid as a cuBLASLt one.
            handle = reinterpret(CUBLAS.cublasLtHandle_t,
                                 Base.unsafe_convert(CUBLAS.cublasHandle_t, cublas_handle))
            result = Ref{CUBLAS.cublasLtMatmulHeuristicResult_t}()
            count = Ref{Cint}(0)
            status = CUBLAS.unchecked_cublasLtMatmulAlgoGetHeuristic(handle, desc[],
                layoutW[], layoutx[], layouty[], layouty[], pref[], 1, result, count)
            status == CUBLAS.CUBLAS_STATUS_SUCCESS && count[] > 0 || return false

            workspace = CuVector{UInt8}(undef, result[].workspaceSize)
            CUBLAS.cublasLtMatmul(handle, desc[], Ref(one(S)), W, layoutW[], x, layoutx[],
                Ref(zero(S)), y, layouty[], y, layouty[], Ref(result[].algo),
                workspace, sizeof(workspace), CUDA.stream())
            CUDA.unsafe_free!(workspace)
        end
    finally
        lt_destroy(CUBLAS.cublasLtMatmulPreferenceDestroy, pref)
        foreach(l -> lt_destroy(CUBLAS.cublasLtMatrixLayoutDestroy, l), (layoutW, layoutx, layouty))
        lt_destroy(CUBLAS.cublasLtMatmulDescDestroy, desc)
    end
    return true
end

function NNlib.mul_bias_act!(y::DenseCuMatrix{T}, W::DenseCuMatrix{T}, x::DenseCuMatrix{T},
                             b::DenseCuVector{T}, σ=identity) where {T<:LtFloat}
    # Enzyme and Mooncake differentiate this code, and can't see through the library call.
    if lt_fuses(σ) && !NNlib.within_gradient(W)
        if lt_epilogue(σ, T) === nothing
            lt_mul_bias_act!(y, W, x, b, identity) && return bias_act!(σ, y, false)
        else
            lt_mul_bias_act!(y, W, x, b, σ) && return y
        end
    end
    return bias_act!(σ, LinearAlgebra.mul!(y, W, x), b)
end

function NNlib.mul_bias_act(W::DenseCuMatrix{T}, x::DenseCuMatrix{T}, b::DenseCuVector{T},
                            σ) where {T<:LtFloat}
    NNlib.within_gradient(W) && return bias_act!(σ, W * x, b)
    return mul_bias_act!(similar(x, size(W, 1), size(x, 2)), W, x, b, σ)
end

# Only the bias is fused here, as the derivative of `gelu` needs its input.
function ChainRulesCore.rrule(cfg::RuleConfig{>:HasReverseMode}, ::typeof(mul_bias_act),
                              W::DenseCuMatrix{T}, x::DenseCuMatrix{T}, b::DenseCuVector{T},
                              σ) where {T<:LtFloat}
    y, back = if lt_fuses(σ)
        rrule(cfg, bias_act!, σ, mul_bias_act(W, x, b, identity), false)
    else
        rrule(cfg, bias_act!, σ, W * x, b)
    end
    function mul_bias_act_pullback(Δ)
        dz = unthunk(back(Δ)[3])
        return NoTangent(), @thunk(dz * x'), @thunk(W' * dz), NNlib._unbroadcast(dz, b), NoTangent()
    end
    return y, mul_bias_act_pullback
end
