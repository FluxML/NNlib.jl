module NNlibForwardDiffExt

using ForwardDiff: ForwardDiff, Dual
using NNlib: NNlib

NNlib.within_gradient(x::Dual) = true
NNlib.within_gradient(x::AbstractArray{<:Dual}) = true

# Strip the dual part before writing batch statistics back into (plain-typed)
# running-mean/var buffers (see NNlib's `_update_running_stats!`).
NNlib._value(x::Dual) = ForwardDiff.value(x)

# `dropout` draws its random mask in the value type, as `rand!` cannot produce `Dual`s.
NNlib._rand_eltype(::Type{Dual{T,V,N}}) where {T,V,N} = NNlib._rand_eltype(V)

function NNlib._bilinear(f::F, a::AbstractArray{D}, b::AbstractArray{<:Real},
                         args...; kwargs...) where {F,D<:Dual}
    return _bilinear_dual(f, D, a, b, args...; kwargs...)
end

function NNlib._bilinear(f::F, a::AbstractArray{<:Real}, b::AbstractArray{D},
                         args...; kwargs...) where {F,D<:Dual}
    return _bilinear_dual(f, D, a, b, args...; kwargs...)
end

function NNlib._bilinear(f::F, a::AbstractArray{<:Dual}, b::AbstractArray{<:Dual},
                         args...; kwargs...) where {F}
    return _bilinear_dual(f, promote_type(eltype(a), eltype(b)), a, b, args...; kwargs...)
end

_bilinear_dual(f::F, ::Type, args...; kwargs...) where {F} = f(args...; kwargs...)

function _bilinear_dual(f::F, ::Type{Dual{Tag,V,P}}, a, b, args...; kwargs...) where {F,Tag,V,P}
    # A dual coefficient (e.g. alpha) needs its own product rule.
    any(x -> x isa Dual, values(kwargs)) && return f(a, b, args...; kwargs...)

    # Peel one tag at a time so nested duals retain their inner partials.
    has_a_partials = a isa AbstractArray{<:Dual{Tag}}
    has_b_partials = b isa AbstractArray{<:Dual{Tag}}
    av = has_a_partials ? ForwardDiff.value.(a) : a
    bv = has_b_partials ? ForwardDiff.value.(b) : b
    y = NNlib._bilinear(f, av, bv, args...; kwargs...)
    partials = ntuple(Val(P)) do i
        if has_a_partials
            dy = NNlib._bilinear(f, ForwardDiff.partials.(a, i), bv, args...; kwargs...)
            if has_b_partials
                dy .+= NNlib._bilinear(f, av, ForwardDiff.partials.(b, i), args...; kwargs...)
            end
            return dy
        end
        return NNlib._bilinear(f, av, ForwardDiff.partials.(b, i), args...; kwargs...)
    end
    make_dual(value, ps...) = Dual{Tag}(value, ps)
    return make_dual.(y, partials...)
end

# Dual numbers in an optional argument of `ssd_scan` or `gated_delta_rule` (`D`,
# `initial_state`) are carried through, see `NNlib.dual_eltype`.
NNlib.dual_eltype(x::AbstractArray{<:ForwardDiff.Dual}) = eltype(x)

# A scan output of dual numbers, from a dual in another argument than `x`, as duals at the
# precision of `x`, consistent with a dual `x` and with the plain call.
NNlib.scan_output(y::AbstractArray{<:ForwardDiff.Dual}, x::AbstractArray{<:AbstractFloat}) =
    with_value_type(eltype(y), eltype(x)).(y)
with_value_type(::Type{ForwardDiff.Dual{Tg,V,N}}, ::Type{S}) where {Tg,V,N,S} =
    ForwardDiff.Dual{Tg,with_value_type(V, S),N}
with_value_type(::Type{<:Real}, ::Type{S}) where {S} = S

end
