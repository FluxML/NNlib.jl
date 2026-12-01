module NNlibForwardDiffExt

using ForwardDiff: ForwardDiff
using NNlib: NNlib

NNlib.within_gradient(x::ForwardDiff.Dual) = true
NNlib.within_gradient(x::AbstractArray{<:ForwardDiff.Dual}) = true

# Strip the dual part before writing batch statistics back into (plain-typed)
# running-mean/var buffers (see NNlib's `_update_running_stats!`).
NNlib._value(x::ForwardDiff.Dual) = ForwardDiff.value(x)

# Dual numbers in an optional argument of `ssd_scan` or `gated_delta_rule` (`D`,
# `initial_state`) are carried through, see `NNlib.dual_eltype`.
NNlib.dual_eltype(x::AbstractArray{<:ForwardDiff.Dual}) = eltype(x)

# The output of a scan in the precision `S` of its input `x`, when a dual number in another
# argument made it dual: the primal values are rounded to `S` as for plain numbers, so that
# e.g. a comparison takes the same branch under ForwardDiff, and the partials are kept.
NNlib.scan_output(y::AbstractArray{<:ForwardDiff.Dual}, ::Type{S}) where {S<:AbstractFloat} =
    round_primal.(y, S)

round_primal(x::Real, ::Type{S}) where {S} = oftype(x, S(x))
round_primal(x::ForwardDiff.Dual{Tg}, ::Type{S}) where {Tg,S} =
    ForwardDiff.Dual{Tg}(round_primal(ForwardDiff.value(x), S), ForwardDiff.partials(x))

end
