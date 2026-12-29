"""
    NNlib.scan(f, x, state; dims, checkpointing=false, mincut=true) -> (y, final_state)

Run the recurrence `f(x_t, state) -> (y_t, next_state)` on `x` in order, where
`x_t = selectdim(x, dims, t)`. Return the outputs stacked along `dims` and the
last state. The first step determines the element type and axes of each output
slice. Each `y_t` must be an array with those axes. The step may also return the
two values in a named tuple. An empty time axis throws an `ArgumentError`.

With a ChainRules reverse-mode AD system such as Zygote, `checkpointing=true`
saves the state every `isqrt(size(x, dims))` steps, and a positive integer `n`
saves it every `n` steps. The pullback recomputes each block from its saved state,
so `f` must be deterministic and must leave its inputs unmodified. By default,
the pullback saves the intermediate values for all steps.

Reactant traces the recurrence as a loop. The state must keep the same structure
and array shapes after the first step. Its traced leaves are carried by value,
with independent wrappers between steps. `checkpointing=true` uses Reactant's automatic
checkpointing. An integer `n` requests an interval of `n` steps by choosing
`Reactant.Periodic(cld(size(x, dims) - 1, n))` on versions that support it.
Reactant partitions the loop according to that checkpoint count. When tracing,
you can also pass a strategy such as `Reactant.Binomial(budget)`. With `mincut=true`, the
default of `Reactant.@trace`, Enzyme chooses by a min-cut which values of the loop body
to cache for the reverse pass and which to recompute. It has no effect on other backends.

# Examples

```jldoctest
julia> step(x, s) = (x + s, x + s);

julia> y, state = NNlib.scan(step, [1 2 3; 4 5 6], [0, 0]; dims=2);

julia> y
2×3 Matrix{Int64}:
 1  3   6
 4  9  15

julia> state
2-element Vector{Int64}:
  6
 15
```
"""
Base.@constprop :aggressive function scan(f, x::AbstractArray, state; dims::Integer,
                                         checkpointing=false, mincut::Bool=true)
    times = _scan_times(x, dims)
    _scan_checkpoint_period(checkpointing, length(times))
    return _scan_steps((x_t, carry, _) -> f(x_t, carry), x, state, Val(Int(dims)), times)
end

function _scan_times(x, dims)
    1 <= dims <= ndims(x) || throw(ArgumentError("scan dimension $dims is out of range"))
    times = axes(x, Int(dims))
    isempty(times) && throw(ArgumentError("scan requires a nonempty time axis"))
    return times
end

function _scan_checkpoint_period(checkpointing, nsteps)
    checkpointing === false && return 0
    checkpointing === true && return isqrt(nsteps)
    checkpointing isa Integer && checkpointing > 0 && return Int(min(checkpointing, nsteps))
    throw(ArgumentError("checkpointing must be a Bool or a positive integer"))
end

function _scan_output_axes(y, dims, nsteps)
    y isa AbstractArray || throw(ArgumentError("scan step outputs must be arrays"))
    dims <= ndims(y) + 1 ||
        throw(ArgumentError("cannot insert time axis $dims into a $(ndims(y))-dimensional output"))
    return ntuple(Val(ndims(y) + 1)) do i
        return i == dims ? Base.OneTo(nsteps) : axes(y, i < dims ? i : i - 1)
    end
end

function _scan_steps(step, x, state, ::Val{dims}, times) where {dims}
    t0 = first(times)
    y_t, state = step(selectdim(x, dims, t0), state, 1)
    y = similar(y_t, _scan_output_axes(y_t, dims, length(times)))
    y0 = first(axes(y, dims))
    selectdim(y, dims, y0) .= y_t
    for i in 2:length(times)
        y_t, state = step(selectdim(x, dims, t0 + (i - 1)), state, i)
        dest = selectdim(y, dims, y0 + (i - 1))
        y_t isa AbstractArray && axes(y_t) == axes(dest) ||
            throw(DimensionMismatch("scan step outputs must have axes $(axes(dest))"))
        dest .= y_t
    end
    return y, state
end

function _scan_step_rrule(cfg, f, x_t, state)
    result, back = rrule_via_ad(cfg, f, x_t, state)
    project_y = ProjectTo(result[1])
    project_x = ProjectTo(x_t)
    Result = typeof(result)
    function step_pullback(dy, dstate)
        cotangents = (project_y(dy), dstate)
        Δ = if Result <: Union{NamedTuple,Pair}
            Tangent{Result}(; NamedTuple{fieldnames(Result)}(cotangents)...)
        else
            Tangent{Result}(cotangents...)
        end
        df, dx, ds = back(Δ)
        return unthunk(df), project_x(unthunk(dx)), unthunk(ds)
    end
    return result, step_pullback
end

function rrule(cfg::RuleConfig{>:HasReverseMode}, ::typeof(scan), f, x::AbstractArray, state;
               dims::Integer, checkpointing=false, mincut::Bool=true)
    times = _scan_times(x, dims)
    dim = Int(dims)
    nsteps = length(times)
    period = _scan_checkpoint_period(checkpointing, nsteps)
    checkpointed = period > 0
    blocksize = checkpointed ? period : nsteps
    nblocks = cld(nsteps, blocksize)
    # The first step can change the carry type, and different steps can have different pullbacks.
    tape = Vector{Any}(undef, checkpointed ? nblocks : nsteps)

    y, final_state = _scan_steps(x, state, Val(dim), times) do x_t, carry, i
        if checkpointed
            block, offset = divrem(i - 1, blocksize)
            iszero(offset) && (tape[block + 1] = carry)
            return f(x_t, carry)
        end
        result, tape[i] = _scan_step_rrule(cfg, f, x_t, carry)
        return result
    end

    project_x = ProjectTo(x)
    project_state = ProjectTo(state)
    function scan_pullback(Δ)
        Δ = unthunk(Δ)
        Δ isa AbstractZero && return (NoTangent(), Δ, Δ, Δ)
        dy, dstate = unthunk(Δ[1]), unthunk(Δ[2])
        df, dx = ZeroTangent(), nothing
        pullbacks = checkpointed ? Vector{Any}(undef, blocksize) : tape
        for block in nblocks:-1:1
            offset = (block - 1) * blocksize
            count = min(nsteps - offset, blocksize)
            if checkpointed
                carry = tape[block]
                for j in 1:count
                    x_t = selectdim(x, dim, first(times) + (offset + j - 1))
                    (_, carry), pullbacks[j] = _scan_step_rrule(cfg, f, x_t, carry)
                end
            end
            for j in count:-1:1
                i = offset + j - 1
                dy_t = dy isa AbstractZero ? dy : selectdim(dy, dim, first(axes(dy, dim)) + i)
                df_t, dx_t, dstate = pullbacks[j](dy_t, dstate)
                df = df + df_t
                if !(dx_t isa AbstractZero)
                    T = dx === nothing ? eltype(dx_t) : promote_type(eltype(dx), eltype(dx_t))
                    T = isconcretetype(T) && T <: Number ? T : Any
                    if dx === nothing
                        dx = fill!(similar(x, T, axes(x)), T === Any ? ZeroTangent() : zero(T))
                    elseif T !== eltype(dx)
                        promoted = similar(x, T, axes(x))
                        promoted .= dx
                        dx = promoted
                    end
                    selectdim(dx, dim, first(times) + i) .= dx_t
                end
            end
        end
        return NoTangent(), df, project_x(dx === nothing ? ZeroTangent() : dx), project_state(dstate)
    end
    return (y, final_state), scan_pullback
end
