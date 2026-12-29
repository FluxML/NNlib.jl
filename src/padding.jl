"""
    pad_zeros(x, pad::Tuple; [dims])
    pad_zeros(x, pad::Int; [dims])

Pad the array `x` with zeros.
Equivalent to [`pad_constant`](@ref) with the constant equal to 0. 
"""
pad_zeros(x::AbstractArray, pad; dims = :) =
  pad_constant(x, pad, 0; dims = dims)

"""
    pad_constant(x, pad::Tuple, val = 0; [dims = :])
    pad_constant(x, pad::Int, val = 0; [dims = :])

Pad the array `x` with the constant value `val`.

`pad` can be a tuple of integers.
If it is of some length `2 * length(dims)` that specifies the left and right padding size
for each of the dimensions in `dims` as `(l1, r1, ..., ln, rn)`. 
If supplied with a tuple of length `length(dims)` instead, it applies symmetric padding.
If `dims` is not given, it defaults to all dimensions.

For integer `pad` input, it is applied on both sides
on every dimension in `dims`.

See also [`pad_zeros`](@ref), [`pad_repeat`](@ref), [`pad_reflect`](@ref), [`pad_symmetric`](@ref), and [`pad_circular`](@ref).

```jldoctest
julia> r = reshape(1:4, 2, 2)
2×2 reshape(::UnitRange{Int64}, 2, 2) with eltype Int64:
 1  3
 2  4

julia> pad_constant(r, (1, 2, 3, 4), 8)
5×9 Matrix{Int64}:
 8  8  8  8  8  8  8  8  8
 8  8  8  1  3  8  8  8  8
 8  8  8  2  4  8  8  8  8
 8  8  8  8  8  8  8  8  8
 8  8  8  8  8  8  8  8  8

julia> pad_constant(r, 1, 8)
4×4 Matrix{Int64}:
 8  8  8  8
 8  1  3  8
 8  2  4  8
 8  8  8  8

julia> r = reshape(1:27, 3, 3, 3)
3×3×3 reshape(::UnitRange{Int64}, 3, 3, 3) with eltype Int64:
[:, :, 1] =
 1  4  7
 2  5  8
 3  6  9

[:, :, 2] =
 10  13  16
 11  14  17
 12  15  18

[:, :, 3] =
 19  22  25
 20  23  26
 21  24  27

julia> pad_constant(r, (2,1), dims = 1) # assymetric padding
6×3×3 Array{Int64, 3}:
[:, :, 1] =
 0  0  0
 0  0  0
 1  4  7
 2  5  8
 3  6  9
 0  0  0

[:, :, 2] =
  0   0   0
  0   0   0
 10  13  16
 11  14  17
 12  15  18
  0   0   0

[:, :, 3] =
  0   0   0
  0   0   0
 19  22  25
 20  23  26
 21  24  27
  0   0   0

julia> pad_constant(r, (2,1, 3), dims = (1,2)) # padding must always be either the same length as dims, or double it
ERROR: ArgumentError: Could not parse padding (2, 1, 3) and dims (1, 2)
Stacktrace:
[...]
```
"""
pad_constant(x::AbstractArray{T,N}, pad::Int, val = 0; dims = :) where {T,N} =
  pad_constant(x, gen_pad(pad, dims isa Colon ? dims : (dims...,), Val(N)), val)
pad_constant(x::AbstractArray{T,N}, pad::Tuple, val = 0; dims = :) where {T,N} =
  pad_constant(x, gen_pad(pad, dims isa Colon ? dims : (dims...,), Val(N)), val)

function pad_idx(pad, dims, N)
  is = zip( (2 .* dims) .- 1, (2 .* dims))
end

@inline tuplejoin(x) = x
@inline tuplejoin(x, y) = (x..., y...)
@inline tuplejoin(x, y, z...) = tuplejoin(tuplejoin(x, y), z...)

gen_pad(pad::Int, dims, ::Val{N}) where {N} = gen_pad(ntuple(_ -> pad, length(dims)), dims, Val(N))
gen_pad(pad::Int, dims::Colon, ::Val{N}) where {N} = ntuple(_ -> (pad, pad), Val(N))
gen_pad(pad, dims::Colon, ::Val{N}) where {N} = gen_pad(pad, ntuple(identity, Val(N)), Val(N))
gen_pad(pad, dims::Int, ::Val{N}) where {N} = gen_pad(pad, (dims,), Val(N))
gen_pad(pad::Int, dims::Int, ::Val{N}) where {N} = gen_pad((pad,pad), (dims,), Val(N))
function gen_pad(pad::NTuple{L,Int}, dims::NTuple{D,Int}, ::Val{N}) where {L,D,N}
  ntuple(Val(N)) do d
   if d in dims
     if L == D
       ix = findfirst(==(d), dims)
       (pad[ix], pad[ix])
     elseif L == 2D
       ix = findfirst(==(d), dims)
       (pad[2ix - 1], pad[2ix])
     else
       throw(ArgumentError("Could not parse padding $pad and dims $dims"))
     end
   else
     (0,0)
   end

  end
end


# Expects length(pad) == 2M
function pad_constant(x::AbstractArray{T,M}, pad::NTuple{N,Tuple{Int,Int}}, val = 0) where {T,M,N}
  sz, c = size_and_center(x, pad)
  res = fill!(similar(x, sz...), val)
  res[c...] = x
  res
end

function size_and_center(x, pad::NTuple{N,NTuple{2, Int}}) where N
  sz = ntuple(i -> pad[i][1] + pad[i][2], N) .+ size(x)
  center = broadcast((x,y) -> x .+ y, axes(x), ntuple(i -> pad[i][1], N))
  sz, center
end

function rrule(::typeof(pad_constant), x::AbstractArray{T,N},
               pad, val; dims = :) where {T,N}
  y = pad_constant(x, pad, val; dims = dims)
  function pad_constant_pullback(Δ)
    p = gen_pad(pad, dims, Val(N))
    outsize, center = size_and_center(x, p)
    (NoTangent(), @thunk(unthunk(Δ)[center...]), NoTangent(), NoTangent(),)
  end
  return y, pad_constant_pullback
end


# The one dimension padded by a 2-tuple `pad`. Besides an `Int`, `dims` may be a collection
# with a single dimension, e.g. `pad_reflect(x, 1)` on a 3-d array passes `dims = 1:1`.
single_pad_dim(dims::Integer) = Int(dims)
function single_pad_dim(dims)
  length(dims) == 1 ||
    throw(ArgumentError("The number of dims should be equal to the number of padding dimensions"))
  return Int(only(dims))
end

# Pad one dimension after the other with `f(x, (l, r), Val(d))`. By recursion rather than in a
# loop, where `d` isn't a compile-time constant and the output is inferred as `Any` (Flux#2926).
@inline function pad_each_dim(f, x::AbstractArray, pad::NTuple{M,Int}, dims) where M
  length(dims) == M ÷ 2 ||
    throw(ArgumentError("The number of dims should be equal to the number of padding dimensions"))
  return _pad_each_dim(f, x, pad, Tuple(dims))
end

@inline _pad_each_dim(f, x, pad::Tuple, ::Tuple{}) = x
@inline _pad_each_dim(f, x, pad::Tuple, dims::Tuple) =
  _pad_each_dim(f, f(x, (pad[1], pad[2]), Val(Int(dims[1]))), Base.tail(Base.tail(pad)), Base.tail(dims))

"""
    pad_repeat(x, pad::Tuple; [dims])
    pad_repeat(x, pad::Int; [dims])
 
Pad the array `x` repeating the values on the border.

`pad` can a tuple of integers `(l1, r1, ..., ln, rn)`
of some length `2n` that specifies the left and right padding size
for each of the dimensions in `dims`. If `dims` is not given, 
it defaults to the first `n` dimensions.

If `pad` is an integer, it is applied on both sides
on every dimension in `dims`. In this case, `dims` 
defaults to the first `ndims(x)-2` dimensions 
(i.e. excludes the channel and batch dimension). 

See also [`pad_reflect`](@ref), [`pad_symmetric`](@ref), [`pad_circular`](@ref), and [`pad_constant`](@ref).

```jldoctest
julia> r = reshape(1:9, 3, 3)
3×3 reshape(::UnitRange{Int64}, 3, 3) with eltype Int64:
 1  4  7
 2  5  8
 3  6  9

julia> pad_repeat(r, (1,2,3,4))
6×10 Matrix{Int64}:
 1  1  1  1  4  7  7  7  7  7
 1  1  1  1  4  7  7  7  7  7
 2  2  2  2  5  8  8  8  8  8
 3  3  3  3  6  9  9  9  9  9
 3  3  3  3  6  9  9  9  9  9
 3  3  3  3  6  9  9  9  9  9
```
"""
@inline pad_repeat(x::AbstractArray, pad::NTuple{M,Int};
                    dims = ntuple(identity, Val(M÷2))) where M =
  pad_each_dim(_pad_repeat, x, pad, dims)

# `dims` is forwarded as a `Val` so that `selectdim` and `cat` have a
# compile-time-constant dimension and the method stays type-stable (see #702).
@inline function pad_repeat(x::AbstractArray{F,N}, pad::NTuple{2,Int};
                    dims = 1) where {F,N}
  return _pad_repeat(x, pad, Val(single_pad_dim(dims)))
end

function _pad_repeat(x::AbstractArray{F,N}, pad::NTuple{2,Int},
                     ::Val{dims}) where {F,N,dims}
  lpad, rpad = pad

  # The border slices are copied since Enzyme crashes on `repeat` of a view (Julia 1.13).
  xlborder = copy(selectdim(x, dims, 1:1))
  nrepl = ntuple(i -> i == dims ? lpad : 1, Val(N))
  xl = repeat(xlborder, outer = nrepl)

  n = size(x, dims)
  xrborder = copy(selectdim(x, dims, n:n))
  nrepr = ntuple(i -> i == dims ? rpad : 1, Val(N))
  xr = repeat(xrborder, outer = nrepr)

  return cat(xl, x, xr; dims=Val(dims))
end

"""
    pad_reflect(x, pad::Tuple; [dims])
    pad_reflect(x, pad::Int; [dims])

Pad the array `x` reflecting its values across the border.

`pad` can a tuple of integers `(l1, r1, ..., ln, rn)`
of some length `2n` that specifies the left and right padding size
for each of the dimensions in `dims`. If `dims` is not given, 
it defaults to the first `n` dimensions.

If `pad` is an integer, it is applied on both sides
on every dimension in `dims`. In this case, `dims` 
defaults to the first `ndims(x)-2` dimensions 
(i.e. excludes the channel and batch dimension). 

See also [`pad_repeat`](@ref), [`pad_symmetric`](@ref), [`pad_circular`](@ref), and [`pad_constant`](@ref).

```jldoctest
julia> r = reshape(1:9, 3, 3)
3×3 reshape(::UnitRange{Int64}, 3, 3) with eltype Int64:
 1  4  7
 2  5  8
 3  6  9

julia> pad_reflect(r, (1,2,1,2))
6×6 Matrix{Int64}:
 5  2  5  8  5  2
 4  1  4  7  4  1
 5  2  5  8  5  2
 6  3  6  9  6  3
 5  2  5  8  5  2
 4  1  4  7  4  1
```
"""
@inline pad_reflect(x::AbstractArray, pad::NTuple{M,Int};
                    dims = ntuple(identity, Val(M÷2))) where M =
  pad_each_dim(_pad_reflect, x, pad, dims)

# `dims` is forwarded as a `Val` so that `selectdim` and `cat` below have a
# compile-time-constant dimension. Otherwise the return type of `cat(...; dims)`
# widens to `Any` (a runtime `dims` is type-unstable), which propagates up
# through `stft` (see https://github.com/FluxML/NNlib.jl/issues/702). The
# `@inline` lets a literal `dims` keyword constant-propagate into `Val(dims)`.
@inline function pad_reflect(
  x::AbstractArray{F,N}, pad::NTuple{2,Int}; dims = 1,
) where {F,N}
  return _pad_reflect(x, pad, Val(single_pad_dim(dims)))
end

function _pad_reflect(
  x::AbstractArray{F,N}, pad::NTuple{2,Int}, ::Val{dims},
) where {F,N,dims}
  lpad, rpad = pad
  n = size(x, dims)
  # Reversed ranges rather than `reverse`, which has no GPU kernel in Metal.jl
  # before GPUArrays 12. A zero `pad` gives an empty range.
  xl = selectdim(x, dims, lpad+1:-1:2)
  xr = selectdim(x, dims, n-1:-1:n-rpad)
  return cat(xl, x, xr; dims=Val(dims))
end

"""
    pad_symmetric(x, pad::Tuple; [dims])
    pad_symmetric(x, pad::Int; [dims])

Pad the array `x` reflecting its values symmetrically across the border, i.e. the border values of `x` are present in the padding values, in contrast to [`pad_reflect`](@ref).

`pad` can a tuple of integers `(l1, r1, ..., ln, rn)`
of some length `2n` that specifies the left and right padding size
for each of the dimensions in `dims`. If `dims` is not given, 
it defaults to the first `n` dimensions.

If `pad` is an integer, it is applied on both sides
on every dimension in `dims`. In this case, `dims` 
defaults to the first `ndims(x)-2` dimensions 
(i.e. excludes the channel and batch dimension). 

See also [`pad_repeat`](@ref), [`pad_reflect`](@ref), [`pad_circular`](@ref), and [`pad_constant`](@ref).

```jldoctest
julia> r = reshape(1:9, 3, 3)
3×3 reshape(::UnitRange{Int64}, 3, 3) with eltype Int64:
 1  4  7
 2  5  8
 3  6  9

julia> pad_symmetric(r, (1,2,1,2))
6×6 Matrix{Int64}:
 1  1  4  7  7  4
 1  1  4  7  7  4
 2  2  5  8  8  5
 3  3  6  9  9  6
 3  3  6  9  9  6
 2  2  5  8  8  5
```
"""
@inline pad_symmetric(x::AbstractArray, pad::NTuple{M,Int};
                    dims = ntuple(identity, Val(M÷2))) where M =
  pad_each_dim(_pad_symmetric, x, pad, dims)

# `dims` is forwarded as a `Val` so that `selectdim` and `cat` have a
# compile-time-constant dimension and the method stays type-stable (see #702).
@inline function pad_symmetric(
  x::AbstractArray{F,N}, pad::NTuple{2,Int}; dims = 1,
) where {F,N}
  return _pad_symmetric(x, pad, Val(single_pad_dim(dims)))
end

function _pad_symmetric(
  x::AbstractArray{F,N}, pad::NTuple{2,Int}, ::Val{dims},
) where {F,N,dims}
  lpad, rpad = pad
  n = size(x, dims)
  xl = selectdim(x, dims, lpad:-1:1)
  xr = selectdim(x, dims, n:-1:n-rpad+1)
  return cat(xl, x, xr; dims=Val(dims))
end

"""
    pad_circular(x, pad::Tuple; [dims])
    pad_circular(x, pad::Int; [dims])

Pad the array `x` "circularly" across the border by wrapping around values from the opposite side of `x`. 

`pad` can a tuple of integers `(l1, r1, ..., ln, rn)`
of some length `2n` that specifies the left and right padding size
for each of the dimensions in `dims`. If `dims` is not given, 
it defaults to the first `n` dimensions.

If `pad` is an integer, it is applied on both sides
on every dimension in `dims`. In this case, `dims` 
defaults to the first `ndims(x)-2` dimensions 
(i.e. excludes the channel and batch dimension). 

The pad length on either side in any dimension must not exceed the
size of `x` in that dimension, i.e. `pad_circular` is not able to create abitrary sized tilings of `x`.

See also [`pad_repeat`](@ref), [`pad_reflect`](@ref), [`pad_symmetric`](@ref), and [`pad_constant`](@ref).

```jldoctest
julia> r = reshape(1:9, 3, 3)
3×3 reshape(::UnitRange{Int64}, 3, 3) with eltype Int64:
 1  4  7
 2  5  8
 3  6  9

julia> pad_circular(r, (1,2,1,2))
6×6 Matrix{Int64}:
 9  3  6  9  3  6
 7  1  4  7  1  4
 8  2  5  8  2  5
 9  3  6  9  3  6
 7  1  4  7  1  4
 8  2  5  8  2  5
```
"""
@inline pad_circular(x::AbstractArray, pad::NTuple{M,Int};
                    dims = ntuple(identity, Val(M÷2))) where M =
  pad_each_dim(_pad_circular, x, pad, dims)

# `dims` is forwarded as a `Val` so that `selectdim` and `cat` have a
# compile-time-constant dimension and the method stays type-stable (see #702).
@inline function pad_circular(x::AbstractArray{F,N}, pad::NTuple{2,Int};
                     dims = 1) where {F,N}
  return _pad_circular(x, pad, Val(single_pad_dim(dims)))
end

function _pad_circular(x::AbstractArray{F,N}, pad::NTuple{2,Int},
                       ::Val{dims}) where {F,N,dims}
  lpad, rpad = pad
  n = size(x, dims)

  xl = selectdim(x, dims, n-lpad+1:n)
  xr = selectdim(x, dims, 1:rpad)
  return cat(xl, x, xr; dims=Val(dims))
end

# Convenience methods for symmetric and homogeneous padding.
# `@inline` so a literal scalar `dims` (e.g. `pad_reflect(x, n; dims=1)` from
# `stft`) constant-propagates into the type-stable `Val`-based kernels above.
@inline pad_repeat(x::AbstractArray{F,N}, pad::Int; dims=ntuple(identity, Val(max(N-2, 0)))) where {F,N} =
  pad_repeat(x, ntuple(_ -> pad, 2length(dims)); dims = dims)
@inline pad_reflect(x::AbstractArray{F,N}, pad::Int; dims=ntuple(identity, Val(max(N-2, 0)))) where {F,N} =
  pad_reflect(x, ntuple(_ -> pad, 2length(dims)); dims = dims)
@inline pad_symmetric(x::AbstractArray{F,N}, pad::Int; dims=ntuple(identity, Val(max(N-2, 0)))) where {F,N} =
  pad_symmetric(x, ntuple(_ -> pad, 2length(dims)); dims = dims)
@inline pad_circular(x::AbstractArray{F,N}, pad::Int; dims=ntuple(identity, Val(max(N-2, 0)))) where {F,N} =
  pad_circular(x, ntuple(_ -> pad, 2length(dims)); dims = dims)

