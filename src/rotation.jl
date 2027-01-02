"""
    _rotate_coordinates(sinθ, cosθ, i, j, rotation_center, round_or_floor)

This rotates the coordinates and either applies round(nearest neighbour)
or floor for :bilinear interpolation)
"""
@inline function _rotate_coordinates(sinθ, cosθ, i, j, rotation_center, round_or_floor)
    y = i - rotation_center[1]
    x = j - rotation_center[2]
    yrot = cosθ * y - sinθ * x + rotation_center[1]
    xrot = sinθ * y + cosθ * x + rotation_center[2]
    yrot_f = round_or_floor(yrot)
    xrot_f = round_or_floor(xrot)
    yrot_int = round_or_floor(Int, yrot)
    xrot_int = round_or_floor(Int, xrot)
    return yrot, xrot, yrot_f, xrot_f, yrot_int, xrot_int
end


"""
   _bilinear_helper(yrot, xrot, yrot_f, xrot_f, yrot_int, xrot_int) 

Some helper variables
"""
@inline function _bilinear_helper(yrot, xrot, yrot_f, xrot_f)
    xdiff = (xrot - xrot_f)
    xdiff_1minus = 1 - xdiff
    ydiff = (yrot - yrot_f)
    ydiff_1minus = 1 - ydiff
    
    return ydiff, ydiff_1minus, xdiff, xdiff_1minus
end


"""
    _prepare_imrotate(arr, θ, rotation_center)

Prepate `sin` and `cos`, creates the output array and converts type
of `rotation_center` if required.
"""
function _prepare_imrotate(arr::AbstractArray{T}, θ, rotation_center) where T
    # needed for rotation matrix. The angle isn't an integer for an array of integers,
    # and `Float32` is supported on all GPUs
    R = real(T) <: Integer ? Float32 : real(T)
    θ = mod(R(θ), R(2π))
    rotation_center = R.(rotation_center)
    sinθ, cosθ = sincos(θ)
    out = similar(arr)
    fill!(out, 0)
    return sinθ, cosθ, rotation_center, out
end


"""
    _check_trivial_rotations!(out, arr, θ, rotation_center) 

When `θ = 0 || π /2 || π || 3/2 || π` and if `rotation_center` 
is in the middle of the array.
For an even array of size 4, the rotation_center would need to be 2.5.
For an odd array of size 5, the rotation_center would need to be 3.

In those cases, rotations are trivial just by reversing or swapping some axes.
"""
function _check_trivial_rotations!(out, arr, θ, rotation_center; adjoint=false)
    if iszero(θ)
        out .= arr
        return true 
    end
    # check for special cases where rotations are trivial
    if (iseven(size(arr, 1)) && iseven(size(arr, 2)) && 
        rotation_center[1] ≈ size(arr, 1) ÷ 2 + 0.5 && rotation_center[2] ≈ size(arr, 2) ÷ 2 + 0.5) ||
        (isodd(size(arr, 1)) && isodd(size(arr, 2)) && 
        (rotation_center[1] == size(arr, 1) ÷ 2 + 1 && rotation_center[2] == size(arr, 2) ÷ 2 + 1))
        # Reversed views rather than `reverse`, which has no GPU kernel in Metal.jl
        # before GPUArrays 12.
        flip1 = PermutedDimsArray(view(arr, size(arr, 1):-1:1, :, :, :), (2, 1, 3, 4))
        flip2 = PermutedDimsArray(view(arr, :, size(arr, 2):-1:1, :, :), (2, 1, 3, 4))
        # a quarter turn swaps the first two dimensions, so it fits in `out` only if they are equal
        issquare = size(arr, 1) == size(arr, 2)
        if issquare && θ ≈ π / 2
            out .= adjoint ? flip2 : flip1
            return true
        elseif θ ≈ π
            out .= view(arr, size(arr, 1):-1:1, size(arr, 2):-1:1, :, :)
            return true
        elseif issquare && θ ≈ 3 / 2 * π
            out .= adjoint ? flip1 : flip2
            return true
        end
    end

    return false
end


"""
    imrotate(arr::AbstractArray{T, 4}, θ; method=:bilinear, rotation_center=size(arr) .÷ 2 .+ 1)

Rotates an array in the first two dimensions around the center pixel `rotation_center`. 
The default value of `rotation_center` is defined such that there is a integer center pixel for even and odd sized arrays which it is rotated around.
For an even sized array of size `(4,4)` this would be `(3,3)`, for an odd array of size `(3,3)` this would be `(2,2)`
However, `rotation_center` can be also non-integer numbers if specified.

The angle `θ` is interpreted in radians.

The adjoint is defined with ChainRulesCore.jl. This method also runs with CUDA (and in principle all KernelAbstractions.jl supported backends).

# Keywords
* `method=:bilinear` for bilinear interpolation or `method=:nearest` for nearest neighbour
* `rotation_center=size(arr) .÷ 2 .+ 1` means there is a real center pixel around it is rotated.

# Examples
```julia-repl
julia> arr = zeros((4,4,1,1)); arr[2,2,1,1] = 1;

julia> arr
4×4×1×1 Array{Float64, 4}:
[:, :, 1, 1] =
 0.0  0.0  0.0  0.0
 0.0  1.0  0.0  0.0
 0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0

julia> NNlib.imrotate(arr, deg2rad(90)) # rotation around (3,3)
4×4×1×1 Array{Float64, 4}:
[:, :, 1, 1] =
 0.0  0.0  0.0  0.0
 0.0  0.0  0.0  1.0
 0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0

julia> NNlib.imrotate(arr, deg2rad(90), rotation_center=(2,2))
4×4×1×1 Array{Float64, 4}:
[:, :, 1, 1] =
 0.0  0.0  0.0  0.0
 0.0  1.0  0.0  0.0
 0.0  0.0  0.0  0.0
 0.0  0.0  0.0  0.0

julia> arr = zeros((3,3,1,1)); arr[1,2,1,1] = 1
1

julia> arr
3×3×1×1 Array{Float64, 4}:
[:, :, 1, 1] =
 0.0  1.0  0.0
 0.0  0.0  0.0
 0.0  0.0  0.0

julia> NNlib.imrotate(arr, deg2rad(45))
3×3×1×1 Array{Float64, 4}:
[:, :, 1, 1] =
 0.0  0.207107  0.0
 0.0  0.0       0.207107
 0.0  0.0       0.0

julia> NNlib.imrotate(arr, deg2rad(45), method=:nearest)
3×3×1×1 Array{Float64, 4}:
[:, :, 1, 1] =
 0.0  0.0  1.0
 0.0  0.0  0.0
 0.0  0.0  0.0
```
"""
function imrotate(arr::AbstractArray{T, 4}, θ; method=:bilinear, rotation_center::Tuple=size(arr) .÷ 2 .+ 1) where T
    if (T <: Integer && method==:nearest || !(T <: Integer)) == false
        throw(ArgumentError("If the array has an Int eltype, only method=:nearest is supported"))
    end
    # prepare out, the sin and cos and type of rotation_center
    sinθ, cosθ, rotation_center, out = _prepare_imrotate(arr, θ, rotation_center) 
    # such as 0°, 90°, 180°, 270° and only if the rotation_center is suitable
    _check_trivial_rotations!(out, arr, θ, rotation_center) && return out

    # KernelAbstractions specific
    backend = KernelAbstractions.get_backend(arr)
    if method == :bilinear
        kernel! = imrotate_kernel_bilinear!(backend)
    elseif method == :nearest
        kernel! = imrotate_kernel_nearest!(backend)
    else 
        throw(ArgumentError("No interpolation method such as $method"))
    end
    kernel!(out, arr, sinθ, cosθ, rotation_center, size(arr, 1), size(arr, 2), size(arr, 3),
            ndrange=_imrotate_ndrange(arr))
	return out
end


"""
    ∇imrotate(dy, arr::AbstractArray{T, 4}, θ; method=:bilinear,
                                               rotation_center=size(arr) .÷ 2 .+ 1)

Adjoint for `imrotate`. Gradient only with respect to `arr` and not `θ`.

# Arguments
* `dy`: input gradient 
* `arr`: Input from primal computation
* `θ`: rotation angle in radians
* `method=:bilinear` or `method=:nearest`
* `rotation_center=size(arr) .÷ 2 .+ 1` rotates around a real center pixel for even and odd sized arrays
"""
function ∇imrotate(dy, arr::AbstractArray{T, 4}, θ; method=:bilinear, 
                                               rotation_center::Tuple=size(arr) .÷ 2 .+ 1) where T
    
    sinθ, cosθ, rotation_center, out = _prepare_imrotate(arr, θ, rotation_center) 
    # for the adjoint, the trivial rotations go in the other direction!
    # pass dy and not arr
    _check_trivial_rotations!(out, dy, θ, rotation_center, adjoint=true) && return out

    backend = KernelAbstractions.get_backend(arr)
    if method == :bilinear
        kernel! = ∇imrotate_kernel_bilinear!(backend)
    elseif method == :nearest
        kernel! = ∇imrotate_kernel_nearest!(backend)
    else 
        throw(ArgumentError("No interpolation method such as $method"))
    end
    # don't pass arr but dy! 
    kernel!(out, dy, sinθ, cosθ, rotation_center, size(arr, 1), size(arr, 2), size(arr, 3),
            ndrange=_imrotate_ndrange(arr))
    return out
end


# Channels and batch share one dimension of the launch: the CPU backend of
# KernelAbstractions 0.10 is slow on 4-D ranges (JuliaGPU/KernelAbstractions.jl#913).
_imrotate_ndrange(arr) = (size(arr, 1), size(arr, 2), size(arr, 3) * size(arr, 4))

@inline function _channel_batch(cb, nchannels)
    b, c = divrem(cb - 1, nchannels)
    return c + 1, b + 1
end


@kernel function imrotate_kernel_nearest!(out, arr, sinθ, cosθ, rotation_center, imax, jmax, nchannels)
    i, j, cb = @index(Global, NTuple)
    c, b = _channel_batch(cb, nchannels)

    r(x...) = round(x..., RoundNearestTiesAway)
    _, _, _, _, yrot_int, xrot_int = _rotate_coordinates(sinθ, cosθ, i, j, rotation_center, r) 
    if 1 ≤ yrot_int ≤ imax && 1 ≤ xrot_int ≤ jmax
        @inbounds out[i, j, c, b] = arr[yrot_int, xrot_int, c, b]
    end
end


@kernel function imrotate_kernel_bilinear!(out, arr, sinθ, cosθ, rotation_center, imax, jmax, nchannels)
    i, j, cb = @index(Global, NTuple)
    c, b = _channel_batch(cb, nchannels)
    
    yrot, xrot, yrot_f, xrot_f, yrot_int, xrot_int = _rotate_coordinates(sinθ, cosθ, i, j, rotation_center, floor) 
    if 1 ≤ yrot_int ≤ imax - 1 && 1 ≤ xrot_int ≤ jmax - 1 

        ydiff, ydiff_1minus, xdiff, xdiff_1minus = 
            _bilinear_helper(yrot, xrot, yrot_f, xrot_f)
        @inbounds out[i, j, c, b] = 
            (   xdiff_1minus    * ydiff_1minus  * arr[yrot_int      , xrot_int      , c, b]
             +  xdiff_1minus    * ydiff         * arr[yrot_int + 1  , xrot_int      , c, b]
             +  xdiff           * ydiff_1minus  * arr[yrot_int      , xrot_int + 1  , c, b] 
             +  xdiff           * ydiff         * arr[yrot_int + 1  , xrot_int + 1  , c, b])
    end
end


@kernel function ∇imrotate_kernel_nearest!(out, arr, sinθ, cosθ, rotation_center, imax, jmax, nchannels)
    i, j, cb = @index(Global, NTuple)
    c, b = _channel_batch(cb, nchannels)

    r(x...) = round(x..., RoundNearestTiesAway)
    _, _, _, _, yrot_int, xrot_int = _rotate_coordinates(sinθ, cosθ, i, j, rotation_center, r) 
    if 1 ≤ yrot_int ≤ imax && 1 ≤ xrot_int ≤ jmax 
        Atomix.@atomic out[yrot_int, xrot_int, c, b] += arr[i, j, c, b]
    end
end


@kernel function ∇imrotate_kernel_bilinear!(out, arr, sinθ, cosθ, rotation_center, imax, jmax, nchannels)
    i, j, cb = @index(Global, NTuple)
    c, b = _channel_batch(cb, nchannels)

    yrot, xrot, yrot_f, xrot_f, yrot_int, xrot_int = _rotate_coordinates(sinθ, cosθ, i, j, rotation_center, floor) 
    if 1 ≤ yrot_int ≤ imax - 1 && 1 ≤ xrot_int ≤ jmax - 1
        o = arr[i, j, c, b]
        ydiff, ydiff_1minus, xdiff, xdiff_1minus = 
            _bilinear_helper(yrot, xrot, yrot_f, xrot_f)
        Atomix.@atomic out[yrot_int     ,   xrot_int    , c, b]  += xdiff_1minus    * ydiff_1minus * o
        Atomix.@atomic out[yrot_int + 1 ,   xrot_int    , c, b]  += xdiff_1minus    * ydiff      * o
        Atomix.@atomic out[yrot_int     ,   xrot_int + 1, c, b]  += xdiff           * ydiff_1minus * o
        Atomix.@atomic out[yrot_int + 1 ,   xrot_int + 1, c, b]  += xdiff           * ydiff      * o
    end
end


# is this rrule good? 
# no @thunk and @unthunk
function ChainRulesCore.rrule(::typeof(imrotate), arr::AbstractArray{T}, θ; 
                              method=:bilinear, rotation_center=size(arr) .÷ 2 .+ 1) where T
    res = imrotate(arr, θ; method, rotation_center)
    function pb_rotate(dy)
        ad = ∇imrotate(unthunk(dy), arr, θ; method, rotation_center)
        return NoTangent(), ad, NoTangent()
    end    

	return res, pb_rotate
end
