# Tests for batched_mul on Metal, see https://github.com/FluxML/NNlib.jl/issues/581
@testset "batched_mul" begin
    A = randn(Float32, 3, 4, 5)
    B = randn(Float32, 4, 6, 5)

    # plain, and with batched transpose / adjoint wrappers on either side
    @test test_gradients(batched_mul, A, B; test_gpu=true, atol=1f-3)
    @test test_gradients((a, b) -> batched_mul(batched_transpose(a), b),
                  randn(Float32, 4, 3, 5), B; test_gpu=true, atol=1f-3)
    @test test_gradients((a, b) -> batched_mul(a, batched_adjoint(b)),
                  A, randn(Float32, 6, 4, 5); test_gpu=true, atol=1f-3)
    @test test_gradients((a, b) -> batched_mul(batched_transpose(a), batched_adjoint(b)),
                  randn(Float32, 4, 3, 5), randn(Float32, 6, 4, 5); test_gpu=true, atol=1f-3)

    # PermutedDimsArray(_, (2,1,3)) is understood as a batched transpose
    @test test_gradients((a, b) -> batched_mul(PermutedDimsArray(a, (2, 1, 3)), b),
                  randn(Float32, 4, 3, 5), B; test_gpu=true, atol=1f-3)

    # one operand lacking a batch index reshapes/broadcasts the batch dimension,
    # which MPS cannot do natively (falls back to the generic per-slice path)
    @test test_gradients(batched_mul, A, randn(Float32, 4, 6); test_gpu=true, atol=1f-3)
    @test test_gradients(batched_mul, randn(Float32, 7, 3), A; test_gpu=true, atol=1f-3)
    @test test_gradients(batched_mul, randn(Float32, 3, 4, 1), B; test_gpu=true, atol=1f-3)  # broadcast batch

    # regard B as a batch of vectors: A[:,:,k] * b[:,k]
    @test test_gradients(batched_vec, randn(Float32, 4, 5, 3), randn(Float32, 5, 3); test_gpu=true, atol=1f-3)

    # tiny arrays previously tripped MPS bugs (the original report)
    for n in (1, 2, 3)
        @test test_gradients(batched_mul, randn(Float32, n, n, 2), randn(Float32, n, n, 2); test_gpu=true, atol=1f-3)
    end

    @test gputest(DEVICE, batched_mul, randn(Float16, 8, 8, 4), randn(Float16, 8, 8, 4);
                  checkgrad=false)

    # an eltype that Metal cannot multiply reaches the extension too, and falls back
    @test gputest(DEVICE, batched_mul, rand(Int32(-3):Int32(3), 3, 4, 5),
                  rand(Int32(-3):Int32(3), 4, 6, 5); checkgrad=false)
end

@testset "batched_mul half precision ($T)" for T in (Float16, BFloat16)
    # these are not `BlasFloat`s, yet take the single MPSGraph call like `Float32`, not
    # NNlib's per-slice fallback. Count the debug messages that the fallback logs.
    function fallbacks(f)
        logger = Test.TestLogger(min_level=Base.CoreLogging.Debug)
        Base.CoreLogging.with_logger(f, logger)
        return count(l -> l._module === NNlib, logger.logs)
    end

    @testset "batch sizes $na, $nb; transposed $ta, $tb" for (na, nb) in ((3, 3), (1, 3)),
            ta in (false, true), tb in (false, true)
        a = T.(randn(Float32, ta ? (7, 5, na) : (5, 7, na)))
        b = T.(randn(Float32, tb ? (9, 7, nb) : (7, 9, nb)))
        wrapA = ta ? batched_transpose : identity
        wrapB = tb ? batched_adjoint : identity
        ref = batched_mul(wrapA(Float32.(a)), wrapB(Float32.(b)))
        # not `DEVICE`, which converts `BFloat16` to `Float32`
        A, B = wrapA(MtlArray(a)), wrapB(MtlArray(b))

        out = batched_mul(A, B)
        @test eltype(out) == T
        @test Float32.(Array(out)) ≈ ref rtol=2f-2

        # `Float32` coefficients are accepted too
        c = T.(randn(Float32, size(ref)))
        C = MtlArray(c)
        n = fallbacks(() -> batched_mul!(C, A, B, 0.12345f0, 0.23456f0))
        @test Float32.(Array(C)) ≈ 0.12345f0 .* ref .+ 0.23456f0 .* Float32.(c) rtol=2f-2
        # broadcasting a size-1 batch may need the fallback, depending on the Metal version
        na == nb && @test n == 0
    end
end

@testset "batched_mul ComplexF32" begin
    # complex takes the MPSGraph call too, where the adjoint is its conjugating 'C' flag
    A, B = randn(ComplexF32, 4, 3, 5), randn(ComplexF32, 4, 6, 5)
    @test gputest(DEVICE, (a, b) -> batched_mul(batched_transpose(a), b), A, B; checkgrad=false)
    @test gputest(DEVICE, (a, b) -> batched_mul(batched_adjoint(a), b), A, B; checkgrad=false)
    @test gputest(DEVICE, (a, b) -> batched_mul(batched_adjoint(a), batched_adjoint(b)),
                  A, randn(ComplexF32, 6, 4, 5); checkgrad=false)
    α, β = 2f0 + 1f0im, 3f0 - 1f0im
    @test gputest(DEVICE, (a, b, c) -> batched_mul!(copy(c), batched_adjoint(a), b, α, β),
                  A, B, randn(ComplexF32, 3, 6, 5); checkgrad=false)
end

@testset "batched_mul! (5-arg, in-place)" begin
    A = randn(Float32, 3, 4, 5)
    B = randn(Float32, 4, 6, 5)
    C = randn(Float32, 3, 6, 5)
    Ag, Bg, Cg = DEVICE(A), DEVICE(B), DEVICE(C)

    Cref = copy(C)
    batched_mul!(Cref, A, B, 2f0, 3f0)
    batched_mul!(Cg, Ag, Bg, 2f0, 3f0)
    @test Array(Cg) ≈ Cref atol=1f-3

    # a destination that is a strided view is not an `MtlArray`, so it must not reach MPSGraph
    D = randn(Float32, 3, 6, 9)
    Dg = DEVICE(D)
    batched_mul!(view(D, :, :, 1:2:9), A, B, 2f0, 3f0)
    batched_mul!(view(Dg, :, :, 1:2:9), Ag, Bg, 2f0, 3f0)
    @test Array(Dg) ≈ D atol=1f-3
end

@testset "BatchedAdjOrTrans display & conversion" begin
    x = rand(Float32, 3, 4, 2)
    y = DEVICE(x)

    # the array body, dropping the summary line whose eltype/container differs
    body(a) = @view split(sprint((io, v) -> show(io, MIME"text/plain"(), v), a), '\n')[2:end]

    for f in (batched_adjoint, batched_transpose)
        @test Array(f(y)) == Array(f(x))
        @test collect(f(y)) == collect(f(x))
        @test sprint(show, f(y)) == sprint(show, f(x))
        @test body(f(y)) == body(f(x))
        # reshape of a batched adjoint/transpose still avoids scalar indexing
        @test Array(reshape(f(y), 12, 2)) == Array(reshape(f(x), 12, 2))
        @test body(reshape(f(y), 12, 2)) == body(reshape(f(x), 12, 2))
    end
end
