const CUDAExt = Base.get_extension(NNlib, :NNlibCUDAExt)

@testset "mul_bias_act" begin
    data(T, m, k, n) = T.(randn(Float32, m, k) / 5), T.(randn(Float32, k, n)), T.(randn(Float32, m))
    tol(T) = 20 * Float64(eps(T))

    @testset "$T, $σ" for T in (Float16, BFloat16, Float32, Float64), σ in (identity, relu, gelu, tanh)
        # The last product has a long inner dimension, which cuBLASLt splits.
        for (m, k, n) in ((40, 30, 20), (1, 30, 20), (30, 1, 1), (16, 4096, 32))
            W, x, b = data(T, m, k, n)
            dW, dx, db = CuArray.((W, x, b))
            y = σ.(Float64.(W) * Float64.(x) .+ Float64.(b))
            dy = mul_bias_act(dW, dx, db, σ)
            @test dy isa CuMatrix{T}
            @test Float64.(Array(dy)) ≈ y rtol=tol(T)
            CUDAExt.lt_epilogue(σ, T) === nothing && continue
            supported = CUDA.CUBLAS.gemmExComputeType(T, T, T, m, k, n) !== nothing
            @test CUDAExt.lt_mul_bias_act!(dy, dW, dx, db, σ) == (m > 1 && supported)
        end
    end

    # The `relu` of cuBLASLt, at some shapes, and that of cuDNN return 0 for NaN.
    @testset "NaN, $T, $σ" for T in (Float16, BFloat16, Float32, Float64), σ in (identity, relu, gelu)
        for (m, k, n) in ((30, 1, 1), (256, 128, 64))
            W, x, b = data(T, m, k, n)
            W[3, 1] = NaN
            y = Array(mul_bias_act(CuArray.((W, x, b))..., σ))
            @test isnan.(y) == ((1:m) .== 3) .* trues(1, n)
        end
    end
    @testset "NaN in the forward pass of the rrule" begin
        W, x, b = CuArray.(data(Float32, 256, 128, 64))
        W[3:3, 1:1] .= NaN
        loss, _ = Zygote.withgradient(W -> sum(abs2, mul_bias_act(W, x, b, relu)), W)
        @test isnan(loss)
    end

    @testset "fallbacks" begin
        W, x, b = data(Float32, 6, 5, 4)
        dW, dx, db = CuArray.((W, x, b))
        for (W, x, b, dW, dx, db) in (
                (W, x[:, 1], b, dW, dx[:, 1], db),               # vector
                (W, x, false, dW, dx, false),                    # no bias
                (W, x, b[1:1], dW, dx, db[1:1]),                 # bias that broadcasts
                (W, W', b, dW, dW', db),                         # wrapper
                (W, x[:, 1:0], b, dW, dx[:, 1:0], db),           # empty
                (W, Float64.(x), b, dW, CuArray(Float64.(x)), db))
            @test Array(mul_bias_act(dW, dx, db, relu)) ≈ relu.(W * x .+ b)
        end
        @test_throws DimensionMismatch mul_bias_act(dW, dW, db)
        @test_throws DimensionMismatch mul_bias_act(dW, dx, db[1:3])
    end

    @testset "views at any alignment, $T" for T in (BFloat16, Float32)
        W, x, b = data(T, 33, 17, 9)
        dW, dx, db = CuArray.((W, x, b))
        y = mul_bias_act(W[:, 2:16], x[1:15, :], b)
        yv = view(CuArray{T}(undef, 33, 10), :, 2:10)
        mul_bias_act!(yv, view(dW, :, 2:16), dx[1:15, :], db)
        @test Float32.(Array(yv)) ≈ Float32.(y) rtol=tol(T)
    end

    # Each task has its own stream, and passes its own bias. `runtests.jl` gives this file a
    # worker with 2 threads.
    @testset "concurrent tasks" begin
        W, x, _ = CuArray.(data(Float32, 64, 64, 256))
        Wx = Array(W * x)
        tasks = map(1:16) do i
            Threads.@spawn all(1:20) do _
                Array(mul_bias_act(W, x, CUDA.fill(Float32(i), 64))) ≈ Wx .+ i
            end
        end
        @test all(fetch, tasks)
    end

    # Nothing is fused for `relu`, and only the bias for `gelu`.
    @testset "gradient, $σ" for σ in (relu, gelu)
        W, x, b = randn(4, 3), randn(3, 5), randn(4)
        gputest((W, x, b) -> mul_bias_act(W, x, b, σ), W, x, b)
    end
    @testset "gradient of a bias that broadcasts" begin
        gputest((W, x, b) -> mul_bias_act(W, x, b, gelu), randn(4, 3), randn(3, 5), randn(1))
    end
    @testset "gradient in half precision" begin
        T = BFloat16
        args = data(T, 8, 6, 5)
        g = gradient((W, x, b) -> sum(abs2, mul_bias_act(W, x, b, gelu)), CuArray.(args)...)
        g64 = gradient((W, x, b) -> sum(abs2, gelu.(W * x .+ b)), map(a -> Float64.(a), args)...)
        for (g, g64) in zip(g, g64)
            @test eltype(g) == T
            @test Float64.(Array(g)) ≈ g64 rtol=10*tol(T)
        end
    end
    @testset "second derivative" begin
        W, x, b = randn(4, 3), randn(3, 5), randn(4)
        penalty(W, x, b) = sum(abs2, gradient(x -> sum(abs2, mul_bias_act(W, x, b, tanh)), x)[1])
        g = gradient(penalty, W, x, b)
        dg = gradient(penalty, CuArray.((W, x, b))...)
        @test all(((a, b),) -> a ≈ Array(b), zip(g, dg))
    end

    # Mooncake traces the generic code.
    @testset "Mooncake" begin
        W, x, b = Float32.(randn(4, 3)), Float32.(randn(3, 5)), Float32.(randn(4))
        loss(W, x, b) = sum(abs2, mul_bias_act(W, x, b, relu))
        _, g = withgradient(loss, AutoMooncake(), CuArray.((W, x, b))...)
        @test all(((a, b),) -> a ≈ Array(b), zip(gradient(loss, W, x, b), g))
    end
end
