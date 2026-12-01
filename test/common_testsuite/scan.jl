function scan_testsuite(Backend)
    device(x) = adapt(Backend(), x)
    T = nameof(Backend) === :MetalBackend ? Float32 : Float64   # Metal has no Float64
    test_gpu = Backend != CPU
    rng = StableRNG(17)
    cumulative(x, s) = (Float32.(x .+ s), x .+ s)

    @testset "forward" begin
        x = reshape(collect(T(1):T(24)), 2, 3, 4)
        for dims in 1:3
            y, state = NNlib.scan(cumulative, device(x), zero(T); dims)
            expected = cumsum(x; dims)
            @test cpu(y) == expected
            @test eltype(y) == Float32
            @test cpu(state) == selectdim(expected, dims, size(x, dims))
        end

        y, state = NNlib.scan(cumulative, view(device(x), :, :, 1:1), zero(T); dims=3, checkpointing=true)
        @test cpu(y) == x[:, :, 1:1]
        @test cpu(state) == x[:, :, 1]
    end

    !test_gpu && @testset "errors" begin
        x = ones(2, 3, 4)
        @test_throws ArgumentError NNlib.scan(cumulative, x, 0.0; dims=4)
        @test_throws ArgumentError NNlib.scan(cumulative, x[:, :, 1:0], 0.0; dims=3)
        @test_throws ArgumentError NNlib.scan(cumulative, x, 0.0; dims=1, checkpointing=0)
        @test_throws DimensionMismatch NNlib.scan((x, s) -> (x[1:s], s + 1), ones(2, 2), 1; dims=2)
    end

    @testset "gradients" begin
        function recurrence(w, x, h0, c0; checkpointing)
            function cell(x_t, (h, c))
                h = tanh.(w .* x_t .+ h .+ c)
                return h, (h, c .+ h)
            end
            y, (h, c) = NNlib.scan(cell, x, (h0, c0); dims=2, checkpointing)
            return vcat(vec(y), vec(h), vec(c))
        end
        w, x = randn(rng, T, 2), randn(rng, T, 2, 5, 3) ./ 2
        h0, c0 = randn(rng, T, 2, 3) ./ 2, randn(rng, T, 2, 3) ./ 10
        loss = (f, xs...) -> sum(abs2, f(xs...))
        # Enzyme and Mooncake differentiate the loop itself, only the ChainRules rule checkpoints
        compare = test_gpu ? [AutoZygote(), AutoEnzyme()] : [AutoZygote(), AutoEnzyme(), AutoMooncake()]
        @test test_gradients((args...) -> recurrence(args...; checkpointing=2), w, x, h0, c0;
                             test_gpu, compare, loss)
        @test test_gradients((args...) -> recurrence(args...; checkpointing=false), w, x, h0, c0;
                             test_gpu, compare=AutoZygote(), loss)
    end
end
