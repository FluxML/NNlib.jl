@testset "scan" begin
    step(x, s) = (Float32.(x .+ s), x .+ s)
    x = reshape(collect(1.0:24.0), 2, 3, 4)
    for dims in 1:3
        y, state = NNlib.scan(step, x, 0.0; dims)
        expected = cumsum(x; dims)
        @test y == expected
        @test eltype(y) == Float32
        @test state == selectdim(expected, dims, size(x, dims))
    end

    y, state = NNlib.scan(step, view(x, :, :, 1:1), 0.0; dims=3, checkpointing=true)
    @test y == x[:, :, 1:1]
    @test state == x[:, :, 1]
    @test_throws ArgumentError NNlib.scan(step, x, 0.0; dims=4)
    @test_throws ArgumentError NNlib.scan(step, x[:, :, 1:0], 0.0; dims=3)
    @test_throws ArgumentError NNlib.scan(step, x, 0.0; dims=1, checkpointing=0)
    @test_throws DimensionMismatch NNlib.scan((x, s) -> (x[1:s], s + 1), ones(2, 2), 1; dims=2)

    @testset "reverse mode" begin
        function loss(w, x, h, c, checkpointing)
            function cell(x_t, (h, c))
                h = tanh.(w .* x_t .+ h .+ c)
                return h, (h, c .+ h)
            end
            y, (h, c) = NNlib.scan(cell, x, (h, c); dims=2, checkpointing)
            return sum(abs2, y) + sum(abs2, h) + sum(c)
        end
        args = ([0.2, 0.5], reshape(collect(0.1:0.1:1.0), 2, 5), [0.2, -0.3], [0.1, 0.0])
        expected = FiniteDifferences.grad(_default_fdm(), (args...) -> loss(args..., false), args...)
        for checkpointing in (false, 2)
            grads = gradient((args...) -> loss(args..., checkpointing), args...)
            @test all(isapprox.(grads, expected))
        end
    end
end
