@testset "mul_bias_act" begin
    W, b = randn(3, 4), randn(3)
    @testset "x of size $(size(x)), $σ" for x in (randn(4), randn(4, 5)), σ in (identity, relu, tanh, cbrt)
        y = σ.(W * x .+ b)
        @test @inferred(mul_bias_act(W, x, b, σ)) ≈ y
        @test @inferred(mul_bias_act(W, x, false, σ)) ≈ σ.(W * x)
        out = similar(y)
        @test @inferred(mul_bias_act!(out, W, x, b, σ)) === out
        @test out ≈ y
    end

    x = randn(4, 5)
    @test mul_bias_act(W, x) ≈ W * x
    @test mul_bias_act(W, x, b) ≈ W * x .+ b
    @test_throws DimensionMismatch mul_bias_act(W, x', b)
    @test_throws Exception mul_bias_act(W, x, true)

    # `bias_act!` does not overwrite these
    Wi, xi, bi = rand(-3:3, 3, 4), rand(-3:3, 4, 5), rand(-3:3, 3)
    @test mul_bias_act!(zeros(Int, 3, 5), Wi, xi, bi, relu) == relu.(Wi * xi .+ bi)

    @test test_gradients((W, x, b) -> mul_bias_act(W, x, b, tanh), W, x, b)
end
