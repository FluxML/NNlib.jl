using NNlib: ∇logsoftmax, ∇logsoftmax!, ∇softmax, ∇softmax!, logsoftmax, logsoftmax!,
             softmax, softmax!

@testset "softmax" begin
    for (T, atol) in ((Float16, 1f-2), (Float32, 1f-5))
        @testset "$T dims=$dims" for dims in (1, 2, 3)
            x = randn(T, 5, 4, 3)
            dy = randn(T, size(x))
            gx = DEVICE(x)
            gdy = DEVICE(dy)

            y = softmax(x; dims)
            gy = softmax(gx; dims)
            @test Array(gy) ≈ y atol=atol

            out = similar(gx)
            @test Array(softmax!(out, gx; dims)) ≈ y atol=atol

            dx = ∇softmax(dy, y; dims)
            gdx = ∇softmax(gdy, gy; dims)
            @test Array(gdx) ≈ dx atol=atol
            @test Array(∇softmax!(similar(gx), gdy, gy; dims)) ≈ dx atol=atol

            y = logsoftmax(x; dims)
            gy = logsoftmax(gx; dims)
            @test Array(gy) ≈ y atol=atol
            @test Array(logsoftmax!(out, gx; dims)) ≈ y atol=atol

            dx = ∇logsoftmax(dy, y; dims)
            gdx = ∇logsoftmax(gdy, gy; dims)
            @test Array(gdx) ≈ dx atol=atol
            @test Array(∇logsoftmax!(similar(gx), gdy, gy; dims)) ≈ dx atol=atol
        end
    end
end

@testset "softmax fallback dims" begin
    x = randn(Float32, 3, 4, 2)
    gx = DEVICE(x)
    @test Array(softmax(gx; dims = :)) ≈ softmax(x; dims = :) atol=1f-5
    @test Array(logsoftmax(gx; dims = (1, 2))) ≈ logsoftmax(x; dims = (1, 2)) atol=1f-5
end

@testset "softmax with eltypes MPSGraph doesn't take" begin
    # e.g. ForwardDiff duals: these must take the generic path, not MPSGraph
    val(A) = map(d -> d.value, Array(A))
    par(A) = map(d -> d.partials[1], Array(A))
    x = Dual.(randn(Float32, 5, 4), randn(Float32, 5, 4))
    dy = Dual.(randn(Float32, 5, 4), randn(Float32, 5, 4))
    for (f, ∇f) in ((softmax, ∇softmax), (logsoftmax, ∇logsoftmax))
        y = f(x; dims=1)
        gy = f(DEVICE(x); dims=1)
        @test val(gy) ≈ val(y) atol=1f-5
        @test par(gy) ≈ par(y) atol=1f-5
        dx = ∇f(dy, y; dims=1)
        gdx = ∇f(DEVICE(dy), DEVICE(y); dims=1)
        @test val(gdx) ≈ val(dx) atol=1f-5
        @test par(gdx) ≈ par(dx) atol=1f-5
    end
end
