# Run with `NNLIB_TEST_REACTANT=true`, which needs Reactant in the test environment (see
# `.github/workflows/ci.yml`).
using Reactant: Reactant, @jit
using Enzyme: Enzyme
using Zygote: Zygote

@testset "Reactant: scan" begin
    function cell(x_t, (h, c))
        h = tanh.(x_t .+ h .+ c)
        return h, (h, c .+ h)
    end
    function run_scan(x, h, c, checkpointing; kws...)
        return NNlib.scan(cell, view(x, :, 2:size(x, 2), :), (h, c); dims=2, checkpointing, kws...)
    end
    x = randn(rng, Float32, 2, 8, 2) ./ 4
    h, c = zeros(Float32, 2, 2), ones(Float32, 2, 2) ./ 10
    rx, rh, rc = Reactant.to_rarray.((x, h, c))
    checkpointing = isdefined(Reactant, :Periodic) ? 2 : true

    y, state = run_scan(x, h, c, checkpointing)
    ry, rstate = @jit run_scan(rx, rh, rc, checkpointing)
    @test Array(ry) ≈ y
    @test all(isapprox.(map(Array, rstate), state))
    @test Array(rh) == h
    @test Array(rc) == c

    hlo = sprint(show, Reactant.@code_hlo optimize="enzyme-batch" run_scan(rx, rh, rc, checkpointing))
    @test count("stablehlo.while", hlo) == 1
    @test occursin("enable_checkpointing", hlo)
    @test !occursin(r"disable_min_?cut", hlo)
    if checkpointing === 2
        @test occursin("checkpoint_period = 3", hlo)
        hlo = sprint(show, Reactant.@code_hlo optimize="enzyme-batch" run_scan(rx, rh, rc, Reactant.Periodic(2)))
        @test occursin("checkpoint_period = 2", hlo)
    end

    strategy = isdefined(Reactant, :Binomial) ? Reactant.Binomial(2) : true
    hlo = sprint(show, Reactant.@code_hlo optimize="enzyme-batch" run_scan(rx, rh, rc, strategy; mincut=false))
    @test occursin(r"disable_min_?cut", hlo)
    if strategy !== true
        @test occursin("binomial_checkpointing", hlo)
    end

    function loss(x, h, c)
        y, (h, c) = run_scan(x, h, c, checkpointing)
        return sum(abs2, y) + sum(abs2, h) + sum(c)
    end
    grad(x, h, c) = Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(loss), x, h, c)
    @test all(isapprox.(map(Array, @jit(grad(rx, rh, rc))), Zygote.gradient(loss, x, h, c)))
end

@testset "Reactant: scan carry" begin
    x = reshape(collect(1f0:5f0), 1, :)
    s = zeros(Float32, 1)
    rx, rs = Reactant.to_rarray.((x, s))
    delay(x, s) = NNlib.scan((a, b) -> (a .+ b, a), x, s; dims=2)
    y, state = delay(x, s)
    ry, rstate = @jit delay(rx, rs)
    @test Array(ry) == y
    @test Array(rstate) == state

    function aliased_scan(w, x)
        function cell(a, s)
            s === nothing && return (w, (h=w, c=w, prev=w))
            h = s.h .+ s.prev .+ w .+ a
            c = 2 .* s.c
            return h .+ c, (h=h, c=c, prev=h)
        end
        return NNlib.scan(cell, x, nothing; dims=2)
    end
    w = ones(Float32, 1)
    rw = Reactant.to_rarray(w)
    y, state = aliased_scan(w, x)
    ry, rstate = @jit aliased_scan(rw, rx)
    @test Array(ry) == y
    @test map(Array, rstate) == state
    @test Array(rw) == w
end

# Reactant traces `BFloat16` as `TracedRNumber{BFloat16}`, for which `NNlibReactantExt`
# keeps the half-precision contract of the untraced functions.
@testset "Reactant: half precision" begin
    x = BFloat16.(randn(Float32, 8, 5, 3))
    g, b = randn(Float32, 8), randn(Float32, 8)
    rx, rg, rb = Reactant.to_rarray.((x, g, b))
    close(a, b) = isapprox(Float32.(Array(a)), Float32.(b); rtol=2f-2)

    @testset "layernorm" begin
        y = @jit NNlib.layernorm(rg, rb, rx)
        @test eltype(y) == BFloat16
        @test close(y, NNlib.layernorm(g, b, x))
        @test_throws ArgumentError @jit NNlib.layernorm(Reactant.to_rarray(BFloat16.(g)), rb, rx)
    end

    @testset "batchnorm" begin
        gc, bc = randn(Float32, 5), randn(Float32, 5)
        y = @jit NNlib.batchnorm(Reactant.to_rarray(gc), Reactant.to_rarray(bc), rx)
        @test eltype(y) == BFloat16
        @test close(y, NNlib.batchnorm(gc, bc, x))
    end

    @testset "rmsnorm" begin
        y = @jit NNlib.rmsnorm(rg, rx)
        @test eltype(y) == BFloat16
        @test close(y, NNlib.rmsnorm(g, x))
    end

    @testset "logsumexp" begin
        y = @jit NNlib.logsumexp(rx; dims=1)
        @test eltype(y) == Float32
        @test close(y, NNlib.logsumexp(x; dims=1))
    end

    @testset "layernorm gradient" begin
        f(g, b, x) = sum(abs2, Float32.(NNlib.layernorm(g, b, x)))
        grad(g, b, x) = Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), g, b, x)
        dg, db, dx = @jit grad(rg, rb, rx)
        @test eltype(dg) == Float32
        @test eltype(dx) == BFloat16
        for (d, d0) in zip((dg, db, dx), Zygote.gradient(f, g, b, x))
            @test close(d, d0)
        end
    end
end

# Under Reactant, `batchnorm` with the statistics of the batch lowers to
# `stablehlo.batch_norm_training`, and the other normalizations take the variance about a
# detached mean (see `NNlibReactantExt`).
@testset "Reactant: normalization" begin
    x = randn(Float32, 6, 5, 4, 3)
    g, b = 1 .+ randn(Float32, 4) ./ 10, randn(Float32, 4) ./ 10
    rx, rg, rb = Reactant.to_rarray.((x, g, b))
    close(a, b) = isapprox(Array(a), b; rtol=1f-4, atol=1f-5)

    @testset "batchnorm" begin
        μ, σ² = zeros(Float32, 4), ones(Float32, 4)
        rμ, rσ² = Reactant.to_rarray.((μ, σ²))
        y = @jit NNlib.batchnorm(rg, rb, rx, rμ, rσ², 0.1f0)
        @test close(y, NNlib.batchnorm(g, b, x, μ, σ², 0.1f0))
        @test close(rμ, μ)
        @test close(rσ², σ²)
        @test close(@jit(NNlib.batchnorm(rg, rb, rx, rμ, rσ², 0.1f0; training=false)),
                    NNlib.batchnorm(g, b, x, μ, σ², 0.1f0; training=false))
        @test close(@jit(NNlib.batchnorm(nothing, nothing, rx)), NNlib.batchnorm(nothing, nothing, x))
    end

    @testset "$name gradient" for (name, f) in (
            ("batchnorm", (g, b, x) -> sum(abs2, NNlib.batchnorm(g, b, x) .- x)),
            ("instancenorm", (g, b, x) -> sum(abs2, NNlib.instancenorm(g, b, x) .- x)),
            ("groupnorm", (g, b, x) -> sum(abs2, NNlib.groupnorm(g, b, x, 2) .- x)))
        grad(g, b, x) = Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(f), g, b, x)
        for (d, d0) in zip(@jit(grad(rg, rb, rx)), Zygote.gradient(f, g, b, x))
            @test close(d, d0)
        end
    end
end

@testset "Reactant: mul_bias_act" begin
    args = randn(rng, Float32, 4, 3), randn(rng, Float32, 3, 5), randn(rng, Float32, 4)
    rargs = Reactant.to_rarray.(args)
    for σ in (identity, gelu)
        @test Array(@jit mul_bias_act(rargs..., σ)) ≈ mul_bias_act(args..., σ)
    end

    loss(W, x, b) = sum(abs2, mul_bias_act(W, x, b, gelu))
    grad(W, x, b) = Enzyme.gradient(Enzyme.Reverse, Enzyme.Const(loss), W, x, b)
    @test all(isapprox.(map(Array, @jit(grad(rargs...))), Zygote.gradient(loss, args...)))
end
