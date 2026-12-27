function causal_conv1d_testsuite(Backend)
    device(x) = adapt(Backend(), x)
    T = nameof(Backend) === :MetalBackend ? Float32 : Float64   # Metal has no Float64
    test_gpu = Backend != CPU
    rng = StableRNG(17)

    # the convolution with loops, and the last `K - 1` inputs
    function conv_reference(x, w, bias, state)
        K, C = size(w)
        n, b = size(x, 2), size(x, 3)
        xs = cat(something(state, zeros(eltype(x), C, K - 1, b)), x; dims=2)
        y = [sum(w[j, c] * xs[c, t + j - 1, i] for j in 1:K) + (bias === nothing ? 0 : bias[c])
             for c in 1:C, t in 1:n, i in 1:b]
        return y, xs[:, (end - K + 2):end, :]
    end
    conv(x, w; state=nothing, kws...) =
        cpu.(NNlib.causal_conv1d(device(x), device(w); state=device(state), kws...))

    @testset "forward, K = $K" for K in (1, 2, 4, 17, 33)
        x, w = randn(rng, T, 6, 9, 2), randn(rng, T, K, 6)
        bias, state = randn(rng, T, 6), randn(rng, T, 6, K - 1, 2)
        for bias in (nothing, bias), state in (nothing, state)
            y, new_state = conv(x, w; bias=device(bias), state)
            y_ref, state_ref = conv_reference(x, w, bias, state)
            @test y ≈ y_ref
            @test new_state ≈ state_ref
        end

        # in pieces, or token by token, from the state of the previous piece
        y, new_state = conv(x, w; state)
        y1, state1 = conv(x[:, 1:4, :], w; state)
        y2, state2 = conv(x[:, 5:9, :], w; state=state1)
        @test cat(y1, y2; dims=2) ≈ y
        @test state2 ≈ new_state
        s = state
        for t in 1:9
            yt, s = conv(x[:, t:t, :], w; state=s)
            @test yt ≈ y[:, t:t, :]
        end
        @test s ≈ new_state

        # in a batch padded on the right, the state at the end of each sequence
        for lengths in ([4, 9], device([4, 9]), [0, 2])
            y, new_state = conv(x, w; state, lengths)
            for (i, n) in enumerate(cpu(lengths))
                y_ref, state_ref = conv_reference(x[:, 1:n, i:i], w, nothing, state[:, :, i:i])
                @test y[:, 1:n, i:i] ≈ y_ref
                @test new_state[:, :, i:i] ≈ state_ref
            end
        end
        @test conv(x, w; state, lengths=9)[2] ≈ conv(x, w; state)[2]

        # a single token, past the end of the first sequence
        y1, state1 = conv(x[:, 1:1, :], w; bias=device(bias), state, lengths=[0, 1])
        y_ref, state_ref = conv_reference(x[:, 1:1, :], w, bias, state)
        @test y1 ≈ y_ref
        @test state1 ≈ cat(state[:, :, 1:1], state_ref[:, :, 2:2]; dims=3)
        @test conv(x[:, 1:1, :], w)[1] ≈ conv_reference(x[:, 1:1, :], w, nothing, nothing)[1]
    end

    @testset "types and errors" begin
        x, w = device(randn(rng, Float32, 6, 9, 2)), device(randn(rng, Float32, 4, 6))
        y, s = @inferred NNlib.causal_conv1d(x, w; bias=device(randn(rng, Float32, 6)))
        @test eltype(y) == eltype(s) == Float32 && size(y) == (6, 9, 2) && size(s) == (6, 3, 2)
        y16, _ = NNlib.causal_conv1d(Float16.(x), Float16.(w))
        @test eltype(y16) == Float16
        @test cpu(y16) ≈ cpu(NNlib.causal_conv1d(x, w)[1]) rtol=1e-2
        @test_throws DimensionMismatch NNlib.causal_conv1d(x, device(randn(rng, Float32, 4, 5)))
        @test_throws DimensionMismatch NNlib.causal_conv1d(x, w; bias=device(randn(rng, Float32, 5)))
        @test_throws DimensionMismatch NNlib.causal_conv1d(x, w; state=device(randn(rng, Float32, 6, 4, 2)))
        @test_throws ArgumentError NNlib.causal_conv1d(x, w; lengths=[1, 2, 3])
    end

    # FluxML/NNlib.jl#973: products and sums that cancel or stall when rounded to half precision
    halves = nameof(Backend) === :MetalBackend ? (Float16,) : (Float16, BFloat16)
    @testset "half precision: $H" for H in halves
        a, c = H(1.0078125), H(-1.015625)       # a^2 + c = 2^-14, and 0 with a rounded a^2
        x, w = reshape([a, c, 0, 0], 1, 4, 1), reshape([a, 1, 1, 1], 4, 1)
        @test conv(x, w)[1][4] === H(2^-14)
        @test conv(x[:, 4:4, :], w; state=x[:, 1:3, :])[1][1] === H(2^-14)
        x, bias = reshape([a, 0, 0, 0], 1, 4, 1), device([c])
        @test conv(x, w; bias)[1][4] === H(2^-14)
        @test conv(x[:, 4:4, :], w; bias, state=x[:, 1:3, :])[1][1] === H(2^-14)

        pullback(x, w, bias) = Zygote.pullback((x, w, b) -> NNlib.causal_conv1d(x, w; bias=b)[1],
                                               device(x), device(w), device(bias))[2]
        dx, _, _ = pullback(x, w, H[0])(device(reshape([0, 0, c, a], 1, 4, 1)))
        @test cpu(dx)[1] === H(2^-14)
        n = 3000
        _, dw, dbias = pullback(ones(H, 1, n, 1), ones(H, 4, 1), H[0])(device(ones(H, 1, n, 1)))
        @test cpu(dw) == H.(reshape(n-3:n, 4, 1))
        # Zygote can return the bias cotangent in the accumulation type.
        @test only(cpu(dbias)) == eltype(dbias)(n)
    end

    @testset "gradients" begin
        x, w = randn(rng, T, 5, 7, 2), randn(rng, T, 4, 5)
        bias, state = randn(rng, T, 5), randn(rng, T, 5, 3, 2)
        compare = test_gpu ? [AutoZygote(), AutoEnzyme()] : [AutoZygote(), AutoEnzyme(), AutoMooncake()]
        conv_and_state(x, w, bias, state; lengths=nothing) =
            hcat(NNlib.causal_conv1d(x, w; bias, state, lengths)...)
        @test test_gradients(conv_and_state, x, w, bias, state; test_gpu, compare)
        @test test_gradients((x, w, bias, state) -> conv_and_state(x, w, bias, state; lengths=[3, 7]),
                             x, w, bias, state; test_gpu, compare=AutoZygote())
        x17, w17 = randn(rng, T, 2, 4, 1), randn(rng, T, 17, 2)
        b17, s17 = randn(rng, T, 2), randn(rng, T, 2, 16, 1)
        @test test_gradients(conv_and_state, x17, w17, b17, s17; test_gpu, compare)
    end

    # FluxML/NNlib.jl#929: the pullback conjugates for complex numbers, and keeps the dual
    # numbers of `Zygote.hessian`; the generic path on the CPU
    !test_gpu && @testset "complex numbers and second derivatives" begin
        # the gradient of a real loss for a complex array, ∂/∂re + im * ∂/∂im, by central differences
        function fd_grad(f, z; h = 1e-6)
            g = similar(z, ComplexF64)
            for i in eachindex(z)
                e = zero(z); e[i] = 1
                g[i] = complex((f(z + h * e) - f(z - h * e)) / 2h,
                               (f(z + im * h * e) - f(z - im * h * e)) / 2h)
            end
            return eltype(z) <: Real ? real(g) : g
        end
        x, w = randn(rng, ComplexF64, 3, 5, 2), randn(rng, ComplexF64, 4, 3)
        bias, state = randn(rng, ComplexF64, 3), randn(rng, ComplexF64, 3, 3, 2)
        loss(x, w, bias, state) = sum(abs2, NNlib.causal_conv1d(x, w; bias, state)[1])
        args = (x, w, bias, state)
        grads = Zygote.gradient(loss, args...)
        for i in 1:4
            fi = a -> loss(ntuple(j -> j == i ? a : args[j], 4)...)
            @test grads[i] ≈ fd_grad(fi, args[i]) atol=1e-6
        end
        # real `x` with complex `w`, and the other way around
        xr, wr = randn(rng, 3, 5, 2), randn(rng, 4, 3)
        l(x, w) = sum(abs2, NNlib.causal_conv1d(x, w)[1])
        for (a, b) in ((xr, w), (x, wr))
            ga, gb = Zygote.gradient(l, a, b)
            @test eltype(ga) == eltype(a) && eltype(gb) == eltype(b)
            @test ga ≈ fd_grad(a -> l(a, b), a) atol=1e-6
            @test gb ≈ fd_grad(b -> l(a, b), b) atol=1e-6
        end
        fw = w -> sum(abs2, NNlib.causal_conv1d(xr, w)[1])
        @test Zygote.hessian(fw, wr) ≈ ForwardDiff.hessian(fw, wr)
        fx = x -> sum(abs2, NNlib.causal_conv1d(x, wr)[1])
        @test Zygote.hessian(fx, xr) ≈ ForwardDiff.hessian(fx, xr)
    end

    # the gradient buffers keep the element type of the argument when only the precision of
    # real floats differs, and are promoted for dual or complex numbers
    @testset "gradient buffer types" begin
        x16, w32 = randn(rng, Float16, 3, 5, 2), randn(rng, Float32, 4, 3)
        Δ32 = randn(rng, Float32, 3, 2, 2)
        @test NNlib.grad_eltype(x16, Δ32, w32) == Float16
        @test NNlib.grad_eltype(w32, Δ32, x16) == Float32
        @test NNlib.grad_eltype(x16, ComplexF32.(Δ32), w32) == ComplexF32
        @test NNlib.grad_eltype(x16, Δ32, ComplexF32.(w32)) == ComplexF32
        D = ForwardDiff.Dual{Nothing,Float32,1}
        @test NNlib.grad_eltype(x16, D.(Δ32), w32) == D
        l16(x, w) = sum(abs2, NNlib.causal_conv1d(x, w)[1])
        gx, gw = Zygote.gradient(l16, device(x16), device(w32))
        @test eltype(gx) == Float16 && eltype(gw) == Float32
        gx32, gw32 = Zygote.gradient(l16, Float32.(x16), w32)
        @test cpu(gx) ≈ gx32 rtol=1f-2
        @test cpu(gw) ≈ gw32 rtol=1f-3
    end
end
