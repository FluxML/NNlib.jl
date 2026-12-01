function bilinear_forwarddiff_testsuite(Backend)
    device(x) = adapt(Backend(), x)
    dual = ForwardDiff.Dual{:bilinear}

    function check_dual(y, value, p1, p2)
        @test KernelAbstractions.get_backend(y) isa Backend
        @test eltype(y) == dual{Float32,2}
        y = cpu(y)
        @test ForwardDiff.value.(y) ≈ value rtol=1f-4
        @test ForwardDiff.partials.(y, 1) ≈ p1 rtol=1f-4
        @test ForwardDiff.partials.(y, 2) ≈ p2 rtol=1f-4
    end

    function check_bilinear(f, a, b)
        da, db = randn(rng, Float32, size(a)), randn(rng, Float32, size(b))
        ad = device(dual.(a, da, 2f0 .* da))
        bd = device(dual.(b, db, -db))
        value, pa, pb = f(a, b), f(da, b), f(a, db)
        check_dual(f(ad, device(b)), value, pa, 2f0 .* pa)
        check_dual(f(device(a), bd), value, pb, -pb)
        check_dual(f(ad, bd), value, pa + pb, 2f0 .* pa - pb)
    end

    @testset "Convolution" begin
        x = randn(rng, Float32, 5, 4, 2, 1)
        w = randn(rng, Float32, 2, 2, 1, 4)
        cdims = DenseConvDims(x, w; groups=2, padding=1)
        dy = randn(rng, Float32, size(NNlib.conv(x, w, cdims)))
        for (f, a, b) in ((NNlib.conv, x, w), (∇conv_data, dy, w), (∇conv_filter, x, dy))
            @testset "$f" begin
                check_bilinear((a, b) -> f(a, b, cdims; alpha=2f0), a, b)
            end
        end
        w_depthwise = reshape(w, 2, 2, 2, 2)
        check_bilinear((a, b) -> depthwiseconv(a, b; pad=1), x, w_depthwise)

        v = randn(rng, Float32, size(w))
        xd, wd, vd = device.((x, w, v))
        hvp = ForwardDiff.derivative(0f0) do t
            gradient(w -> sum(abs2, NNlib.conv(xd, w, cdims)), wd .+ t .* vd)[1]
        end
        @test cpu(hvp) ≈ 2f0 .* ∇conv_filter(x, NNlib.conv(x, v, cdims), cdims) rtol=1f-4
    end

    @testset "Batched multiplication" begin
        a = randn(rng, Float32, 3, 5, 2)
        b = randn(rng, Float32, 3, 4, 1)
        check_bilinear((a, b) -> batched_mul(batched_adjoint(a), b), a, b)

        if Backend == CPU
            loss(s, t) = sum(batched_mul(batched_adjoint(s .* a), t .* b))
            mixed = ForwardDiff.derivative(1f0) do s
                ForwardDiff.derivative(t -> loss(s, t), 1f0)
            end
            @test mixed ≈ loss(1f0, 1f0)
        end
    end
end
