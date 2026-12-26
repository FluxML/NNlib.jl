function logsumexp_testsuite(Backend)
    device(x) = adapt(Backend(), x)
    types = nameof(Backend) === :MetalBackend ? (Float32, Float16) : (Float32, Float64, Float16)
    @testset "logsumexp ($T)" for T in types
        x = device(T.(randn(Float32, 7, 5, 3)))
        xc = Float64.(cpu(x))
        for dims in (:, 1, 2, 3, (1, 3), (2, 3))
            y = logsumexp(x; dims)
            ref = logsumexp(xc; dims)
            @test eltype(y) == (T == Float16 ? Float32 : T)
            @test cpu(y) ≈ ref rtol=1f-5
        end
    end

    # FluxML/NNlib.jl#918: the maximum of a slice is infinite
    @testset "infinite slices ($T)" for T in types
        x = T[-Inf Inf  Inf 1 NaN;
              -Inf 1    Inf 2 1]
        y = cpu(logsumexp(device(x); dims=1))
        @test isequal(y[:, 1:3], Float32[-Inf Inf Inf])
        @test y[4] ≈ log(exp(1) + exp(2))
        @test isnan(y[5])
        @test isequal(cpu(logsumexp(device(T[-Inf, -Inf]))), -Inf)
        @test isequal(cpu(logsumexp(device(T[Inf, -Inf]))), Inf)
        # a `NaN` anywhere gives `NaN`, also next to an infinite maximum
        for v in (T[1, NaN, -Inf], T[NaN, Inf], T[NaN, -Inf], T[-Inf, NaN])
            @test isnan(cpu(logsumexp(device(v))))
        end
    end

    @testset "gradient of infinite slices" begin
        x = device(Float32[-Inf Inf  Inf 1 NaN;
                           -Inf 1    Inf 2 1])
        dx = cpu(Zygote.gradient(x -> sum(logsumexp(x; dims=1)), x)[1])
        @test isequal(dx[:, 1:3], Float32[0.5 1 0.5; 0.5 0 0.5])
        @test dx[:, 4] ≈ softmax(Float32[1, 2])
        @test all(isnan, dx[:, 5])
        # a slice that isn't used gets no gradient, rather than NaN
        dx = cpu(Zygote.gradient(x -> sum(logsumexp(x; dims=1)[:, 4:4]), x)[1])
        @test isequal(dx[:, 1:3], zeros(Float32, 2, 3))
    end
end
