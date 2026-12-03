@testset "CPU normalization backend and batchnorm pullback" begin
    x = Float32[0.1 1 2 -0.5; 0.3 1.2 0.7 2.1]
    g, b = Float32[0.7, 1.25], Float32[-0.4, 0.6]
    fused = KernelAbstractions.functional(KernelAbstractions.get_backend(x)) !== false
    @test NNlib.fused_batchnorm_applies(x, g, b) == fused
    @test NNlib.fused_norm_applies(x, 1, g, b) == fused
    @test NNlib.fused_norm_applies(reshape(x, 2, 2, 2), NNlib.NormGroups(1), g, b) == fused

    dy = Float32[1.1 -0.4 0.7 0.2; -0.3 0.2 -0.2 1.1]
    eps = 1f-5
    y, back = rrule(NNlib.batchnorm, g, b, x, nothing, nothing, 0.1f0; eps)
    _, dg, db, dx, _, _, _ = back(dy)

    centered = x .- mean(x; dims=2)
    rstd = 1 ./ sqrt.(mean(abs2, centered; dims=2) .+ eps)
    xhat = centered .* rstd
    v = g .* dy
    @test y ≈ g .* xhat .+ b
    @test dg ≈ vec(sum(dy .* xhat; dims=2))
    @test db ≈ vec(sum(dy; dims=2))
    @test dx ≈ rstd .* (v .- mean(v; dims=2) .- xhat .* mean(v .* xhat; dims=2))
end

if get(ENV, "NNLIB_TEST_UNAVAILABLE_CPU_CHILD", "") != "true"
    @testset "CPU normalization honors an unavailable backend" begin
        script = """
        using KernelAbstractions, NNlib, Statistics, Test
        using ChainRulesCore: rrule
        if KernelAbstractions.functional(CPU()) !== false
            # Supply the unavailable capability for backends that always report true.
            @eval KernelAbstractions.functional(::KernelAbstractions.CPU) = false
        end
        @test KernelAbstractions.functional(CPU()) === false
        include(only(ARGS))
        """
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $script $(@__FILE__)`
        child = addenv(cmd, "POCL_DEVICES" => "nonexistent", "NNLIB_TEST_UNAVAILABLE_CPU_CHILD" => "true")
        @test success(pipeline(child; stdout=stdout, stderr=stderr))
    end
end
