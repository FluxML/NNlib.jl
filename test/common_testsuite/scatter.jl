dsts = Dict(
    0 => [3, 4, 5, 6, 7],
    1 => [3 3 4 4 5;
          5 5 6 6 7],
)
srcs = Dict(
    (0, true) => ones(Int, 3, 4),
    (0, false) => ones(Int, 3) * collect(1:4)',
    (1, true) => ones(Int, 2, 3, 4),
    (1, false) => [1, 2] .* reshape(ones(Int, 3) * collect(1:4)', 1,3,4),
)
idxs = Dict(
    :int => [1 2 3 4;
             4 2 1 3;
             3 5 5 3],
    :tup => [(1,) (2,) (3,) (4,);
             (4,) (2,) (1,) (3,);
             (3,) (5,) (5,) (3,)],
    :car => CartesianIndex.(
            [(1,) (2,) (3,) (4,);
             (4,) (2,) (1,) (3,);
             (3,) (5,) (5,) (3,)]),
)
res = Dict(
    (+, 0, true) => [5, 6, 9, 8, 9],
    (+, 1, true) => [5 5 8 6 7;
                     7 7 10 8 9],
    (+, 0, false) => [4, 4, 12, 5, 5],
    (+, 1, false) => [4 4 12 5 5;
                      8 8 24 10 10],
    (-, 0, true) => [1, 2, 1, 4, 5],
    (-, 1, true) => [1 1 0 2 3;
                     3 3 2 4 5],
    (-, 0, false) => [-4, -4, -12, -5, -5],
    (-, 1, false) => [-4 -4 -12 -5 -5;
                      -8 -8 -24 -10 -10],
    (max, 0, true) => [3, 4, 5, 6, 7],
    (max, 1, true) => [3 3 4 4 5;
                       5 5 6 6 7],
    (max, 0, false) => [3, 2, 4, 4, 3],
    (max, 1, false) => [3 2 4 4 3;
                        6 4 8 8 6],
    (min, 0, true) => [1, 1, 1, 1, 1],
    (min, 1, true) => [1 1 1 1 1;
                       1 1 1 1 1],
    (min, 0, false) => [1, 2, 1, 1, 2],
    (min, 1, false) => [1 2 1 1 2;
                        2 4 2 2 4],
    (*, 0, true) => [3, 4, 5, 6, 7],
    (*, 1, true) => [3 3 4 4 5;
                     5 5 6 6 7],
    (*, 0, false) => [3, 4, 48, 4, 6],
    (*, 1, false) => [3 4 48 4 6;
                      12 16 768 16 24],
    (/, 0, true) => [0.75, 1., 0.3125, 1.5, 1.75],
    (/, 1, true) => [0.75 0.75 0.25 1. 1.25;
                     1.25 1.25 0.375 1.5 1.75],
    (/, 0, false) => [1//3, 1//4, 1//48, 1//4, 1//6],
    (/, 1, false) => [1//3 1//4 1//48 1//4 1//6;
                      1//12 1//16 1//768 1//16 1//24],
    (mean, 0, true) => [4., 5., 6., 7., 8.],
    (mean, 1, true) => [4. 4. 5. 5. 6.;
                        6. 6. 7. 7. 8.],
    (mean, 0, false) => [2, 2, 3, 2.5, 2.5],
    (mean, 1, false) => [2. 2. 3. 2.5 2.5;
                         4. 4. 6. 5. 5.],
)

function test_scatter(device, types, ops; pt, ops_skip_types, is_metal=false)
    for T in types, IT in (Int8, Int64)
        PT = promote_type(T, pt)
        @testset "eltype $T - idx eltype $IT - $op" for op in ops
            skip_types = get(ops_skip_types, op, [])
            for idx = values(idxs), dims = [0, 1]
                # Tests with indices of different types.
                eltype(idx) == Int && (idx = IT.(idx);)

                idx = device(idx)
                dst = device(dsts[dims])

                mutated = true
                target_y = res[(op, dims, mutated)]
                src = device(srcs[(dims, mutated)])
                if op == /
                    src = src .* T(2)
                end

                @test cpu(scatter!(op, T.(dst), T.(src), idx)) == T.(target_y)
                @test cpu(scatter!(op, T.(dst), T.(src), idx; checkbounds = false)) == T.(target_y)
                @test cpu(scatter!(op, T.(dst), T.(src), cpu(idx); checkbounds = false)) == T.(target_y)
                @test cpu(scatter!(op, T.(dst), src, idx)) == PT.(target_y)
                if op == /
                    @test cpu(scatter!(op, T.(dst), T.(src), idx)) == PT.(target_y)
                elseif !is_metal
                    # Promote into a `pt`-typed dst (the accumulator eltype). Skipped on
                    # Metal: mixing a float src into an int dst is an atomic-into-int scatter
                    # that segfaults there; it only exercises Julia type-promotion semantics.
                    @test cpu(scatter!(op, pt.(dst), T.(src), idx)) == PT.(target_y)
                end

                if T ∉ skip_types
                    mutated = false
                    src = device(srcs[(dims, mutated)])
                    @test cpu(scatter(op, T.(src), idx)) == T.(res[(op, dims, mutated)])
                    @test cpu(scatter(op, T.(src), idx; checkbounds = false)) == T.(res[(op, dims, mutated)])
                end
            end
        end
    end
end

function scatter_testsuite(Backend)
    device(x) = adapt(Backend(), x)

    ops_skip_types = Dict(
        (+) => [],
        (-) => [UInt8, UInt16, UInt32, UInt64, UInt128],
        (*) => [UInt8, Int8],
        max => [BigInt],
        min => [BigInt])

    types = Backend == CPU ?
        [UInt8, Int32, Int64, Float16, Float32, Float64, BigFloat, Rational] :
        [Int32, Float32]
    ops = Backend == CPU ?
        (+, -, max, min, *) :
        (+, -, max, min)
    test_scatter(device, types, ops; pt=Int32, ops_skip_types, is_metal = nameof(Backend) === :MetalBackend)

    types = Backend == CPU ?
        [Float16, Float32, BigFloat, Rational] :
        [Float32]
    ops = Backend == CPU ?
        (/, mean) :
        (*, /, mean)
    test_scatter(device, types, ops; pt=Float32, ops_skip_types=Dict(), is_metal = nameof(Backend) === :MetalBackend)

    if Backend == CPU
        @testset "scatter exceptions" begin
            idx = [1 2 3 4; 4 2 1 3; 6 7 8 9]
            @test_throws AssertionError scatter!(+, copy(dsts[0]), srcs[(1, true)], idxs[:int])
            @test_throws BoundsError scatter!(+, copy(dsts[1]), srcs[(1, true)], idx)
        end
    end

    @testset "∇scatter" begin
        # `Float32` so the gradient checks run on Metal (no 64-bit kernels / Float64
        # arrays). The CPU reference still promotes to f64 internally, so accuracy is
        # unaffected within the test tolerances.
        T = Float32
        # `scatter`'s `min`/`max`/`*`/`/` gradients are kinked; use a one-sided
        # finite-difference reference (forward, or backward for `min`) to stay on the
        # correct branch.
        get_reference_ad(op) = Backend != CPU ? AutoZygote() : fdm(op)  
        fdm(op) = AutoFiniteDifferences(fdm = op == min ?
            FiniteDifferences.backward_fdm(5, 1) : FiniteDifferences.forward_fdm(5, 1))

        @testset "dstsize" begin
            idx_cpu = [2, 2, 3, 4, 4]
            src = ones(T, 3, 5)
            y = scatter(+, src, idx_cpu, dstsize = (3, 6))
            @test eltype(y) == T
            @test size(y) == (3, 6)
            idx_d = device(idx_cpu)
            @test test_gradients(x -> scatter(+, x, idx_cpu; dstsize=(3, 6)), src;
                test_gpu = Backend != CPU,
                f_gpu = x -> scatter(+, x, idx_d; dstsize=(3, 6)))
        end

        @testset "∂dst" begin
            for op in (+, -, *, /, mean, max, min), i in (0, 1), IT in (Int8, Int64)
                # `src` is a (non-differentiated) constant; keep it `Float32` (via `T`).
                # An integer src would make `∇scatter_src`'s `*`/`/` gradient compute an
                # `Int/Int` broadcast, which promotes to `Float64` — unsupported on Metal.
                src = T.(srcs[(i, true)])
                idx = IT.(idxs[:int])
                dst = T.(dsts[i])
                src_d = device(src); idx_d = device(idx)
                @test test_gradients(x -> scatter!(op, copy(x), src, idx), dst;
                    test_gpu = Backend != CPU, reference = get_reference_ad(op),
                    f_gpu = x -> scatter!(op, copy(x), src_d, idx_d))
            end
        end

        @testset "∂src" begin
            for op in (+, -, *, /, mean, max, min), i in (0, 1), IT in (Int8, Int64)
                src = T.(srcs[(i, false)])
                # Ties for a `max`/`min` share the gradient, which a finite difference of one
                # element at a time can't see: keep the sources distinct here, ties are
                # tested below.
                op in (max, min) && (src = src .+ T(0.01) .* reshape(1:length(src), size(src)))
                idx = IT.(idxs[:int])
                idx_d = device(idx)
                @test test_gradients(xs -> scatter(op, xs, idx), src;
                    test_gpu = Backend != CPU, reference = get_reference_ad(op),
                    f_gpu = xs -> scatter(op, xs, idx_d))
            end
        end

        # Regression test for #703: `*`/`/` gradients used to error for a 1-D
        # (vector) index array, because `reverse_indices` mishandled linear keys.
        @testset "∂src vector index (#703) - $op" for op in (*, /)
            idx = Int32[3, 1, 2, 2]      # 1-D index, with a uniquely-mapped value
            src = T[10, 100, 1000, 1]
            idx_d = device(idx)
            @test test_gradients(xs -> scatter(op, xs, idx), src;
                test_gpu = Backend != CPU, reference = get_reference_ad(op),
                f_gpu = xs -> scatter(op, xs, idx_d))
        end

        # the result of `*`/`/` scales with `init`, and so does the gradient
        @testset "∂src with init - $op" for op in (+, -, *, /, mean, max, min)
            idx = Int32[1, 2, 2, 3, 3]
            src = T[2 3 0.5 1.5 4; 1 2.5 3.5 0.7 1.2]
            idx_d = device(idx)
            @test test_gradients(xs -> scatter(op, xs, idx; init = T(2.7)), src;
                test_gpu = Backend != CPU, reference = get_reference_ad(op),
                f_gpu = xs -> scatter(op, xs, idx_d; init = T(2.7)))
        end

        # FluxML/NNlib.jl#922: values tied for the extremum of a destination share its gradient
        @testset "∂ with ties - $op" for op in (max, min)
            gsum(f, xs...) = map(cpu, Zygote.gradient((xs...) -> sum(f(xs...)), map(device, xs)...))
            # sources 1 and 2 tie for destination 1
            @test gsum(x -> scatter(op, x, device([1, 1, 2])), T[2, 2, 3])[1] == T[0.5, 0.5, 1]
            @test gsum(x -> scatter(op, x, device([1, 1, 1])), T[0, 0, 0])[1] ≈ fill(T(1/3), 3)
            # the gradient of each destination adds up to its cotangent, per leading index
            x = T[1 1 5 1; 2 3 3 3]
            dx = gsum(x -> scatter(op, x, device([1, 1, 2, 1])), x)[1]
            @test vec(sum(dx; dims=2)) ≈ T[2, 2]
            @test dx ≈ (op === max ? T[1/3 1/3 1 1/3; 0 1/2 1 1/2] : T[1/3 1/3 1 1/3; 1 0 1 0])
            # with a weight on each destination
            w = device(T[2, 10])
            @test cpu(Zygote.gradient(x -> sum(w .* scatter(op, x, device([1, 1, 2]))), device(T[2, 2, 3]))[1]) == T[1, 1, 10]
            # `init` competes for the extremum, and takes a share when it ties
            @test gsum(x -> scatter(op, x, device([1, 1, 2]); init = T(2)), T[2, 2, 3])[1] ≈
                  (op === max ? T[1/3, 1/3, 1] : T[1/3, 1/3, 0])
            # an old `dst` value tied with the sources of `scatter!` is one of them
            dd, ds = gsum((d, s) -> scatter!(op, copy(d), s, device([1, 1])), T[2, 0], T[2, 2])
            @test dd ≈ T[1/3, 1] && ds ≈ T[1/3, 1/3]
            dd, ds = gsum((d, s) -> scatter!(op, copy(d), s, device([1, 1])), T[2, 0], T[2, 1])
            @test dd == (op === max ? T[1/2, 1] : T[0, 1]) && ds == (op === max ? T[1/2, 0] : T[0, 1])
            # more ties than `floatmax(Float16)`: the division is done in Float32
            g16 = gsum(x -> scatter(op, x, device(ones(Int, 70_000))), ones(Float16, 70_000))[1]
            @test eltype(g16) == Float16 && all(==(Float16(1 / 70_000)), g16)
            # the tie counts are not differentiated, so nested AD works (as without ties)
            f(x) = sum(abs2, scatter(op, x, [1, 1, 2]))
            @test Zygote.gradient(x -> sum(only(Zygote.gradient(f, x))), T[2, 1, 3])[1] ==
                  (op === max ? T[2, 0, 2] : T[0, 2, 2])
            @test Zygote.gradient(x -> sum(only(Zygote.gradient(f, x))), T[2, 2, 3])[1] == T[1, 1, 2]
        end

        # the GPU kernel counting the ties, here on the CPU backend of KernelAbstractions
        Backend == CPU && @testset "tie counts kernel" begin
            for (s, i) in ((T.(rand(rng, 1:3, 2, 50)), rand(rng, 1:4, 50)),
                           (T.(rand(rng, 1:3, 50)), rand(rng, 1:4, 50)),
                           (T.(rand(rng, 1:3, 3, 40)), [(rand(rng, 1:2), rand(rng, 1:2)) for _ in 1:40]))
                d = scatter(max, s, i)
                c = NNlib.count_ties!(zeros(Int32, size(d)), d, s, i)
                ck = NNlib.count_ties!(CPU(), zeros(Int32, size(d)), d, s, i)
                KernelAbstractions.synchronize(CPU())
                @test ck == c
                @test sum(c) == count(s .== NNlib.gather(d, i))
            end
        end

        # The `∂dst`/`∂src` data above is all ones for `*`/`/`, which hides the
        # dependence of the gradients on the values of `dst` and `src`.
        @testset "scatter! gradients with non-unit dst and src - $op" for op in (*, /)
            idx = Int32[1, 2, 2, 3, 3]
            src = T[2 3 0.5 1.5 4; 1 2.5 3.5 0.7 1.2]
            dst = T[1.5 2 0.8; 0.6 1.1 2.2]
            idx_d = device(idx)
            @test test_gradients((d, s) -> scatter!(op, copy(d), s, idx), dst, src;
                test_gpu = Backend != CPU, reference = get_reference_ad(op),
                f_gpu = (d, s) -> scatter!(op, copy(d), s, idx_d))
        end


        # Skip on Metal: `EnzymeTestUtils.test_reverse` does scalar indexing internally,
        # which is disallowed on Metal. (`MetalBackend` isn't loaded on other workers, so
        # match by type name rather than referencing the type.)
        if NNLIB_TEST_ENZYME

        @testset "EnzymeRules" begin
            idx = device(Int32[2, 2, 3, 4, 4])
            src = device(ones(T, 3, 5))

            for op in (+, -)

                dst = scatter(op, src, idx)

                for Tret in (EnzymeCore.Const, EnzymeCore.Duplicated, EnzymeCore.BatchDuplicated),
                    Tdst in (EnzymeCore.Duplicated, EnzymeCore.BatchDuplicated),
                    Tsrc in (EnzymeCore.Duplicated, EnzymeCore.BatchDuplicated),
                    Tidx in (EnzymeCore.Const, EnzymeCore.Duplicated, EnzymeCore.BatchDuplicated)

                    Tret == EnzymeCore.Const && continue # ERROR
                    EnzymeTestUtils.are_activities_compatible(Tret, Tdst, Tsrc, Tidx) || continue

                    # `Float32` data (`T`) needs a looser tolerance than the default 1e-9.
                    EnzymeTestUtils.test_reverse(scatter!, Tret, (op, EnzymeCore.Const), (dst, Tdst), (src, Tsrc), (idx, Tidx); atol=1e-4, rtol=1e-4)
                end
            end

            @testset "Const dst" begin
                dst = device(zeros(T, 3, 4))
                dsrc = device(zeros(T, 3, 5))
                Enzyme.autodiff(Enzyme.Reverse, (d, s, i) -> sum(abs2, scatter!(+, d, s, i)),
                                Active, Const(dst), Duplicated(copy(src), dsrc), Const(idx))
                # the scatter still runs, but a Const dst passes no derivative to src
                @test cpu(dst) == cpu(scatter(+, src, idx))
                @test all(iszero, cpu(dsrc))
            end

            @testset "checkbounds = false" begin
                dst = device(zeros(T, 3, 4))
                dsrc = device(zeros(T, 3, 5))
                Enzyme.autodiff(Enzyme.Reverse,
                                (d, s, i) -> sum(abs2, scatter!(+, d, s, i; checkbounds = false)),
                                Active, Duplicated(dst, device(zeros(T, 3, 4))),
                                Duplicated(copy(src), dsrc), Const(idx))
                @test cpu(dst) == cpu(scatter(+, src, idx))
                @test cpu(dsrc) == cpu(2 .* gather(dst, idx))
            end

            # the reverse of `max`/`min` reads src and the post-scatter dst
            @testset "$op with src or dst overwritten after the call" for op in (max, min)
                x = device(T[1 4 2 8 5; 3 0 6 2 7; 9 5 1 3 4])
                d0 = device(fill(T(op === max ? 2 : 6), 3, 4))
                function grad(f)
                    dx = zero(x)
                    Enzyme.autodiff(Enzyme.Reverse, f, Active, Duplicated(copy(d0), zero(d0)),
                                    Duplicated(copy(x), dx), Const(idx))
                    return cpu(dx)
                end
                ref = grad((d, s, i) -> sum(abs2, scatter!(op, d, s, i)))
                @test grad((d, s, i) -> (s2 = copy(s); r = sum(abs2, scatter!(op, d, s2, i)); s2 .= 0; r)) ≈ ref
                @test grad((d, s, i) -> (r = sum(abs2, scatter!(op, d, s, i)); d .= 0; r)) ≈ ref
            end

            # the gradients of `*`/`/` depend on the values of dst and src, both in the
            # reverse of dst (even with a Const src) and of src
            @testset "$op with non-unit values" for op in (*, /)
                x = device(T[2 3 0.5 1.5 4; 1 2.5 3.5 0.7 1.2; 0.8 1.4 2.2 3 0.6])
                d0 = device(T[1.5 2 0.8 1.2; 0.6 1.1 2.2 0.9; 1 2 3 0.5])
                function grads(f; const_src = false)
                    dd, dx = zero(d0), zero(x)
                    src_act = const_src ? Const(copy(x)) : Duplicated(copy(x), dx)
                    Enzyme.autodiff(Enzyme.Reverse, f, Active, Duplicated(copy(d0), dd),
                                    src_act, Const(idx))
                    return cpu(dd), cpu(dx)
                end
                f = (d, s, i) -> sum(abs2, scatter!(op, d, s, i))
                ref_d, ref_x = grads(f)
                @test grads(f; const_src = true)[1] ≈ ref_d
                for g in ((d, s, i) -> (s2 = copy(s); r = f(d, s2, i); s2 .= 0; r),
                          (d, s, i) -> (r = f(d, s, i); d .= 0; r))
                    gd, gx = grads(g)
                    @test gd ≈ ref_d
                    @test gx ≈ ref_x
                    @test grads(g; const_src = true)[1] ≈ ref_d
                end

                dst = device(copy(d0))
                for Tdst in (EnzymeCore.Duplicated, EnzymeCore.BatchDuplicated),
                    Tsrc in (EnzymeCore.Duplicated, EnzymeCore.BatchDuplicated)

                    EnzymeTestUtils.are_activities_compatible(EnzymeCore.Duplicated, Tdst, Tsrc, EnzymeCore.Const) || continue
                    EnzymeTestUtils.test_reverse(scatter!, EnzymeCore.Duplicated, (op, EnzymeCore.Const), (dst, Tdst), (x, Tsrc), (idx, EnzymeCore.Const); atol=1e-3, rtol=1e-3)
                end
            end
        end

        end
    end
end
