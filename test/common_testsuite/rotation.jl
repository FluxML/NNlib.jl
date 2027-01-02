function rotation_testsuite(Backend)
    device(x) = adapt(Backend(), x)
    T = nameof(Backend) === :MetalBackend ? Float32 : Float64   # Metal has no Float64
    atol = T == Float32 ? 1e-3 : 1e-6
    rtol = T == Float32 ? 1f-3 : 1f-6
    angles = deg2rad.([0, 0.0001, 35, 90, -90, -90.0123, 170, 180, 270, 360, 450, 1234.1234]) 

    @testset "imrotate" begin
        @testset "Simple test" begin
            arr = device(zeros(T, (6, 6, 1, 1))); 
            arr[3:4, 4, 1, 1] .= 1;
            @test all(cpu(NNlib.imrotate(arr, deg2rad(45))) .≈ [0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.29289321881345254 0.585786437626905 0.0; 0.0 0.0 0.08578643762690495 1.0 0.2928932188134524 0.0; 0.0 0.0 0.0 0.08578643762690495 0.0 0.0; 0.0 0.0 0.0 0.0 0.0 0.0])
        end


        @testset "Compare with ImageTransformations" begin
            for sz in [(51,51,1,1), (52,52,1,1), (51,52,1,1), (52,51,1,1), (50,52,1,1), (53,51,1,1)]
                rotation_center = (sz[1:2] .+ 1) ./ 2  
                arr1 = device(zeros(T, sz))
                arr1[15:40, 15:40, :, :] .= device(1 .+ randn(T, (26, 26)))                                                                       
                arr2 = device(zeros(T, (sz[1], sz[2], sz[3], 3)))
                arr2[15:40, 15:40, :, :] .= device(arr1[15:40, 15:40, :, :])

                for method in [:nearest, :bilinear]
                    @testset "$method" begin
                        for angle in angles
                            res1 = cpu(NNlib.imrotate(arr1, angle; method, rotation_center=rotation_center))
                            res2 = cpu(NNlib.imrotate(arr2, angle; method, rotation_center=rotation_center))
                            if method == :nearest
                                res_IT = ImageTransformations.imrotate(cpu(arr1)[:, :, 1, 1], angle, axes(arr1)[1:2], method=Interpolations.Constant(), fillvalue=0)
                            elseif method == :bilinear
                                res_IT = ImageTransformations.imrotate(cpu(arr1)[:, :, 1, 1], angle, axes(arr1)[1:2], fillvalue=0)
                            end
                            if method == :nearest
                                @test ≈(1 .+ res1[:, :, :, :], 1 .+ res_IT[:, :], rtol=0.5)
                                @test ≈(1 .+ res1[:, :, :, :], 1 .+ res2[:, :,:, 1], rtol=0.5)
                                @test ≈(1 .+ res1[:, :, :, :], 1 .+ res2[:, :,:, 2], rtol=0.5)
                            else
                                # `atol` for pixels near `-1`, where Float32 rounding
                                # dominates the relative error.
                                @test all(.≈(1 .+ res1[:, :, :, :], 1 .+ res_IT[:, :]; rtol, atol))
                                @test all(.≈(1 .+ res1[:, :, :, :], 1 .+ res2[:, :,:, 1]; rtol, atol))
                                @test all(.≈(1 .+ res1[:, :, :, :], 1 .+ res2[:, :,:, 2]; rtol, atol))
                            end
                        end
                    end
                end
            end
        end
            
        @testset "Compare for plausibilty" begin
            @testset "Special cases of rotation" begin
                arr = device(zeros(T, (10, 10, 1, 3)))
                arr[6, 6, :, 1] .= 1
                arr[6, 6, :, 2] .= 2
                arr[6, 6, :, 3] .= 3

                for method in [:bilinear, :nearest]
                    @test all(.≈(arr , NNlib.imrotate(arr, deg2rad(0); method)))
                    @test all(.≈(arr , NNlib.imrotate(arr, deg2rad(90); method)))
                    @test all(.≈(arr , NNlib.imrotate(arr, deg2rad(180); method)))
                    @test all(.≈(arr , NNlib.imrotate(arr, deg2rad(270); method)))
                    @test all(.≈(arr , NNlib.imrotate(arr, deg2rad(360); method)))
                end
            end
        end

        @testset "Rotation around a pixel off the center" begin
            # the half and quarter turns of the image must not take the shortcut for its center
            for sz in [(5, 5), (4, 4), (5, 7)], rotation_center in [(3, 1), (3, 5), (2, 3)],
                    angle in (90, 180, 270), method in [:nearest, :bilinear]
                arr = device(reshape(T.(1:prod(sz)), sz..., 1, 1))
                res = cpu(NNlib.imrotate(arr, deg2rad(angle); method, rotation_center))[:, :, 1, 1]
                s, c = round.(Int, sincosd(angle))
                cy, cx = rotation_center
                for i in 1:sz[1], j in 1:sz[2]
                    i0, j0 = c * (i - cy) - s * (j - cx) + cy, s * (i - cy) + c * (j - cx) + cx
                    # `:bilinear` may lose the pixels at the border to rounding
                    interior = 1 < i0 < sz[1] && 1 < j0 < sz[2]
                    inside = 1 <= i0 <= sz[1] && 1 <= j0 <= sz[2]
                    (method == :nearest || interior || !inside) || continue
                    @test res[i, j] ≈ (inside ? i0 + sz[1] * (j0 - 1) : 0) atol=1e-2
                end
            end
        end

        @testset "The gradient is the adjoint, also off the center and for non-square images" begin
            for (sz, rotation_center) in [((5, 5), (3, 1)), ((5, 7), (3, 4)), ((4, 6), (2.5, 3.5))],
                    angle in (90, 180, 270), method in [:nearest, :bilinear]
                x, y = device(rand(T, sz..., 1, 1)), device(rand(T, sz..., 1, 1))
                θ = deg2rad(T(angle))
                dx = NNlib.∇imrotate(y, x, θ; method, rotation_center)
                @test sum(NNlib.imrotate(x, θ; method, rotation_center) .* y) ≈ sum(x .* dx)
            end
        end

        @testset "Integer images" begin
            arr = device(reshape(collect(Int32, 1:16), 4, 4, 1, 1))
            for angle in (0, 90, 180, 30)
                res = NNlib.imrotate(arr, deg2rad(T(angle)); method=:nearest)
                @test eltype(res) == Int32
                @test cpu(res) == cpu(NNlib.imrotate(T.(arr), deg2rad(T(angle)); method=:nearest))
            end
            @test_throws ArgumentError NNlib.imrotate(arr, T(1))
        end

        @testset "Test gradients" begin
            # CPU compares the Float64 gradient against the Float64 reference, so it stays
            # tight (`atol`). On GPU the inputs are moved in Float32 (gpu_device default),
            # and for `bilinear` at angles whose rotated coordinates land on a pixel
            # boundary, Float32-vs-Float64 rounding routes a boundary pixel's gradient to a
            # *different* pixel — diverging from the reference by ~the pixel's magnitude.
            # `isapprox` on arrays is norm-based, so a loose `rtol` tolerates those few
            # flipped pixels while still catching a grossly wrong gradient.
            grad_kw = Backend == CPU ? (; atol) : (; rtol = 0.5)
            for method in [:nearest, :bilinear]
                for angle in angles
                    @test test_gradients(
                        x -> NNlib.imrotate(x, angle; method),
                        rand(T, 11,11,1,1); test_gpu = Backend != CPU, grad_kw...)
                    @test test_gradients(
                        x -> NNlib.imrotate(x, angle; method),
                        rand(T, 10,10,1,1); test_gpu = Backend != CPU, grad_kw...)
                end
            end
        end
    end
end
