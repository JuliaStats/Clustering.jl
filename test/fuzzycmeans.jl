using Test
using Clustering
using Random, StableRNGs

@testset "fuzzy_cmeans()" begin

rng = StableRNG(42)

@testset "Argument checks" begin
    @test_throws ArgumentError fuzzy_cmeans(randn(2, 3), 1, 2.0)
    @test_throws ArgumentError fuzzy_cmeans(randn(2, 3), 4, 2.0)
    @test_throws ArgumentError fuzzy_cmeans(randn(2, 3), 2, 1.0)
    for disp in keys(Clustering.DisplayLevels)
        @test fuzzy_cmeans(randn(2, 3), 2, 2.0, tol=0.1, display=disp) isa FuzzyCMeansResult
    end
end

Random.seed!(rng, 34568)

d = 3
n = 1000
k = 5

x = rand(rng, d, n)

@testset "fuzziness = 2.0" begin
    fuzziness = 2.0
    Random.seed!(rng, 34568)
    @test_logs (:warn, r"^Fuzzy C-means terminated without convergence") fuzzy_cmeans(x, k, fuzziness; maxiter=1, rng=rng)
    r = fuzzy_cmeans(x, k, fuzziness; rng=rng)
    @test isa(r, FuzzyCMeansResult{Float64})
    @test nclusters(r) == k
    @test size(r.centers) == (d, k)
    @test size(r.weights) == (n, k)
    @test all(0 .<= r.weights .<= 1)
    @test sum(r.weights, dims=2) ≈ fill(1.0, n)

    @test wcounts(r) isa Vector{Float64}
    @test length(wcounts(r)) == n
    @test all(0 .<= wcounts(r) .<= n)
    @test sum(wcounts(r)) ≈ n
end

@testset "fuzziness = 3.0" begin
    fuzziness = 3.0
    Random.seed!(rng, 34568)
    r = fuzzy_cmeans(x, k, fuzziness, rng=rng)
    @test isa(r, FuzzyCMeansResult{Float64})
    @test nclusters(r) == k
    @test size(r.centers) == (d, k)
    @test size(r.weights) == (n, k)
    @test sum(r.weights, dims=2) ≈ fill(1.0, n)
    @test all(0 .<= r.weights .<= 1)

    @test wcounts(r) isa Vector{Float64}
    @test length(wcounts(r)) == n
    @test all(0 .<= wcounts(r) .<= n)
    @test sum(wcounts(r)) ≈ n
end

@testset "Abstract data matrix" begin
    fuzziness = 2.0
    Random.seed!(rng, 34568)
    r = fuzzy_cmeans(view(x, :, :), k, fuzziness, rng=rng)
    @test isa(r, FuzzyCMeansResult{Float64})
    @test nclusters(r) == k
    @test size(r.centers) == (d, k)
    @test size(r.weights) == (n, k)
    @test sum(r.weights, dims=2) ≈ fill(1.0, n)
    @test all(0 .<= r.weights .<= 1)

    @test wcounts(r) isa Vector{Float64}
    @test length(wcounts(r)) == n
    @test all(0 .<= wcounts(r) .<= n)
    @test sum(wcounts(r)) ≈ n
end

@testset "Integer data can have fractional centers" begin
    data = Int16[-5000 -2000 0 4000 7000 11000; 2000 -3000 5000 0 1000 -4000]
    for points in (data, view(data, :, 2:6))
        n = size(points, 2)
        initial_weights = rand(StableRNG(51), n, 2)
        initial_weights ./= sum(initial_weights, dims=2)
        powers = initial_weights.^2
        expected_centers = points * powers ./ sum(powers, dims=1)
        inverse_distances = [1 / sum(abs2, points[:, i] - expected_centers[:, j])
                             for i in 1:n, j in 1:2]
        expected_weights = inverse_distances ./ sum(inverse_distances, dims=2)

        result = fuzzy_cmeans(points, 2, 2.0; maxiter=1, tol=Inf, rng=StableRNG(51))
        @test result isa FuzzyCMeansResult{Float64}
        @test result.centers ≈ expected_centers
        @test result.weights ≈ expected_weights
    end
end

@testset "Float32" begin
    fuzziness = 2.0
    xf32 = convert(Matrix{Float32},x)
    Random.seed!(rng, 34568)
    r = fuzzy_cmeans(xf32, k, fuzziness, rng=rng)
    @test isa(r, FuzzyCMeansResult{Float32})
    @test eltype(r.centers) == Float32
    @test wcounts(r) isa Vector{Float64}
end


end
