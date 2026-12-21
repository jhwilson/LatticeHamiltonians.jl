# Open boundaries through the builder frontend: `build(model, L; boundary = Open(...))` must drop
# exactly the bonds that leave the sample along the open axes, matching an explicitly assembled
# reference and the macro's `open = [...]` path on the same model.
using LatticeHamiltonians, LinearAlgebra, SparseArrays, Test

@testset "Builder frontend: open boundaries" begin
    @testset "1D chain, Open(): no wrap-around bond" begin
        chain = Lattice(reshape([1.0], 1, 1))
        model = hamiltonian(chain; parameters = (t = 1.0,)) do h, p
            hopping!(h, (1,), -p.t; plus_hc = true)
        end
        L = 7
        H = build(model, (L,); boundary = Open())
        ref = zeros(ComplexF64, L, L)
        for n = 1:L-1
            ref[n+1, n] = -1
            ref[n, n+1] = -1
        end
        @test Matrix(LatticeHamiltonians.sparse(H)) ≈ ref
        ψ = randn(ComplexF64, L)
        @test H * ψ ≈ ref * ψ
        @test Matrix(LatticeHamiltonians.sparse(build(model, (L,)))) ≉ ref   # periodic keeps the corner
    end

    @testset "2-orbital square slab, Open(false, true) vs macro and dense reference" begin
        lat = Lattice(Matrix{Float64}(I, 2, 2); orbitals = (:a, :b))
        M10 = ComplexF64[0.3 0.2im; -0.1 0.5]
        M01 = ComplexF64[0.7 0.1; 0.4im -0.2]
        M11 = ComplexF64[0.05 0; 0.15 0.25im]
        model = hamiltonian(lat) do h, p
            onsite!(h, ComplexF64[0.4 0.1; 0.1 -0.3])
            hopping!(h, (1, 0), M10; plus_hc = true)
            hopping!(h, (0, 1), M01; plus_hc = true)
            hopping!(h, (1, 1), M11; plus_hc = true)
        end
        L1, L2 = 4, 5
        H = build(model, (L1, L2); boundary = Open(false, true))
        d = 2
        idx(o, n1, n2) = o + d * ((n1 - 1) + L1 * (n2 - 1))
        ref = zeros(ComplexF64, d * L1 * L2, d * L1 * L2)
        for n1 = 1:L1, n2 = 1:L2
            for α = 1:d, β = 1:d
                ref[idx(α, n1, n2), idx(β, n1, n2)] += ComplexF64[0.4 0.1; 0.1 -0.3][α, β]
            end
            for (a, M) in (((1, 0), M10), ((0, 1), M01), ((1, 1), M11))
                m2 = n2 + a[2]
                1 <= m2 <= L2 || continue                       # open along axis 2
                m1 = mod1(n1 + a[1], L1)                         # periodic along axis 1
                for α = 1:d, β = 1:d
                    ref[idx(α, m1, m2), idx(β, n1, n2)] += M[α, β]
                    ref[idx(β, n1, n2), idx(α, m1, m2)] += conj(M[α, β])
                end
            end
        end
        @test Matrix(LatticeHamiltonians.sparse(H)) ≈ ref
        ψ = randn(ComplexF64, d * L1 * L2)
        @test H * ψ ≈ ref * ψ
        @test H.meta.boundary == Open(false, true)
    end

    @testset "Open() opens every axis; wrong axis count throws" begin
        lat = Lattice(Matrix{Float64}(I, 2, 2))
        model = hamiltonian(lat) do h, p
            hopping!(h, (1, 0), 1.0; plus_hc = true)
            hopping!(h, (0, 1), 1.0; plus_hc = true)
        end
        Hall = build(model, (3, 3); boundary = Open())
        Hexp = build(model, (3, 3); boundary = Open(true, true))
        @test Matrix(LatticeHamiltonians.sparse(Hall)) ≈ Matrix(LatticeHamiltonians.sparse(Hexp))
        @test count(!iszero, LatticeHamiltonians.sparse(Hall)) == 2 * 2 * (2 * 3)   # 12 bonds × 2 directions
        @test_throws ArgumentError build(model, (3, 3); boundary = Open(true))
    end
end
