# KernelAbstractions extension on KA's CPU backend (POCL): the same generated kernels as on GPUs.
using KernelAbstractions

@testset "KernelAbstractions plans (CPU backend), $T" for T in pick((Float64, Float32), (Float64,))
  be = KernelAbstractions.CPU()
  # one pass, two passes (2^13), mixed radices, Bluestein (37, 101), batches, 2D/3D, partial regions
  for (dims, region) in pick((((64,), 1:1), ((1000,), 1:1), ((2^13,), 1:1), ((37,), 1:1), ((101,), 1:1),
                              ((16, 30), 1:1), ((12, 10), 1:2), ((16, 9, 5), 1:3), ((8, 37), 2:2), ((6, 7, 8), 2:3)),
                             thin(T, [((1000,), 1:1), ((2^13,), 1:1), ((37,), 1:1), ((16, 30), 1:1), ((16, 9, 5), 1:3), ((8, 37), 2:2)]))
    x = rand(Complex{T}, dims)
    p = FFTL.plan_ka(be, T, dims, -1; region)
    y = similar(x)
    mul!(y, p, x); KernelAbstractions.synchronize(be)
    @test relerr(y, dftn(x, region)) < tol(T)
    pb = FFTL.plan_ka(be, T, dims, 1; region)
    z = pb * y; KernelAbstractions.synchronize(be)
    @test relerr(z, prod(dims[d] for d in region) .* x) < tol(T)
    zi = inv(p) * y; KernelAbstractions.synchronize(be)
    @test relerr(zi, x) < tol(T)
  end
  # Rader in one kernel (36 = 2²·3²); Bluestein (46 = 2·23) in one kernel for 8 lines and in
  # two launches for one line
  @test length(FFTL.plan_ka(be, T, (8, 37), -1; region = 2:2).steps) == 1
  @test length(FFTL.plan_ka(be, T, (37,), -1).steps) == 1
  @test length(FFTL.plan_ka(be, T, (8, 47), -1; region = 2:2).steps) == 1
  @test length(FFTL.plan_ka(be, T, (47,), -1).steps) == 2
  for dims in ((47,), (8, 47))
    x = rand(Complex{T}, dims)
    y = FFTL.plan_ka(be, T, dims, -1; region = length(dims):length(dims)) * x; KernelAbstractions.synchronize(be)
    @test relerr(y, dftn(x, length(dims):length(dims))) < tol(T)
  end
  # a pass kernel serves every number of batch items (8 lines per workgroup, or 6 columns of a
  # strided dimension): plans for another number reuse it
  for (d1, d2, region) in (((64, 8), (64, 24), 1:1), ((6, 64, 4), (6, 64, 12), 2:2))
    p1 = FFTL.plan_ka(be, T, d1, -1; region); p2 = FFTL.plan_ka(be, T, d2, -1; region)
    @test p1.steps[1][1].f === p2.steps[1][1].f
    x = rand(Complex{T}, d2)
    y = p2 * x; KernelAbstractions.synchronize(be)
    @test relerr(y, dftn(x, region)) < tol(T)
  end
  # plans without own buffers: one scratch array, larger than needed and poisoned, shared by a
  # forward and a backward plan; y holds intermediate results (one buffer for a chain of passes)
  for (dims, region) in (((2^13,), 1:1), ((47,), 1:1), ((12, 10), 1:2), ((16, 9, 5), 1:3), ((6, 7, 8), 2:3))
    x = rand(Complex{T}, dims)
    pf = FFTL.plan_ka(be, T, dims, -1; region, buffers = false)
    pb = FFTL.plan_ka(be, T, dims, 1; region, buffers = false)
    @test isempty(pf.bufs) && FFTL.scratch_size(pf) > 0
    @test FFTL.scratch_size(FFTL.plan_ka(be, T, dims, -1; region)) == 0
    sc = fill(Complex{T}(NaN), max(FFTL.scratch_size(pf), FFTL.scratch_size(pb)) + 5)
    y = similar(x); mul!(y, pf, x, sc)
    z = similar(x); mul!(z, pb, y, sc); KernelAbstractions.synchronize(be)
    @test relerr(y, dftn(x, region)) < tol(T)
    @test relerr(z, prod(dims[d] for d in region) .* x) < tol(T)
    @test_throws ArgumentError mul!(y, pf, x)
    @test_throws DimensionMismatch mul!(y, pf, x, sc[1:FFTL.scratch_size(pf)-1])
  end
  @test length(FFTL.plan_ka(be, T, (16, 9, 5), -1).bufs) == 1
  # in place (InplacePlan): the plans write an output array made at the first call and reused,
  # also through the scaled inverse
  for (dims, region) in (((1000,), 1:1), ((47,), 1:1), ((8, 37), 2:2))
    x = rand(Complex{T}, dims)
    q = FFTL.InplacePlan(FFTL.plan_ka(be, T, dims, -1; region))
    z = copy(x); @test (@inferred q * z) === z; KernelAbstractions.synchronize(be)
    @test relerr(z, dftn(x, region)) < tol(T)
    out = q.out
    @test out isa Array{Complex{T}} && size(out) == dims
    z2 = copy(x); q * z2; KernelAbstractions.synchronize(be)
    @test q.out === out && z2 == z
    qi = inv(q); qi * z; qi * z2; KernelAbstractions.synchronize(be)
    @test relerr(z, x) < tol(T) && z2 == z && qi.out isa Array{Complex{T}}
  end
  # the same for a real-to-real plan
  r = rand(T, 40); q = FFTL.InplacePlan(FFTL.plan_ka_r2r(be, T, (40,), (FFTL.REDFT10,)))
  z = copy(r); @test q * z === z; KernelAbstractions.synchronize(be)
  @test relerr(z, FFTL.r2r(r, FFTL.REDFT10)) < tol(T) && q.out isa Vector{T}
  # CPU plans keep no output array: in place or through a new array per call
  for b in (rand(Complex{T}, 16), Complex{BigFloat}.(rand(Complex{T}, 16)))
    q = FFTL.plan_fft!(b); q * b
    @test q.out === nothing
  end
  # r2c and c2r without own buffers, one scratch for both
  for (dims, region) in (((1000,), 1:1), ((37,), 1:1), ((16, 30), 1:2), ((15, 8), 1:2), ((8, 47, 5), 2:3))
    x = rand(T, dims)
    pf = FFTL.plan_ka_rfft(be, T, dims; region, buffers = false)
    pb = FFTL.plan_ka_brfft(be, T, dims; region, buffers = false)
    sc = fill(Complex{T}(NaN), max(FFTL.scratch_size(pf), FFTL.scratch_size(pb)))
    Y = zeros(Complex{T}, AbstractFFTs.output_size(pf)); mul!(Y, pf, x, sc)
    z = similar(x); mul!(z, pb, Y, sc); KernelAbstractions.synchronize(be)
    @test relerr(Y, FFTL.rfft(x, region)) < tol(T)
    @test relerr(z, prod(dims[d] for d in region) .* x) < tol(T)
  end
  # selected lines (`lines`): the transform along d of the lines whose other indices lie in the
  # given ranges (a periodic wrap is a pair of ranges); all other values of y stay as they were
  wrap(n, k) = (1:k - k ÷ 2, n - k ÷ 2 + 1:n)
  sel(r, n) = r isa Colon ? collect(1:n) : r isa Tuple ? vcat(collect.(r)...) : collect(r)
  for (dims, d, lines) in (((16, 12), 1, (3:7,)), ((32, 24, 20), 1, (wrap(24, 8), wrap(20, 6))),
                           ((32, 24, 20), 2, (wrap(32, 10), :)), ((32, 24, 20, 3), 3, (wrap(32, 10), :, :)),
                           ((37, 12), 1, (wrap(12, 4),)), ((12, 47, 6), 2, (wrap(12, 4), 2:5)), ((8, 2^13), 2, (2:3,)),
                           ((16, 12, 10), 2, (:, :, :))), buffers in (true, false)
    x = rand(Complex{T}, dims)
    ls = length(lines) == length(dims) - 1 ? (lines[1:d-1]..., Colon(), lines[d:end]...) : lines
    idx = ntuple(k -> k == d ? collect(1:dims[d]) : sel(ls[k], dims[k]), length(dims))
    p = FFTL.plan_ka(be, T, dims, -1; region = d, lines, buffers)
    y = fill(Complex{T}(7), dims)
    buffers ? mul!(y, p, x) : mul!(y, p, x, zeros(Complex{T}, FFTL.scratch_size(p)))
    KernelAbstractions.synchronize(be)
    @test relerr(y[idx...], dftn(x, d:d)[idx...]) < tol(T)
    @test count(!=(Complex{T}(7)), y) == prod(length.(idx))
    zi = fill(Complex{T}(7), dims)
    buffers && (mul!(zi, inv(p), y); KernelAbstractions.synchronize(be); @test relerr(zi[idx...], x[idx...]) < tol(T))
  end
  @test_throws ArgumentError FFTL.plan_ka(be, T, (8, 6), -1; region = 1:2, lines = (1:2,))
  @test_throws ArgumentError FFTL.plan_ka(be, T, (8, 6), -1; region = 1, lines = (0:2,))
  @test_throws ArgumentError FFTL.plan_ka(be, T, (8, 6), -1; region = 1, lines = ((4:5, 1:2),))
  @test_throws ArgumentError FFTL.plan_ka(be, T, (8, 6, 4), -1; region = 1, lines = (1:2,))
  p = FFTL.plan_ka(be, T, (8,), -1)
  @test_throws DimensionMismatch mul!(zeros(Complex{T}, 8), p, zeros(Complex{T}, 4))
  x = rand(Complex{T}, 8)
  @test_throws ArgumentError mul!(x, p, x)
end

@testset "KernelAbstractions pass rules under device limits" begin
  E = Base.get_extension(FFTL, :FFTLKernelAbstractionsExt)
  # Float64 on an RTX A6000: 48 KB static, 96 KB dynamic shared memory -> 3072 / 6144 values
  lim = E.Limits(3072, 6144, 1024, 48 << 20)
  for N in (2^12, 2^16, 2^20, 2^22, 1000, 3^9, 5 * 2^18)
    rs = E.default_passes(N, :generic, lim)
    @test prod(rs) == N && all(<=(lim.nmax), rs)
  end
  @test E.default_passes(4096, :generic, lim) == [64, 64]
  # small workgroups: 16 KB and 256 threads
  small = E.Limits(2048, 2048, 256, 8 << 20)
  for N in (2^12, 2^16, 2^20, 1000), prof in (:generic, :apple)
    rs = E.default_passes(N, prof, small)
    @test prod(rs) == N && all(<=(small.nstat), rs)
    s = 1
    for R in rs
      G = E.pass_G(R, s, N ÷ (R * s), 1, 1, 64, small)
      @test cld(G * R, maximum(E.local_radices(R))) <= small.wmax
      s *= R
    end
  end
  # the generated kernels run under these limits (CPU backend)
  be = KernelAbstractions.CPU()
  x = rand(ComplexF32, 2^14)
  p = FFTL.plan_ka(be, Float32, (2^14,), -1; lim = small)
  y = p * x; KernelAbstractions.synchronize(be)
  @test relerr(y, FFTL.plan_fft(ComplexF64.(x)) * ComplexF64.(x)) < tol(Float32)
end

# An array that keeps its batch items (blocks of len elements) in reverse order, gap elements
# apart, and gives the kernels their places through FFTL.itembase; with S = true its linear
# getindex and setindex! throw, so that a transform only reaches it through the item hooks.
import Adapt
struct ItemArray{T,N,S,D} <: AbstractArray{T,N}
  data::D; dims::NTuple{N,Int}; len::Int; gap::Int
end
ItemArray{T,N,S}(data::D, dims, len, gap) where {T,N,S,D} = ItemArray{T,N,S,D}(data, dims, len, gap)
function ItemArray(x::AbstractArray{T,N}, len, gap; strict = false) where {T,N}
  a = ItemArray{T,N,strict}(zeros(T, (length(x) ÷ len) * (len + gap)), size(x), len, gap)
  for i in eachindex(x); a.data[itemplace(a, i)] = x[i]; end
  return a
end
Adapt.adapt_structure(to, a::ItemArray{T,N,S}) where {T,N,S} = ItemArray{T,N,S}(Adapt.adapt(to, a.data), a.dims, a.len, a.gap)
Base.size(a::ItemArray) = a.dims
Base.IndexStyle(::Type{<:ItemArray}) = IndexLinear()
itemcount(a::ItemArray) = prod(a.dims) ÷ a.len
itemplace(a::ItemArray, i) = ((o, r) = divrem(i - 1, a.len); (itemcount(a) - 1 - o) * (a.len + a.gap) + r + 1)
Base.getindex(a::ItemArray{T,N,false}, i::Int) where {T,N} = a.data[itemplace(a, i)]
Base.setindex!(a::ItemArray{T,N,false}, v, i::Int) where {T,N} = (a.data[itemplace(a, i)] = v; a)
Base.getindex(::ItemArray{T,N,true}, ::Int) where {T,N} = error("linear getindex")
Base.setindex!(::ItemArray{T,N,true}, v, ::Int) where {T,N} = error("linear setindex!")
FFTL.itembase(a::ItemArray, o, len) = (itemcount(a) - one(o) - o) * Int32(a.len + a.gap)
FFTL.loaditem(a::ItemArray, b, r) = @inbounds a.data[b + r + one(r)]
FFTL.storeitem!(a::ItemArray, b, r, v) = (@inbounds a.data[b + r + one(r)] = v; nothing)
logical(a::ItemArray) = reshape([a.data[itemplace(a, i)] for i in 1:prod(a.dims)], a.dims)

@testset "KernelAbstractions real transforms (CPU backend), $T" for T in pick((Float64, Float32), (Float64,))
  be = KernelAbstractions.CPU()
  for (sz, reg) in pick((((16,), 1:1), ((15,), 1:1), ((2,), 1:1), ((37,), 1:1), ((12, 10), 1:2), ((12, 10), 2:2), ((9, 8, 6), (1, 3)), ((12, 10), (2, 1)), ((9, 8, 6), (3, 1))),
                        (((16,), 1:1), ((15,), 1:1), ((12, 10), 1:2), ((9, 8, 6), (1, 3))))
    x = randn(T, sz)
    X = FFTL.plan_ka_rfft(be, T, sz; region = reg) * x; KernelAbstractions.synchronize(be)
    @test relerr(X, FFTL.rfft(x, reg)) < tol(T)
    Xc = copy(X)
    z = FFTL.plan_ka_brfft(be, T, sz; region = reg) * X; KernelAbstractions.synchronize(be)
    @test relerr(z, FFTL.brfft(Xc, sz[first(reg)], reg)) < tol(T)
    @test X == Xc
  end
  for k in instances(FFTL.R2RKind), n in pick((2, 5, 8, 33), (8,))
    x = randn(T, n)
    y = FFTL.plan_ka_r2r(be, T, (n,), k) * x; KernelAbstractions.synchronize(be)
    @test relerr(y, FFTL.r2r(x, k)) < 10tol(T)
  end
  x = randn(T, 9, 12, 5); ks = (FFTL.HC2R, FFTL.REDFT00, FFTL.RODFT11)
  p = FFTL.plan_ka_r2r(be, T, size(x), ks; region = 1:3)
  y = p * x; KernelAbstractions.synchronize(be)
  @test relerr(y, FFTL.r2r(x, ks, 1:3)) < 10tol(T)
  @test relerr(inv(p) * y, x) < 10tol(T)
  # DCT/DST-II, -III, -IV of even length and DCT-I inside the DFT's passes (contiguous and strided
  # dimensions, one and two passes, mirrored lanes), in place; DCT-I of 4096 (odd s in the last
  # pass) falls back, and so do DCT-II/DST-II along a strided dimension of odd stride (their post
  # hook works on pairs of columns)
  for k in (FFTL.REDFT10, FFTL.RODFT10, FFTL.REDFT01, FFTL.RODFT01, FFTL.REDFT11, FFTL.RODFT11, FFTL.REDFT00),
      (sz, reg) in pick((((64,), 1), ((32, 4096), 2), ((64, 256), 2), ((16, 64, 32), 1:3), ((6, 10), 1:2), ((17, 4096), 2)), (((64,), 1), ((6, 10), 1:2)))
    x = randn(T, sz)
    p = FFTL.plan_ka_r2r(be, T, sz, k; region = reg)
    stride = prod(sz[1:minimum(reg)-1])
    oddpair = k in (FFTL.REDFT10, FFTL.RODFT10) && stride > 1 && isodd(stride)
    k == FFTL.REDFT00 || @test all(d -> d[1] === (oddpair ? :half : :fused), p.dims)
    y = p * x; KernelAbstractions.synchronize(be)
    @test relerr(y, FFTL.r2r(x, k, reg)) < 10tol(T)
    z = copy(x); mul!(z, p, z); KernelAbstractions.synchronize(be)
    @test relerr(z, y) < 10tol(T)
  end
  # the hooks reach the user's arrays through FFTL.itembase/loaditem/storeitem!: arrays that keep
  # their batch items elsewhere (in reverse order, with gaps), along contiguous and strided
  # dimensions, in one and two passes; with fused hooks only through them (linear getindex and
  # setindex! throw); r2c output and c2r input as half spectra
  for k in (FFTL.REDFT10, FFTL.RODFT10, FFTL.REDFT01, FFTL.RODFT01, FFTL.REDFT11, FFTL.RODFT11, FFTL.REDFT00),
      (sz, reg) in pick((((64, 3), 1), ((4096, 2), 1), ((6, 64, 2), 2), ((32, 4096), 2)), (((64, 3), 1), ((6, 64, 2), 2)))
    # DCT-I: lines of N + 1 (of 4097 it falls back, see above)
    k == FFTL.REDFT00 && (sz[reg] > 64 ? continue : (sz = ntuple(i -> sz[i] + (i == reg), length(sz))))
    x = randn(T, sz); len = prod(sz[1:reg])
    p = FFTL.plan_ka_r2r(be, T, sz, k; region = reg)
    @test all(d -> d[1] === :fused, p.dims)
    X = ItemArray(x, len, 3; strict = true); Y = ItemArray(zeros(T, sz), len, 5; strict = true)
    mul!(Y, p, X); KernelAbstractions.synchronize(be)
    @test relerr(logical(Y), FFTL.r2r(x, k, reg)) < 10tol(T)
  end
  for sz in pick(((64, 3), (4096, 2)), ((64, 3),))
    x = randn(T, sz); h = (sz[1] ÷ 2 + 1, sz[2:end]...)
    Y = ItemArray(zeros(Complex{T}, h), h[1], 2)
    mul!(Y, FFTL.plan_ka_rfft(be, T, sz; region = 1), x); KernelAbstractions.synchronize(be)
    @test relerr(logical(Y), FFTL.rfft(x, 1)) < tol(T)
    X = ItemArray(logical(Y), h[1], 2); z = zeros(T, sz)
    mul!(z, FFTL.plan_ka_brfft(be, T, sz; region = 1), X); KernelAbstractions.synchronize(be)
    @test relerr(z, sz[1] * x) < 10tol(T)
  end
  # DCT-I with n - 1 = 37 (Bluestein) and DST-I with n + 1 = 37 or 3: complex DFT of n ∓ 1
  # between kernels of their own
  for (k, sz, reg) in ((FFTL.REDFT00, (38,), 1), (FFTL.REDFT00, (5, 38), 2), (FFTL.REDFT00, (38, 6), 1:2),
                       (FFTL.RODFT00, (36,), 1), (FFTL.RODFT00, (5, 36), 2), (FFTL.RODFT00, (36, 2), 1:2))
    x = randn(T, sz)
    p = FFTL.plan_ka_r2r(be, T, sz, k; region = reg)
    @test p.dims[1][1] === (k == FFTL.REDFT00 ? :dct1 : :dst1)
    y = p * x; KernelAbstractions.synchronize(be)
    @test relerr(y, FFTL.r2r(x, k, reg)) < 10tol(T)
    z = copy(x); mul!(z, p, z); KernelAbstractions.synchronize(be)
    @test relerr(z, y) < 10tol(T)
  end
end

@testset "KernelAbstractions plans: regions, singleton and padded dimensions" begin
  be = KernelAbstractions.CPU()
  x = rand(ComplexF32, 16, 1, 6)
  @test relerr(FFTL.plan_ka(be, Float32, size(x), -1) * x, dftn(x, 1:3)) < tol(Float32)    # length-1 dimension
  @test relerr(FFTL.plan_ka(be, Float32, size(x), -1; region = 3) * x, dftn(x, 3:3)) < tol(Float32)
  @test FFTL.plan_ka(be, Float32, size(x), -1; region = Int[]) * x == x
  p = FFTL.plan_ka(be, Float32, size(x), 1; region = [3, 3])
  @test FFTL.AbstractFFTs.fftdims(p) == (3,)
  # padded layouts: two plans differing only in dims[1] keep their own kernels
  a = rand(ComplexF32, 8, 4, 16); b = rand(ComplexF32, 4, 8, 16)
  pa = FFTL.plan_ka(be, Float32, size(a), -1; pad = 4)
  ya = pa * a
  FFTL.plan_ka(be, Float32, size(b), -1; pad = 4) * b
  @test pa * a == ya
  @test relerr(ya, dftn(a, 1:3)) < tol(Float32)
  # padded layout next to a one-kernel dimension of prime length (ragged lanes, plain layout
  # only): the arrays that kernel reads and writes stay unpadded
  c = rand(ComplexF64, 128, 128, 37)
  @test relerr(FFTL.plan_ka(be, Float64, size(c), -1; pad = 64) * c, FFTL.fft(c)) < tol(Float64)
end


include("doubleword.jl")

# A floating-point type the GPU plans reject: no conversion from BigFloat for the tables
struct NoBigFloat <: AbstractFloat
  x::Float64
  NoBigFloat(x::Float64) = new(x)
end
# and one without precision(T), which sets the precision of the tables
struct NoPrecision <: AbstractFloat
  x::Float64
end
NoPrecision(x::BigFloat) = NoPrecision(Float64(x))

# literal numbers of generated code
literals(ex::Expr) = reduce(vcat, (literals(a) for a in ex.args); init = Any[])
literals(x::Number) = Any[x]
literals(x) = Any[]

# Another floating-point element type (FFTL.generic_float), as GPUs without Float64 use with
# double-word types built from Float32: here DW, two Float64 (about 106 bits). The twiddle tables
# and the codelet constants are computed in BigFloat, so the errors are near the type's own eps
# (~1e-32) rather than Float64's (~1e-16). Lengths that take Rader's algorithm in Float32 and
# Float64 (37, 101) take Bluestein's.
@testset "KernelAbstractions plans of another element type (CPU backend)" begin
  be = KernelAbstractions.CPU()
  dtol = 1e-29
  setprecision(BigFloat, 128) do
    rdw(dims) = [DW(rand(BigFloat) - 0.5) for _ in CartesianIndices(dims)]
    # prime codelets (11, 13, 31), Bluestein in one pass (37, 101) and in several (4099), and two
    # passes (2^13); 2^13 and 4099 run in the full lists only
    for (dims, region) in pick((((64,), 1:1), ((11,), 1:1), ((13,), 1:1), ((31,), 1:1), ((1000,), 1:1), ((2^13,), 1:1),
                                ((37,), 1:1), ((101,), 1:1), ((4099,), 1:1), ((12, 10), 1:2), ((16, 9, 5), 1:3),
                                ((8, 37), 2:2), ((6, 7, 8), 2:3)),
                               (((64,), 1:1), ((11,), 1:1), ((13,), 1:1), ((31,), 1:1), ((1000,), 1:1),
                                ((37,), 1:1), ((101,), 1:1), ((12, 10), 1:2), ((16, 9, 5), 1:3), ((8, 37), 2:2), ((6, 7, 8), 2:3)))
      x = complex.(rdw(dims), rdw(dims))
      p = FFTL.plan_ka(be, DW, dims, -1; region)
      y = p * x; KernelAbstractions.synchronize(be)
      @test relerr(dwbig.(y), FFTL.fft(dwbig.(x), region)) < dtol
      z = FFTL.plan_ka(be, DW, dims, 1; region) * y; KernelAbstractions.synchronize(be)
      @test relerr(dwbig.(z), prod(dims[d] for d in region) .* dwbig.(x)) < dtol
      z = inv(p) * x; KernelAbstractions.synchronize(be)
      @test relerr(dwbig.(z), FFTL.ifft(dwbig.(x), region)) < dtol
    end
    for (dims, region) in (((1000,), 1:1), ((37,), 1:1), ((64,), 1:1), ((16, 30), 1:2), ((15, 8), 1:2))
      r = rdw(dims)
      Y = FFTL.plan_ka_rfft(be, DW, dims; region) * r; KernelAbstractions.synchronize(be)
      @test relerr(dwbig.(Y), FFTL.rfft(dwbig.(r), region)) < dtol
      s = FFTL.plan_ka_brfft(be, DW, dims; region) * Y; KernelAbstractions.synchronize(be)
      @test relerr(dwbig.(s), prod(dims[d] for d in region) .* dwbig.(r)) < dtol
    end
    # the real-to-real paths: even DCT/DST-II and -III in the DFT's passes, odd DCT-II packed,
    # DCT/DST-IV, DCT-I and DST-I, two kinds in 2-D
    for (kinds, dims) in (((FFTL.REDFT10,), (40,)), ((FFTL.REDFT01,), (40,)), ((FFTL.RODFT10,), (40,)),
                          ((FFTL.RODFT01,), (40,)), ((FFTL.REDFT10,), (33,)), ((FFTL.REDFT11,), (32,)),
                          ((FFTL.RODFT11,), (32,)), ((FFTL.REDFT00,), (38,)), ((FFTL.RODFT00,), (36,)),
                          ((FFTL.REDFT10, FFTL.RODFT01), (12, 10)))
      r = rdw(dims)
      y = FFTL.plan_ka_r2r(be, DW, dims, kinds) * r; KernelAbstractions.synchronize(be)
      @test relerr(dwbig.(y), FFTL.r2r(dwbig.(r), kinds)) < dtol
    end
  end
  # rules of these types: local chains of radix ≤ 4 (Float32 and Float64 keep lradix's), tables
  # from double-Float64 roots for types of at most 106 bits (DW), within a few units of 2^-106
  KAX = Base.get_extension(FFTL, :FFTLKernelAbstractionsExt)
  @test KAX.lradix_max(DW) == 4 && KAX.lradix_max(Float32) == KAX.lradix_max(Float64) == 16
  @test maximum(KAX.local_radices(256, false, KAX.lradix_max(DW))) == 4
  @test KAX.local_radices(256) == KAX.local_radices(256, false, 16) == [16, 16]
  # several-word types: no radix 9; radix 2 for 5-smooth lengths with a 5 and a power-of-two part ≥ 8
  g = KAX.lradix_max(DW)
  @test KAX.local_radices(160, false, g) == [2, 2, 2, 2, 2, 5]
  @test KAX.local_radices(112, false, g) == [4, 4, 7]
  @test KAX.local_radices(100, false, g) == [4, 5, 5]
  @test KAX.local_radices(96, false, g) == [4, 4, 2, 3]
  @test KAX.local_radices(72, false, g) == [4, 2, 3, 3]
  @test KAX.local_radices(45, false, g) == [3, 3, 5]
  @test KAX.local_radices(72) == [8, 9] && KAX.local_radices(160) == [16, 2, 5]   # native types unchanged
  @test KAX.ddtables(DW) && !KAX.ddtables(Float64) && !KAX.ddtables(BigFloat)
  # passes within the workgroup memory of larger values (24-byte complex values on 32 KB: 1365)
  l24 = KAX.Limits(1365, 1365, 1024, 48 << 20, 4)
  for e in 11:24
    @test maximum(KAX.default_passes(1 << e, :apple, l24)) <= 1365
    @test maximum(KAX.dim_passes(1 << e, 64, 64 << e; lim = l24)) <= 1365
  end
  setprecision(BigFloat, 256) do
    for (a, b) in ((0, 7), (-3, 7), (5, 1000), (-123457, 1 << 21), (999_999, 1_000_003))
      z = KAX.dd_cpi(a, b)
      @test abs(Complex(BigFloat(z.re.hi) + z.re.lo, BigFloat(z.im.hi) + z.im.lo) - cispi(big(a) / b)) < 4e-32
    end
  end
  # codelet constants in the number type asked for: Float64 by default, BigFloat for these types
  stmts, = FFTL.codelet(16, -1)
  @test all(x -> x isa Float64, filter(x -> x isa AbstractFloat, literals(Expr(:block, stmts...))))
  setprecision(BigFloat, 256) do
    stmts, = FFTL.codelet(16, -1, BigFloat)
    lits = filter(x -> x isa AbstractFloat, literals(Expr(:block, stmts...)))
    @test !isempty(lits) && all(x -> x isa BigFloat && precision(x) == 256, lits)
    stmts, = FFTL.codelet(13, 1, BigFloat)
    @test all(x -> x isa BigFloat, filter(x -> x isa AbstractFloat, literals(Expr(:block, stmts...))))
  end
  # isbits floating-point types with a conversion from BigFloat and precision(T) only; Float16
  # excluded (as on the CPU)
  @test_throws ArgumentError FFTL.plan_ka(be, Float16, (8,), -1)
  @test_throws ArgumentError FFTL.plan_ka(be, BigFloat, (8,), -1)
  @test_throws ArgumentError FFTL.plan_ka(be, NoBigFloat, (8,), -1)
  @test_throws ArgumentError FFTL.plan_ka(be, NoPrecision, (8,), -1)
end

using MultiFloats

# MultiFloats.jl's Float32x2 (two Float32, the type for GPUs without Float64; tables from
# double-Float64 roots) and Float64x2 (105 bits) against BigFloat
@testset "KernelAbstractions plans of MultiFloats types (CPU backend)" begin
  be = KernelAbstractions.CPU()
  setprecision(BigFloat, 128) do
    for (dims, region) in (((60,), 1:1), ((16, 9), 1:2))
      x = [Complex{Float64x2}(complex(rand(BigFloat) - 0.5, rand(BigFloat) - 0.5)) for _ in CartesianIndices(dims)]
      y = FFTL.plan_ka(be, Float64x2, dims, -1; region) * x; KernelAbstractions.synchronize(be)
      @test relerr(Complex{BigFloat}.(y), FFTL.fft(Complex{BigFloat}.(x), region)) < 1e-29
    end
    for (dims, region) in (((60,), 1:1), ((16, 9), 1:2), ((124,), 1:1), ((101,), 1:1))
      x = [Complex{Float32x2}(complex(rand(BigFloat) - 0.5, rand(BigFloat) - 0.5)) for _ in CartesianIndices(dims)]
      y = FFTL.plan_ka(be, Float32x2, dims, -1; region) * x; KernelAbstractions.synchronize(be)
      @test relerr(Complex{BigFloat}.(y), FFTL.fft(Complex{BigFloat}.(x), region)) < 1e-13
    end
    r = [Float32x2(rand(BigFloat) - 0.5) for _ in 1:40]
    y = FFTL.plan_ka_r2r(be, Float32x2, (40,), (FFTL.REDFT10,)) * r; KernelAbstractions.synchronize(be)
    @test relerr(BigFloat.(y), FFTL.r2r(BigFloat.(r), FFTL.REDFT10)) < 1e-13
  end
end
