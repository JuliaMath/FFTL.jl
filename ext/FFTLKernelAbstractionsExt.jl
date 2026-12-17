# GPU transforms through KernelAbstractions: FFTL's codelet generator in kernels that run a chain
# of global Stockham passes with large radices, each pass one launch computing its butterflies in
# workgroup (threadgroup/shared) memory. Any KA backend (Metal, CUDA, ROCm, oneAPI, CPU).
#
# Global pass (FFTL's stage formula, kernels.jl), N = R·m·s:
#   y[q + s(R p + k)] = W_N^(k p s) · Σ_j x[q + s(p + j m)] · W_R^(j k),   p < m, q < s.
# A lane is one butterfly b = q + s p; its inputs are x[b + (N/R) j], so G adjacent lanes are
# read as contiguous segments of G elements. A workgroup transforms G lanes: it keeps element j
# of lane l at l + G j in workgroup memory and runs the local Stockham chain of R (radices rs,
# start stride G). Output: for s ≥ G, y[(b0 mod s) + l + s R (b0 ÷ s) + s k] (segments of G);
# for s = 1 and m > 1, y[R (b0 + l) + k] (runs of G R) after a transpose in workgroup memory.
# Along dimension d of an array (inner size E, outer size B) the pass is the same with q-stride
# E s; outer indices add E N.
# The twiddle W_N^t is the product of TWLEV table entries: with t = Σ_i t_i 2^(i e) (digits
# t_i < 2^e, e = ⌈log2 N / TWLEV⌉), factor i is W_N^(t_i 2^(i e)) at tw[offw + i 2^e + t_i].
# Small tables stay in the L1 cache: the first pass looks up a different t in every thread.
#
# Kernels are generated per parameter set when a plan is made (Core.eval into `Kernels`) and
# called through `invokelatest`. The pass, workgroup and padding rules are measured on an Apple
# M1 Max (Metal, Float32) against Metal.jl's FFT; other GPUs work but are not tuned for.
# On CUDA a pass whose workgroup buffer exceeds the static 48 KB becomes a raw CUDA kernel with
# dynamic shared memory (see DYN_BYTES): rule generation then sees the larger capacity nmax.
module FFTLKernelAbstractionsExt

using FFTL, KernelAbstractions, LinearAlgebra
import AbstractFFTs
const KA = KernelAbstractions

# Float64 literals of the generated code as T (Metal has no Float64), and the BigFloat literals of
# the codelets of other element types (FFTL.codelet with F = BigFloat).
retype(ex::Expr, T) = Expr(ex.head, (retype(a, T) for a in ex.args)...)
retype(x::Float64, T) = T(x)
retype(x::BigFloat, T) = T(x)
retype(x, T) = x

# The codelet statements on the limbs F of a double-word type (see Kernels.Limbs): BigFloat
# constants as normalized pairs of F, the vector type VT as Complex{Limbs{F}}, and the rotations
# fcadd270(zero(VT), x), fcadd90(zero(VT), x) as swaps instead of additions of zero.
function limbs_code(ex::Expr, F)
  if ex.head === :call && length(ex.args) == 3 && ex.args[1] in (:fcadd270, :fcadd90) && ex.args[2] == :(zero(VT))
    return :($(ex.args[1] === :fcadd270 ? :rot270 : :rot90)($(limbs_code(ex.args[3], F))))
  end
  Expr(ex.head, (limbs_code(a, F) for a in ex.args)...)
end
limbs_code(x::BigFloat, F) = (h = F(x); :(Limbs{$F}($h, $(F(x - h)))))
limbs_code(x::Symbol, F) = x === :VT ? :(Complex{Limbs{$F}}) : x
limbs_code(x, F) = x

# Element types: Float32 and Float64 (FFTL.FFTLFloat), and the other floating-point types of the
# generic CPU path (FFTL.generic_float), such as double-word types built from Float32 that give
# more than single precision on GPUs without Float64. For the latter the twiddle tables and the
# codelet constants are computed in BigFloat (Float64 would limit them to about 1e-16), lengths
# that take Rader's algorithm take Bluestein's (Rader's table holds integers read with
# unsafe_trunc), and CUDA runs them through KernelAbstractions' launches (the raw kernels compute
# some twiddles on the device in T).
# Double-word types that implement FFTL.double_word (hi + lo of two F) compute the butterflies and
# twiddle products on their limbs (Kernels.Limbs, `limbs` in pass_kernel), not with T's operations.
native(::Type{T}) where {T} = T <: FFTL.FFTLFloat
function check_eltype(::Type{T}) where {T}
  native(T) && return T
  FFTL.generic_float(T) && isbitstype(T) && hasmethod(T, Tuple{BigFloat}) && has_precision(T) && return T
  throw(ArgumentError("GPU plans need Float32, Float64 or another isbits floating-point type other than Float16 with a conversion from BigFloat and a method of precision, got $T"))
end
# precision(T) decides the precision of the tables; Base's fallback for AbstractFloat throws
has_precision(::Type{T}) where {T} = try precision(T) isa Integer catch; false end

# The tables and constants of another type are computed in BigFloat of precision(T) + 64 bits, at
# least 256: f() in that precision. (On Julia 1.10 setprecision sets the precision of all tasks
# while f runs; from 1.11 on it is scoped to the task.)
type_precision(::Type{T}) where {T} = Int(precision(T))
table_precision(::Type{T}) where {T} = max(256, type_precision(T) + 64)
intables(f, ::Type{T}) where {T} = native(T) ? f() : setprecision(f, BigFloat, table_precision(T))

# Error-free transformations of a sum, for the host tables (DD) and the kernels (Kernels.Limbs):
# s + e == a + b exactly, s = fl(a + b). TwoSum (Knuth) for any a, b; FastTwoSum (Dekker, 1971)
# for |a| ≥ |b|. Own implementations from the published algorithms.
@inline two_sum(a, b) = (s = a + b; v = s - a; (s, (a - (s - v)) + (b - v)))
@inline fast_two_sum(a, b) = (s = a + b; (s, b - (s - a)))

# Double-Float64 values hi + lo (about 106 bits) for the tables of types of at most 106 bits:
# exp(iπ a/b) as the product of two correctly rounded roots of a small table (as the factor
# tables of the long four-step on the CPU), one complex product per entry instead of a BigFloat
# cispi (3 µs). The error is that of the product, a few units of 2^-106.
struct DD <: Real
  hi::Float64
  lo::Float64
end
@inline function Base.:+(x::DD, y::DD)
  s, e = two_sum(x.hi, y.hi); t, f = two_sum(x.lo, y.lo)
  s, e = fast_two_sum(s, e + t)
  DD(fast_two_sum(s, e + f)...)
end
Base.:-(x::DD) = DD(-x.hi, -x.lo)
Base.:-(x::DD, y::DD) = x + (-y)
@inline function Base.:*(x::DD, y::DD)
  p = x.hi * y.hi
  DD(fast_two_sum(p, fma(x.hi, y.lo, fma(x.lo, y.hi, fma(x.hi, y.hi, -p))))...)
end
function Base.:/(x::DD, y::DD)
  q1 = x.hi / y.hi; r = x - DD(q1, 0.0) * y; q2 = r.hi / y.hi
  DD(fast_two_sum(q1, q2)...)
end
DD(x::BigFloat) = (h = Float64(x); DD(h, Float64(x - h)))
DD(x::Union{Integer,Float64}) = DD(Float64(x), 0.0)
DD(x::DD) = x
Base.promote_rule(::Type{DD}, ::Type{<:Union{Integer,Float64}}) = DD
Base.convert(::Type{DD}, x::Union{Integer,Float64}) = DD(x)
Base.zero(::Type{DD}) = DD(0.0, 0.0)
Base.one(::Type{DD}) = DD(1.0, 0.0)
# a DD value in T (T(lo) adds the bits beyond Float64's)
todd(::Type{T}, x::DD) where {T} = T(x.hi) + T(x.lo)

# The roots exp(iπ r/b), r < W, and exp(iπ qW/b), 0 ≤ q ≤ 2b/W, W ≈ √(2b), of one denominator b
const ROOTS = Dict{Int,Tuple{Int,Vector{Complex{DD}},Vector{Complex{DD}}}}()
const ROOTS_LOCK = ReentrantLock()
function dd_roots(b::Int)
  @lock ROOTS_LOCK get!(ROOTS, b) do
    W = isqrt(2b) + 1
    c(r) = (z = setprecision(() -> cispi(big(r) / b), BigFloat, 256); Complex(DD(real(z)), DD(imag(z))))
    (W, [c(r) for r in 0:W-1], [c(q * W) for q in 0:2b ÷ W])
  end
end
function dd_cpi(a::Int, b::Int)
  W, lo, hi = dd_roots(b)
  r = mod(a, 2b)
  hi[r ÷ W + 1] * lo[r % W + 1]
end
# DD tables for the types of at most 106 bits that convert from Float64
ddtables(::Type{T}) where {T} = !native(T) && type_precision(T) <= 106 && hasmethod(T, Tuple{Float64})

# exp(iπ a/b) for a table of element type T: in Float64 for Float32 and Float64, in DD (ddtables)
# or in BigFloat (call within intables)
cpi(::Type{T}, a, b) where {T} = native(T) ? cispi(a / b) : ddtables(T) ? dd_cpi(Int(a), Int(b)) : cispi(big(a) / b)
# a table of element type T from the values f() computes (see cpi)
tovalue(::Type{T}, z::Complex{DD}) where {T} = Complex(todd(T, real(z)), todd(T, imag(z)))
tovalue(::Type{T}, z) where {T} = Complex{T}(z)
table(f, ::Type{T}) where {T} = intables(() -> map(z -> tovalue(T, z), f()), T)

# Generated kernels live here: KernelAbstractions' macros and the codelet operations in scope.
module Kernels
  using KernelAbstractions
  import FFTL
  import FFTL: fcadd90, fcadd270, ccmul, cconst
  import ..two_sum, ..fast_two_sum
  # padded layout (n1, pad): logical index l at l + pad ⌊l / n1⌋
  @inline padmap(l, n1, pad) = l + pad * (l ÷ n1)

  # Limb arithmetic of double-word element types (FFTL.double_word(T) = F): a value in the kernel
  # is an unnormalized pair (h, l) of F whose low limb collects the rounding errors. A sum is h1 + h2
  # with an error-free two_sum, its error and l1 + l2 added to the low limb (8 operations); a
  # product is h1·h2 with its FMA error and the cross terms h1·l2, l1·h2 in the low limb (4; l1·l2
  # is dropped). The double-word sum of MultiFloats normalizes after every operation (20). Without
  # normalization the low limb is not bounded by ulp(h)/2 but by a few units of 2^-p of the
  # operands' magnitudes (p the precision of F); the errors stay of the order 2^-2p relative to the
  # inputs of a butterfly, which is the measure of an FFT's error. Pairs are normalized
  # (fast_two_sum) where they are stored as T, once per butterfly output: kept unnormalized from
  # stage to stage in workgroup memory the low limbs grow, and with them the error (1.4 to 1.7
  # times, for 2 to 4 % less time; see the design decisions).
  struct Limbs{F} <: Real
    h::F
    l::F
  end
  @inline function Base.:+(a::Limbs{F}, b::Limbs{F}) where {F}
    s, e = two_sum(a.h, b.h)
    Limbs{F}(s, e + (a.l + b.l))
  end
  @inline Base.:-(a::Limbs{F}) where {F} = Limbs{F}(-a.h, -a.l)
  @inline Base.:-(a::Limbs{F}, b::Limbs{F}) where {F} = a + (-b)
  @inline function Base.:*(a::Limbs{F}, b::Limbs{F}) where {F}
    p = a.h * b.h
    Limbs{F}(p, fma(a.l, b.h, fma(a.h, b.l, fma(a.h, b.h, -p))))
  end
  @inline Base.muladd(a::Limbs{F}, b::Limbs{F}, c::Limbs{F}) where {F} = a * b + c
  @inline Base.zero(::Type{Limbs{F}}) where {F} = Limbs{F}(zero(F), zero(F))
  # complex values of T as pairs of limbs and back (normalized)
  @inline limbs(::Type{F}, x) where {F} = ((h, l) = FFTL.dw_limbs(x); Limbs{F}(h, l))
  @inline tolimbs(::Type{F}, z::Complex) where {F} = Complex(limbs(F, real(z)), limbs(F, imag(z)))
  @inline tolimbs(::Type{F}, z::Complex{Limbs{F}}) where {F} = z
  @inline fromlimbs(::Type{T}, x::Limbs) where {T} = FFTL.dw_value(T, fast_two_sum(x.h, x.l)...)
  @inline fromlimbs(::Type{T}, z::Complex{<:Limbs}) where {T} = Complex(fromlimbs(T, real(z)), fromlimbs(T, imag(z)))
  @inline fromlimbs(::Type{T}, z::Complex{T}) where {T} = z
  # a rotation by ∓i (the codelets' fcadd270/fcadd90 with a zero first argument)
  @inline rot270(z::Complex) = Complex(imag(z), -real(z))
  @inline rot90(z::Complex) = Complex(-imag(z), real(z))
  # selected lines of a full array (LineMap, see line_layout): the compact index l splits into
  # one index per dimension group (count c, full size n, ranges (s1, l1), (s2, l2) zero-based);
  # each maps into its ranges, the full index is the sum over groups with the full strides
  struct LineMap{P} end
  @generated function padmap(l, ::LineMap{P}, ::Nothing) where {P}
    ex = Expr(:block, :(t = l), :(a = zero(Int32)))
    stride = 1
    for (g, (c, n, s1, l1, s2, l2)) in enumerate(P)
      last = g == length(P)
      push!(ex.args, last ? :(cg = t) : :(cg = t % $(Int32(c))))
      last || push!(ex.args, :(t = t ÷ $(Int32(c))))
      f = l2 == 0 ? (s1 == 0 ? :cg : :(cg + $(Int32(s1)))) :
          :(ifelse(cg < $(Int32(l1)), cg + $(Int32(s1)), cg + $(Int32(s2 - l1))))
      push!(ex.args, stride == 1 ? :(a += $f) : :(a += $(Int32(stride)) * $f))
      stride *= n
    end
    push!(ex.args, :a)
    :(@inbounds $ex)
  end
end

# The lines of an array of size `dims` that a plan along dimension d transforms: `lines` has one
# entry per other dimension (or one per dimension with Colon() at d), each Colon(), a UnitRange
# or a tuple of two UnitRanges (a periodic wrap such as (1:a, n-b+1:n)). Returns the compact
# size (each other dimension cut to its selected count) and the map from the compact linear
# index to the full one (nothing when all lines are selected).
function line_layout(dims::NTuple{D,Int}, d, lines) where {D}
  lines isa Tuple || throw(ArgumentError("lines must be a tuple"))
  sel = length(lines) == D - 1 ? Any[lines[1:d-1]..., Colon(), lines[d:end]...] :
        length(lines) == D && lines[d] isa Colon ? Any[lines...] :
        throw(ArgumentError("lines needs one entry per dimension other than $d (got $(length(lines)) for $D dimensions)"))
  function ranges(r, n)
    r isa Colon && return [(0, n)]
    rs = r isa AbstractUnitRange ? [r] : r isa Tuple{AbstractUnitRange,AbstractUnitRange} ? [r...] :
         throw(ArgumentError("lines: each entry must be Colon(), a UnitRange or a tuple of two UnitRanges, got $(typeof(r))"))
    filter!(!isempty, rs)
    all(q -> 1 <= first(q) && last(q) <= n, rs) || throw(ArgumentError("lines: range outside 1:$n"))
    length(rs) == 2 && last(rs[1]) >= first(rs[2]) && throw(ArgumentError("lines: the two ranges must be increasing and disjoint"))
    length(rs) == 2 && last(rs[1]) + 1 == first(rs[2]) && (rs = [first(rs[1]):last(rs[2])])
    [(first(q) - 1, length(q)) for q in rs]
  end
  rg = [ranges(sel[k], dims[k]) for k in 1:D]
  cnt = [sum(last, r; init = 0) for r in rg]
  dimsc = ntuple(k -> cnt[k], D)
  # consecutive whole dimensions are one group
  groups = Tuple{Int,Int,Int,Int,Int,Int}[]
  for k in 1:D
    whole = rg[k] == [(0, dims[k])]
    if whole && !isempty(groups) && groups[end][3:6] == (0, groups[end][2], 0, 0)
      g = groups[end]; groups[end] = (g[1] * dims[k], g[2] * dims[k], 0, g[2] * dims[k], 0, 0)
    else
      r = rg[k]
      push!(groups, length(r) == 2 ? (cnt[k], dims[k], r[1]..., r[2]...) :
                    isempty(r) ? (0, dims[k], 0, 0, 0, 0) : (cnt[k], dims[k], r[1]..., 0, 0))
    end
  end
  lm = length(groups) == 1 ? nothing : Kernels.LineMap{Tuple(groups)}()
  dimsc, lm
end

# Complex values per static workgroup buffer at most (32 KB of ComplexF32): the pass rules are
# measured up to this size. A device with less workgroup memory lowers it (Limits.nstat).
const NMAX = 4096

# On CUDA workgroup buffers may exceed the 32 KB of NMAX: @localmem lowers to static shared
# memory (ptxas caps it at 48 KB), but CUDA also offers dynamic shared memory with an opt-in
# limit beyond 48 KB (99 KB per block on the RTX A6000, sm_86). Such passes skip Kernel-
# Abstractions entirely: the generated kernel is a plain function using CUDA.CuDynamicShared
# Memory / sync_threads that KAPlan compiles with @cuda launch=false for the argument types it
# will see, and launches raw with a shmem kwarg (KA's backend_launch passes no launch kwargs).
# Only CUDA backends get this flavor (Limits.nmax > Limits.nstat); Metal, CPU and other
# backends keep their static buffers and launch path.
const DYN_BYTES = 96 << 10 # dynamic shared memory per CUDA workgroup at most (measured on sm_86)

# The package of a backend (CUDA, Metal, ...), loaded since the backend object exists
backend_module(backend) = Base.moduleroot(parentmodule(typeof(backend)))
const CUDA_MODULE = Ref{Module}()
cuda_mod() = (isassigned(CUDA_MODULE) || (CUDA_MODULE[] = Base.require(Base.identify_package("CUDA"))); CUDA_MODULE[])

# Hardware limits a plan is built for, in complex values of the plan's element type:
#   nstat  per static workgroup buffer (@localmem): device workgroup memory, at most NMAX
#   nmax   per workgroup with CUDA dynamic shared memory (opt-in limit, at most DYN_BYTES);
#          nstat on other backends and for element types other than Float32 and Float64
#   wmax   threads per workgroup
#   slc    bytes of the system level cache (Apple GPUs; the :apple rules use it)
#   rmax   largest radix of the power-of-two part of the local chains (lradix_max of the type);
#          the kernels and their twiddle tables take it from the same Limits
struct Limits
  nstat::Int
  nmax::Int
  wmax::Int
  slc::Int
  rmax::Int
end
Limits(nstat, nmax, wmax, slc) = Limits(nstat, nmax, wmax, slc, 16)
const LIM0 = Limits(NMAX, NMAX, 1024, 48 << 20)   # M1 Max, Float32

# System level cache of Apple chips by name (not reported by Metal). The M1 Max value is the one
# the :apple rules are measured with; the others follow the published tiers of the M1/M2
# generations (base 8 MB, Pro 24 MB, Max 48 MB, Ultra 96 MB) and are not measured.
function apple_slc(name)
  occursin("Ultra", name) ? 96 << 20 : occursin("Max", name) ? 48 << 20 :
  occursin("Pro", name) ? 24 << 20 : 8 << 20
end

# (workgroup memory bytes, dynamic shared memory bytes, threads per workgroup, SLC bytes) of the
# backend's current device; `nothing` where the backend is not known (then LIM0's values apply).
function device_info(backend)
  name = nameof(typeof(backend))
  M = backend_module(backend)
  if name === :CUDABackend
    CUDA_MODULE[] = M
    dev = M.device()
    attr(a) = Int(M.attribute(dev, getfield(M, Symbol(:DEVICE_ATTRIBUTE_, a))))
    return (attr(:MAX_SHARED_MEMORY_PER_BLOCK), min(attr(:MAX_SHARED_MEMORY_PER_BLOCK_OPTIN), DYN_BYTES),
            attr(:MAX_THREADS_PER_BLOCK), 0)
  elseif name === :MetalBackend
    dev = M.device()
    return (Int(dev.maxThreadgroupMemoryLength), 0, Int(dev.maxThreadsPerThreadgroup.width), apple_slc(String(dev.name)))
  end
  nothing
end

function device_limits(backend, ::Type{T}) where {T}
  info = try device_info(backend) catch; nothing end
  rmax = lradix_max(T)
  # other backends (CPU, ROCm, oneAPI): the M1 values; for the other element types as many values
  # as fit 32 KB (NMAX complex Float32), as their values may take up to 32 bytes each
  if info === nothing
    n = native(T) ? LIM0.nstat : min(NMAX, (NMAX * sizeof(ComplexF32)) ÷ sizeof(Complex{T}))
    return Limits(n, native(T) ? LIM0.nmax : n, LIM0.wmax, LIM0.slc, rmax)
  end
  tg, dyn, wmax, slc = info
  nstat = min(NMAX, tg ÷ sizeof(Complex{T}))
  # dynamic shared memory takes the raw CUDA kernels, which only Float32 and Float64 use
  nmax = native(T) ? max(nstat, dyn ÷ sizeof(Complex{T})) : nstat
  Limits(nstat, nmax, min(wmax, 1024), slc > 0 ? slc : LIM0.slc, rmax)
end

# CUDA needs to be in scope in Kernels for the dyn flavor; the compile helper is installed once
function cuda_support!()
  isdefined(Kernels, :CUDA) || Core.eval(Kernels, :(const CUDA = $(cuda_mod())))
  isdefined(Kernels, :cuda_dyn_compile) || Core.eval(Kernels, quote
    # bounds of the thread and block index as KernelAbstractions states them: LLVM then keeps
    # the index arithmetic in unsigned 32 bit (latency-bound passes with few blocks, 65536: 20 %)
    @inline assume(c::Bool) = Base.llvmcall(("""
      declare void @llvm.assume(i1)
      define void @entry(i8 %c) #0 {
        %b = trunc i8 %c to i1
        call void @llvm.assume(i1 %b)
        ret void
      }
      attributes #0 = { alwaysinline }""", "entry"), Cvoid, Tuple{Bool}, c)
    # compile a raw pass kernel for these argument types; with dynamic shared memory (bytes > 0)
    # raise the function's > 48 KB opt-in ceiling before it is ever launched, with static shared
    # memory set the launch bounds (maxthreads) as KernelAbstractions does for a static workgroup
    function cuda_dyn_compile(f, y, x, tw, cin, cout, bytes, maxthreads = 0)
      k = maxthreads > 0 ? CUDA.@cuda(launch=false, maxthreads=maxthreads, f(y, x, tw, cin, cout)) :
                           CUDA.@cuda(launch=false, f(y, x, tw, cin, cout))
      bytes > 0 && (CUDA.attributes(k.fun)[CUDA.FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES] = bytes)
      return k
    end
  end)
end

# @synchronize (workgroup barrier) becomes sync_threads in the CUDA flavor
unsync(x) = x
unsync(ex::Expr) = ex.head === :macrocall && ex.args[1] === Symbol("@synchronize") ?
  :(CUDA.sync_threads()) : Expr(ex.head, (unsync(a) for a in ex.args)...)

rename(ex::Expr, suf) = Expr(ex.head, (rename(a, suf) for a in ex.args)...)
rename(s::Symbol, suf) = (str = string(s); (startswith(str, "c") || startswith(str, "a")) && length(str) > 1 && all(isdigit, str[2:end]) ? Symbol(str, "_", suf) : s)
rename(x, suf) = x

const PKERNELS = Dict{Any,Any}()
const PKERNELS_LOCK = ReentrantLock()
# Radix 8 from 512 on: twice the threads per workgroup (batch 4096 × 1024: 0.95× Metal
# instead of 1.36×, batch 512 × 4096: 0.89× instead of 1.08×); below, radix 16.
lradix(n) = n >= 512 ? 8 : 16
# Largest radix of the power-of-two part of the local chains: lradix's for Float32 and Float64,
# GENERIC_RMAX for the other element types, whose values take several registers each (A/B on the
# held-out sizes: 0.71 to 0.84 of the time of radix 16, see the design decisions)
const GENERIC_RMAX = 4
lradix_max(::Type{T}) where {T} = native(T) ? 16 : GENERIC_RMAX
const TWLEV = 3             # number of factor tables of W_N^t
# Largest radix of a stage that computes on the limbs (Kernels.Limbs) in a chain of several
# stages; above it (23, 29, 31) the stage uses the type's own arithmetic. Limb codelets of these
# primes next to other stages made passes slower (M4 Max, Float32x2, times relative to the type's
# arithmetic: 558 = [2, 3, 3, 31] 1.08, 124×38×100 1.29, 138×96×68 1.19, 966×1298 1.13), alone in a
# chain faster (31³ 0.54, 1024×29 0.57, 2048×23 0.59); radix 19 and below gain in either place.
const LIMB_MAX_RADIX = 19

# Largest prime factor with a codelet in a kernel; lengths with larger ones use Bluestein's
# algorithm.
const KA_MAX_PRIME = 31

# Radices of a chain of length n: the power-of-two part as radix-R codelets and one remainder
# (first), then the odd part: pairs of 3 as 9 (`nine`, else each 3 alone), other primes
# (≤ KA_MAX_PRIME) alone.
# `balanced` (the fused Bluestein and Rader kernels, many lines): for lengths that are not a
# power of two the fewest stages of radices ≤ 16 (a larger prime factor alone), of these the
# one with the smallest largest radix, in decreasing order. Few, even stages need few rounds of
# butterflies per thread (M1, µs for 1009² dimension 1 / 2: 1008 as [12, 12, 7] 141/139,
# [16, 9, 7] 215/250, [8, 2, 9, 7] 249/310; 100 as [10, 10] 83/83, [4, 5, 5] 99/73). Plain
# passes keep the many small stages: a single line of 1500 (r2c 3000) runs in one workgroup,
# where [4, 3, 5, 5, 5] has 300 threads and [15, 10, 10] 100 (41 against 58 µs).
# rmax < 8 (GENERIC_RMAX, the types of several words): no radix 9, and radix 2 for the power-of-two
# part of 5-smooth lengths with a factor 5 and a power-of-two part ≥ 8 (the radix 5 sets the
# threads of the pass). Measured per pass length (5-smooth 16 to 1024, contiguous and strided
# lines, Float32x2 and Float32x3) and on held-out sizes, where a factor 7 kept radix 4 (1792×500:
# 1.12 and 1.38 times the time with radix 2); see the design decisions.
# The balanced chains do not take rmax: the one-kernel Bluestein kernels of these types keep
# radices up to 16 and radix 9 for lengths that are not powers of two (not measured with them).
function local_radices(n, balanced = false, rmax = 16)
  balanced && !ispow2(n) && return balanced_radices(n)
  rmax >= 8 && return chain_radices(n, min(lradix(n), rmax))
  o = n >> trailing_zeros(n); m = o
  for p in (3, 5); while m % p == 0; m ÷= p; end; end
  chain_radices(n, m == 1 && o % 5 == 0 && n ÷ o >= 8 ? 2 : rmax; nine = false)
end

function balanced_radices(n)
  f, rest = FFTL.factorize(n, KA_MAX_PRIME)
  @assert rest == 1 "prime factor > $(KA_MAX_PRIME)"
  cap = max(16, maximum(keys(f); init = 1))
  best = Int[]
  # non-increasing factorisations with factors ≤ lo
  function walk(m, lo, acc)
    if m == 1
      better = isempty(best) || length(acc) < length(best) ||
               (length(acc) == length(best) && maximum(acc) < maximum(best))
      better && (best = copy(acc))
      return
    end
    !isempty(best) && length(acc) + 1 > length(best) && return
    for d in min(lo, m):-1:2
      m % d == 0 || continue
      push!(acc, d); walk(m ÷ d, d, acc); pop!(acc)
    end
  end
  walk(n, cap, Int[])
  best
end

function chain_radices(n, R = lradix(n); nine = true)
  r = Int[]; m = n >> trailing_zeros(n); p2 = n ÷ m
  while p2 >= R; push!(r, R); p2 ÷= R; end
  p2 > 1 && push!(r, p2)
  f, rest = FFTL.factorize(m, KA_MAX_PRIME)
  @assert rest == 1 "prime factor > $(KA_MAX_PRIME)"
  e3 = get(f, 3, 0)
  nine ? (append!(r, fill(9, e3 ÷ 2)); isodd(e3) && push!(r, 3)) : append!(r, fill(3, e3))
  for p in sort!(collect(keys(f))); p == 3 || append!(r, fill(p, f[p])); end
  r
end

# offset of the four-step factor tables behind the local twiddles
local_twcount(n, rs) = sum((R - 1) * (L ÷ R) for (R, L) in zip(rs, accumulate(÷, [n; rs[1:end-1]])); init = 0)

# Hooks for Bluestein along a dimension (Nx, Ny > 0): the first pass (s = 1) reads element i of
# an input of length Nx along the dimension times cin[i], zero for i ≥ Nx; the last pass (m = 1)
# writes element i < Ny of an output of length Ny along the dimension times cout[i]. With
# `xreal` the input is real with lines of Nx + 1 (DCT-I, see ka_real.jl) and element i is
# xe_2i + i xe_2i+1 of their even extension (xe_j = x_(2Nx-j) for j > Nx).
# `blue2`: the whole Bluestein convolution of a line in one kernel (one pass, N = M): forward
# FFT of the chirped input (cin), product with b̂ (cout) at the loads of the backward FFT, which
# writes the first Ny elements times the chirp (cin); workgroup memory holds the spectrum.
# Hooks for real transforms along dimension 1 (E = 1, N = n/2, see ka_real.jl):
#   rhook = +1 (c2r, first pass): element i of the input is Z_i = (X_i + conj X_(N-i)) +
#     cin[i] (X_i - conj X_(N-i)), X a half spectrum with N + 1 values per line;
#   rhook = -1 (r2c, last pass): the output is the half spectrum X_K = (Z_K + conj Z_(N-K))/2 +
#     cout[K] (Z_K - conj Z_(N-K)), K = 0…N, of the pass result Z. With s > 1 a workgroup takes
#     G/2 lanes q from the front and the G/2 mirrored lanes s - q, so that Z_K and Z_(N-K) meet
#     in its workgroup memory (q = 0 and q = s/2 are their own mirrors); G must be even.
#   rhook = 2 / 3 (DCT-II / DST-II of the real lines of length 2N, see ka_real.jl): `pre` reads
#     element i of z = r_2i + i r_2i+1 of the permuted real line (r_j = x_2j for j < N, else
#     ±x_2(2N-1-j)+1, minus for DST-II); `post` turns the pass result Z into the real output:
#     R_K = (Z_K + conj Z_(N-K))/2 + cout[K] (Z_K - conj Z_(N-K)), u_K = cin[K] R_K,
#     y_K = 2 Re u_K, y_(2N-K) = -2 Im u_K (DST-II: at 2N-1-K and K-1), pairs as for r2c.
#   rhook = 4 / 5 (DCT-III / DST-III of real lines of length 2N): `pre` computes element K of the
#     input C from the real line y (reversed for DST-III, y_2N = 0) as
#     C_K = cin[K] (y_K - i y_(2N-K)) + cout[K] (y_(N-K) + i y_(N+K)) (tables in ka_real.jl);
#     `post` writes element K of the result z as r_2K = Re z_K, r_2K+1 = Im z_K to x_2j = r_j
#     (j < N), x_2j+1 = r_(2N-1-j), signed (-1)^j for DST-III.
#   rhook = 6 / 7 (DCT-IV / DST-IV of real lines of length 2N): `pre` reads element K as
#     (x_2K ∓ i x_(2N-1-2K)) cin[K] (minus for DCT-IV); `post` writes element K of the result times
#     cout[K] as y_2K = 2 Re, y_(2N-1-2K) = 2 Im (reversed indices for DST-IV).
#   Hooks 4–7 act per element at the first pass's loads and the last pass's stores, any layout.
#   rhook = 8 (DCT-I of real lines of length N + 1 as the r2c of their even extension of length
#     2N): `pre` reads element K as xe_2K + i xe_2K+1 with xe_i = x_i (i ≤ N), x_(2N-i) (i > N);
#     `post` is the r2c pair hook writing only the real parts, y_K = Re X_K (K = 0…N).
#   `pre` and `post` select the hook in the first and the last pass (both in a one-pass plan).
#   Along a strided dimension (E > 1, DCT hooks only) lane e + E q is column e: the first pass
#   needs G | E; with s > 1 the last pass takes G/2 columns at q and the same columns at s - q
#   (q = 0 with s/2), which needs (G/2) | E.
function pass_kernel(R, G, σ, T, s, N, E = 1, B = 1; Nx = 0, Ny = 0, padx = (1, 0), pady = (1, 0), lim = LIM0, rhook = 0,
                     pre = rhook > 0, post = rhook < 0, xreal = false, blue2 = false, ragged = false, rader = false, rpack = nothing, raw = false,
                     limbs = false)
  rhook = abs(rhook)
  @lock PKERNELS_LOCK get!(PKERNELS, (R, G, σ, T, s, N, E, B, Nx, Ny, padx, pady, G * R > lim.nstat, lim.rmax, rhook, pre, post, xreal, blue2, ragged, rader, rpack, raw, limbs)) do
    # padded layouts (n1, pad): logical index L at L + pad ⌊L / n1⌋; a LineMap (padx/pady of a
    # plan over selected lines) maps through the same padmap
    PX = padx isa Tuple ? Int32.(padx) : (padx, nothing); PY = pady isa Tuple ? Int32.(pady) : (pady, nothing)
    plainx = padx isa Tuple ? padx == (1, 0) : true; plainy = pady isa Tuple ? pady == (1, 0) : true
    # the addresses of the kernels that only read and write the plain layout (ragged lanes, Rader)
    xr(ex) = padx isa Tuple ? ex : :(padmap($ex, $padx, nothing))
    yr(ex) = pady isa Tuple ? ex : :(padmap($ex, $pady, nothing))
    rs = local_radices(R, blue2, lim.rmax)
    m = N ÷ (R * s)
    sp = E * s                           # stride of q in memory
    Lp = E * N ÷ R                       # lanes per batch item
    batchlanes = Lp == 1 && G > 1        # one-pass transforms with E = 1: lanes are batch items
    @assert R * m * s == N
    @assert ragged ? (s == 1 && m == 1 && (E > 1 || blue2) && rhook == 0 && plainx && plainy) :
            batchlanes ? B % G == 0 : (Lp % G == 0 && (sp > 1 || m % G == 0))
    crossing = !ragged && sp > 1 && sp % G != 0   # lanes of a workgroup span several p: p, q per lane
    # ragged (one pass along a strided dimension): lanes are the E·B lines in memory order,
    # cld(E B, G) workgroups; the lanes past the last line take the last line again and store
    # the same values twice
    NL = E * B
    lane(l) = ragged ? :(min(b0 + $l, $(Int32(NL - 1)))) : :(b0 + $l)
    Rmax = maximum(rs)
    nel = G * R
    nbuf = nel + (rader && rpack !== nothing ? 2G : 0)
    W = cld(nel, Rmax)                   # threads per workgroup
    dyn = nel > lim.nstat                # workgroup buffer beyond static shared memory: raw CUDA
    transposed = (sp == 1 && m > 1) || batchlanes   # output runs y[R b + k]
    twiddle = m > 1
    @assert 1 <= W <= lim.wmax && nel <= (dyn ? lim.nmax : lim.nstat) && nbuf <= max(nel, lim.nstat)
    @assert (Nx == 0 || s == 1) && (Ny == 0 || (m == 1 && (batchlanes || !transposed)))
    @assert !xreal || (Nx > 0 && padx == (1, 0))
    @assert !blue2 || (Nx > 0 && Ny > 0 && s == 1 && m == 1 && rhook == 0)
    @assert !rader || (blue2 && ragged && Nx == Ny == N + 1 && !xreal && plainx && plainy)
    # Rader (prime lines of length Nx = N + 1, see KAPlan): permutations from the cin table,
    # line l = e + E o at rbase(l) = o E Nx + e
    rpin(ii) = :(Base.unsafe_trunc(Int32, real(@inbounds cin[$ii + one(Int32)])))
    rpout(k) = :(Base.unsafe_trunc(Int32, imag(@inbounds cin[$k + one(Int32)])))
    rbase(l) = quote
      rbl = $(lane(l)); rol = rbl ÷ $(Int32(E)); rol * $(Int32(E * Nx)) + rbl - rol * $(Int32(E))
    end
    # rpack = (mode, S, n, L, ndims of the user's arrays) (fused kernels and plain one-pass kernels
    # of contiguous lines, see ka_real.jl): the NL complex lines are pairs
    # of the L real lines of length n, S apart in memory; complex line l holds real lines l and
    # l + NL as real and imaginary parts. mode :r2c and :c2r (half spectra of n ÷ 2 + 1), :dct2
    # and :dst2 (the permuted line of Makhoul's DCT-II). The loads build element e of the complex
    # line from the real input; the result stays in workgroup memory and a post loop writes the
    # real transform: r2c and DCT-II/DST-II from the pairs Z_k, Z_(n-k), c2r Re and Im of Z_m.
    # Even modes :r2ce, :c2re, :dct2e, :dst2e (real lines of even length n along dimension 1, one
    # complex line of M = n/2 per real line, NL = L): the steps of ka_pack!/ka_r2c_post!,
    # ka_c2r_pre!/ka_unpack! and ka_dct2_pre!/ka_dct2_post! in the loads and the post loop, with
    # their tables behind the pass twiddles (u_k, k = 0…M; for DCT-II w_k, then t_k).
    pk = rpack === nothing ? nothing : rpack[1]
    @assert pk === nothing || (blue2 && ragged && Nx == Ny) || (!blue2 && !ragged && Nx == Ny == 0 && s == 1 && m == 1 && E == 1)
    # complex line of local lane l (ob = 0 with batch lanes and ragged lanes; ob = line, b0 = 0 for G = 1)
    pline(l) = blue2 ? lane(l) : :(ob + b0 + $l)
    PS, Pn, PL = rpack === nothing ? (1, 1, 1) : rpack[2:4]
    Ph = Pn ÷ 2 + 1
    pev = pk in (:r2ce, :c2re, :dct2e, :dst2e)
    PM = Pn ÷ 2
    ptab(i) = :(@inbounds tw[$(Int32(offw + (1 << ebits) * TWLEV + 1)) + $i])   # offw, ebits: below
    paddr(l, j, len) = :(($l) % $(Int32(PS)) + $(Int32(PS * len)) * (($l) ÷ $(Int32(PS))) + $(Int32(PS)) * ($j) + one(Int32))
    pload(pl, e) = quote
      pe = $e; pa = $pl; pb = pa + $(Int32(NL))
      $(pk === :r2ce ? quote
          complex(@inbounds(x[$(paddr(:pa, :(Int32(2) * pe), Pn))]), @inbounds(x[$(paddr(:pa, :(Int32(2) * pe + one(Int32)), Pn))]))
        end : pk in (:dct2e, :dst2e) ? quote
          pja = Int32(2) * pe; pjb = pja + one(Int32)
          pra = pja < $(Int32(PM)) ? Int32(2) * pja : Int32(2) * ($(Int32(Pn - 1)) - pja) + one(Int32)
          prb = pjb < $(Int32(PM)) ? Int32(2) * pjb : Int32(2) * ($(Int32(Pn - 1)) - pjb) + one(Int32)
          pva = @inbounds x[$(paddr(:pa, :pra, Pn))]; pvb = @inbounds x[$(paddr(:pa, :prb, Pn))]
          $(pk === :dst2e ? :(complex(pja < $(Int32(PM)) ? pva : -pva, pjb < $(Int32(PM)) ? pvb : -pvb)) : :(complex(pva, pvb)))
        end : pk === :c2re ? quote
          # Z_e = (X_e + conj X_(M-e)) + u_e (X_e - conj X_(M-e)); Z_0 from the real parts of X_0, X_M
          if pe == zero(Int32)
            px0 = real(@inbounds x[$(paddr(:pa, :(zero(Int32)), PM + 1))]); pxM = real(@inbounds x[$(paddr(:pa, Int32(PM), PM + 1))])
            complex(px0 + pxM, px0 - pxM)
          else
            pxk = @inbounds x[$(paddr(:pa, :pe, PM + 1))]; pxm = conj(@inbounds x[$(paddr(:pa, :($(Int32(PM)) - pe), PM + 1))])
            (pxk + pxm) + ccmul($(ptab(:pe)), pxk - pxm)
          end
        end : pk === :r2c ? quote
          complex(@inbounds(x[$(paddr(:pa, :pe, Pn))]), pb < $(Int32(PL)) ? @inbounds(x[$(paddr(:pb, :pe, Pn))]) : zero($T))
        end : pk in (:dct2, :dst2) ? quote
          pj = pe < $(Int32((Pn + 1) ÷ 2)) ? Int32(2) * pe : Int32(2) * ($(Int32(Pn - 1)) - pe) + one(Int32)
          psg = $(pk === :dst2 ? :(isodd(pj) ? -one($T) : one($T)) : :(one($T)))
          complex(psg * @inbounds(x[$(paddr(:pa, :pj, Pn))]), pb < $(Int32(PL)) ? psg * @inbounds(x[$(paddr(:pb, :pj, Pn))]) : zero($T))
        end : quote
          # c2r: the Hermitian lines from the half spectra (Re X_0)
          pkk = pe < $(Int32(Ph)) ? pe : $(Int32(Pn)) - pe
          pA = @inbounds x[$(paddr(:pa, :pkk, Ph))]
          pB = pb < $(Int32(PL)) ? @inbounds(x[$(paddr(:pb, :pkk, Ph))]) : zero(Complex{$T})
          if pe == zero(Int32)
            pA = complex(real(pA)); pB = complex(real(pB))
          elseif pe >= $(Int32(Ph))
            pA = conj(pA); pB = conj(pB)
          end
          pA + complex(-imag(pB), real(pB))
        end)
    end
    # Rader with rpack: X_0 and x_0 of lane l behind the chain's buffer (nbuf = nel + 2G)
    rpre = rhook > 0 && pre; rpost = rhook > 0 && post
    dct = rhook >= 2; dst = rhook in (3, 5, 7)
    dct1 = rhook == 8
    ahook = rhook >= 4                   # element-wise load hooks (by address)
    apost = rpost && 4 <= rhook <= 7     # element-wise store hooks
    ppost = rpost && !apost              # pair post hooks (r2c, DCT-II/DST-II, DCT-I)
    # DCT-III/DST-III in a one-pass plan (lanes are whole lines): stage the real lines in workgroup
    # memory first, so that the four inputs of C_K are read from global memory once, not twice
    spre = rpre && 4 <= rhook <= 5 && R == N
    Lout = dct && !dct1 ? 2N : N + 1     # output line length of the post hook
    # the hooks read the user's input (first pass) and write the user's output (last pass): both
    # unpadded; padded intermediates in between are fine
    @assert rhook == 0 || ((E == 1 || dct) && Nx == 0 && Ny == 0 && !crossing)
    @assert !rpre || padx == (1, 0)
    @assert !rpost || pady == (1, 0)
    @assert !(ppost && E > 1 && s > 1) || E % (G ÷ 2) == 0
    @assert !rpre || s == 1
    @assert !ppost || (m == 1 && (s == 1 || (iseven(s) && iseven(G))))
    bufout = transposed || ppost || pk !== nothing   # the last stage writes to workgroup memory
    ies = Lp
    ebits = cld(8 * sizeof(Int) - leading_zeros(N - 1), TWLEV)
    offw = local_twcount(R, rs)
    I(v) = Int32(v)
    # limbs: the butterflies and twiddle products of a double-word T on its limbs F (see
    # Kernels.Limbs); values enter the arithmetic through tolimbs and leave it, normalized, through
    # fromlimbs when they are stored
    LF = limbs ? FFTL.double_word(T) : nothing
    tol(ex) = limbs ? :(tolimbs($LF, $ex)) : ex
    froml(ex) = limbs ? :(fromlimbs($T, $ex)) : ex
    function twid(t)
      f = [tol(:(@inbounds tw[$(I(offw + 1 + (i << ebits))) + ((t >> $(I(i * ebits))) & $(I((1 << ebits) - 1)))])) for i in 0:TWLEV-1]
      :(t = $t; v = $(froml(:(ccmul($(tol(:v)), $(foldl((a, b) -> :(ccmul($a, $b)), f)))))))
    end
    lb(i) = :(buf[$i + one(Int32)])
    # c2r: element ii of the input Z of line `line`, from the half spectrum X (N + 1 per line)
    rload(line, ii) = quote
      rxl = $line * $(I(N + 1)); rii = $ii
      rxa = @inbounds x[rxl + rii + one(Int32)]; rxb = @inbounds x[rxl + $(I(N)) - rii + one(Int32)]
      rii == zero(Int32) ? complex(real(rxa) + real(rxb), real(rxa) - real(rxb)) :
        (rxa + conj(rxb)) + ccmul(@inbounds(cin[rii + one(Int32)]), rxa - conj(rxb))
    end
    # DCT-II/DST-II: element ii of z of line `line` from the real line (length 2N)
    dload(line, ii) = dloadb(:($line * $(I(2N))), ii)
    # the same from the offset `base` of the line, elements E apart
    dloadb(base, ii) = quote
      dxl = $base; dja = Int32(2) * $ii; djb = dja + one(Int32)
      dra = dja < $(I(N)) ? Int32(2) * dja : Int32(2) * ($(I(2N - 1)) - dja) + one(Int32)
      drb = djb < $(I(N)) ? Int32(2) * djb : Int32(2) * ($(I(2N - 1)) - djb) + one(Int32)
      dva = @inbounds x[dxl + $(I(E)) * dra + one(Int32)]; dvb = @inbounds x[dxl + $(I(E)) * drb + one(Int32)]
      $(dst ? :(complex(dja < $(I(N)) ? dva : -dva, djb < $(I(N)) ? dvb : -dvb)) : :(complex(dva, dvb)))
    end
    xload(line, ii) = dct ? dload(line, ii) : rload(line, ii)
    # DCT-II/DST-II output index j of the line (reversed for DST-II)
    didx(j) = dst ? :($(I(2N - 1)) - $j) : j
    # r2c, s > 1: lane q of local lane l (front lanes l < G/2, then their mirrors)
    rlane(l) = :($l < $(I(G ÷ 2)) ? b0 ÷ Int32(2) + $l :
                 b0 == zero(Int32) && $l == $(I(G ÷ 2)) ? $(I(s ÷ 2)) : $(I(s + G ÷ 2)) - b0 ÷ Int32(2) - $l)
    # E > 1: workgroup g = b0/G of its batch item has columns eb H … eb H + H - 1 at q = qf and
    # at s - qf (s/2 for qf = 0), g = qf (E/H) + eb; lane in memory e + E q
    HE = max(1, G ÷ 2); EB = max(1, E ÷ HE)
    rlaneE(l) = quote
      dg = b0 ÷ $(I(G)); dqf = dg ÷ $(I(EB)); deb = dg - dqf * $(I(EB))
      $l < $(I(HE)) ? deb * $(I(HE)) + $l + $(I(E)) * dqf :
        deb * $(I(HE)) + $l - $(I(HE)) + $(I(E)) * (dqf == zero(Int32) ? $(I(s ÷ 2)) : $(I(s)) - dqf)
    end
    # r2c: X_K and X_(N-K) (line offset ryl) from zk = Z_K and zm = Z_(N-K)
    rpair(K, zk, zm) = dct1 ? ipair(K, zk, zm) : dct ? dpair(K, zk, zm) : quote
      rK = $K; rzk = $zk; rzm = conj($zm)
      rh = (rzk + rzm) * $(T(0.5)); rd = ccmul(@inbounds(cout[rK + one(Int32)]), rzk - rzm)
      @inbounds y[ryl + rK + one(Int32)] = rh + rd
      @inbounds y[ryl + $(I(N)) - rK + one(Int32)] = conj(rh - rd)
    end
    rzero(zk) = dct1 ? izero(zk) : dct ? dzero(zk) : quote
      rz0 = $zk
      @inbounds y[ryl + one(Int32)] = complex(real(rz0) + imag(rz0), zero($T))
      @inbounds y[ryl + $(I(N + 1))] = complex(real(rz0) - imag(rz0), zero($T))
    end
    # DCT-II/DST-II: R_K and R_(N-K) as X_K, X_(N-K) above, then four real outputs (two when
    # K = N - K, written twice with the same values)
    dpair(K, zk, zm) = quote
      rK = $K; rzk = $zk; rzm = conj($zm)
      rh = (rzk + rzm) * $(T(0.5)); rd = ccmul(@inbounds(cout[rK + one(Int32)]), rzk - rzm)
      du = ccmul(@inbounds(cin[rK + one(Int32)]), rh + rd)
      dv = ccmul(@inbounds(cin[$(I(N)) - rK + one(Int32)]), conj(rh - rd))
      @inbounds y[ryl + $(I(E)) * $(didx(:rK)) + one(Int32)] = 2real(du)
      @inbounds y[ryl + $(I(E)) * $(didx(:($(I(2N)) - rK))) + one(Int32)] = -2imag(du)
      @inbounds y[ryl + $(I(E)) * $(didx(:($(I(N)) - rK))) + one(Int32)] = 2real(dv)
      @inbounds y[ryl + $(I(E)) * $(didx(:($(I(N)) + rK))) + one(Int32)] = -2imag(dv)
    end
    # DCT-I: real parts of X_K and X_(N-K) (real lines of N + 1, elements E apart)
    ipair(K, zk, zm) = quote
      rK = $K; rzk = $zk; rzm = conj($zm)
      rh = (rzk + rzm) * $(T(0.5)); rd = ccmul(@inbounds(cout[rK + one(Int32)]), rzk - rzm)
      @inbounds y[ryl + $(I(E)) * rK + one(Int32)] = real(rh + rd)
      @inbounds y[ryl + $(I(E)) * ($(I(N)) - rK) + one(Int32)] = real(rh - rd)
    end
    izero(zk) = quote
      rz0 = $zk
      @inbounds y[ryl + one(Int32)] = real(rz0) + imag(rz0)
      @inbounds y[ryl + $(I(E * N)) + one(Int32)] = real(rz0) - imag(rz0)
    end
    dzero(zk) = quote
      rz0 = $zk
      @inbounds y[ryl + $(I(E)) * $(didx(:(zero(Int32)))) + one(Int32)] = 2 * (real(rz0) + imag(rz0))
      @inbounds y[ryl + $(I(E)) * $(didx(I(N))) + one(Int32)] = 2 * real(@inbounds cin[$(I(N + 1))]) * (real(rz0) - imag(rz0))
    end
    # hooks 4–7: complex element at logical address A (lines of N, E apart) → line offset of the
    # real arrays (lines of 2N) and element K
    asplit(A) = quote
      ao = $A ÷ $(I(E * N)); arem = $A - ao * $(I(E * N)); aK = arem ÷ $(I(E)); ae = arem - aK * $(I(E))
      abase = ao * $(I(E * 2N)) + ae
    end
    ayv(j) = quote   # real input element j (reversed for DST-III), zero at 2N
      ayj = $j
      ayj >= $(I(2N)) ? zero($T) : @inbounds x[abase + $(I(E)) * $(dst ? :($(I(2N - 1)) - ayj) : :ayj) + one(Int32)]
    end
    aload(A) = dct1 ? quote
      ao = $A ÷ $(I(E * N)); arem = $A - ao * $(I(E * N)); aK = arem ÷ $(I(E)); ae = arem - aK * $(I(E))
      abase = ao * $(I(E * (N + 1))) + ae
      ai = Int32(2) * aK; aj = ai + one(Int32)
      ai = ai <= $(I(N)) ? ai : $(I(2N)) - ai; aj = aj <= $(I(N)) ? aj : $(I(2N)) - aj
      complex(@inbounds(x[abase + $(I(E)) * ai + one(Int32)]), @inbounds(x[abase + $(I(E)) * aj + one(Int32)]))
    end : rhook <= 5 ? quote
      $(asplit(A))
      ccmul(@inbounds(cin[aK + one(Int32)]), complex($(ayv(:aK)), -$(ayv(:($(I(2N)) - aK))))) +
        ccmul(@inbounds(cout[aK + one(Int32)]), complex($(ayv(:($(I(N)) - aK))), $(ayv(:($(I(N)) + aK)))))
    end : quote
      $(asplit(A))
      axe = @inbounds x[abase + $(I(E)) * (Int32(2) * aK) + one(Int32)]
      axo = @inbounds x[abase + $(I(E)) * ($(I(2N - 1)) - Int32(2) * aK) + one(Int32)]
      ccmul(complex(axe, $(dst ? :axo : :(-axo))), $(raw ? :(cispi($T(aK) / $T($(2N)))) : :(@inbounds cin[aK + one(Int32)])))
    end
    # staged DCT-III/DST-III: element K of lane l is C_K from the lane's real line y, held as
    # buf[l + G k] = y_2k + i y_2k+1 (y reversed for DST-III, y_2N = 0)
    sy(l, j) = quote
      syj = $j
      syj >= $(I(2N)) ? zero($T) : begin
        syr = $(dst ? :($(I(2N - 1)) - syj) : :syj)
        syv = $(lb(:($l + $(I(G)) * (syr >> one(Int32)))))
        iseven(syr) ? real(syv) : imag(syv)
      end
    end
    sload(l, K) = quote
      sK = $K; sl = $l
      ccmul(@inbounds(cin[sK + one(Int32)]), complex($(sy(:sl, :sK)), -$(sy(:sl, :($(I(2N)) - sK))))) +
        ccmul(@inbounds(cout[sK + one(Int32)]), complex($(sy(:sl, :($(I(N)) - sK))), $(sy(:sl, :($(I(N)) + sK)))))
    end
    # DCT-III/DST-III: r_q to x_j, j = 2q (q < N) or 2(2N-1-q)+1
    rput(q, val) = quote
      aq = $q; ar = $val
      aj = aq < $(I(N)) ? Int32(2) * aq : Int32(2) * ($(I(2N - 1)) - aq) + one(Int32)
      @inbounds y[abase + $(I(E)) * aj + one(Int32)] = $(dst ? :(isodd(aj) ? -ar : ar) : :ar)
    end
    aout(j) = dst && rhook >= 6 ? :($(I(2N - 1)) - $j) : j
    astore(A, v) = rhook <= 5 ? quote
      $(asplit(A)); av = $v
      $(rput(:(Int32(2) * aK), :(real(av))))
      $(rput(:(Int32(2) * aK + one(Int32)), :(imag(av))))
    end : quote
      $(asplit(A)); aw = ccmul($(raw ? :(cispi(($T(4) * $T(aK) + one($T)) / $T($(8N)))) : :(@inbounds(cout[aK + one(Int32)]))), $v)
      @inbounds y[abase + $(I(E)) * $(aout(:(Int32(2) * aK))) + one(Int32)] = 2real(aw)
      @inbounds y[abase + $(I(E)) * $(aout(:($(I(2N - 1)) - Int32(2) * aK))) + one(Int32)] = 2imag(aw)
    end
    # final store of v at logical address A (through the element-wise post hook if any)
    ystore(A) = apost ? astore(A, :v) : :(@inbounds y[padmap($A, $(PY[1]), $(PY[2])) + one(Int32)] = v)
    # lane-major output: y[ybase + l + sp k], twiddle exponent k p s with p = b0 ÷ sp
    lanemajor_store(l, k) = Ny == 0 && crossing ? quote
      bl = b0 + $l; pl = bl ÷ $(I(sp)); ql = bl - pl * $(I(sp))
      $(twiddle ? twid(:($k * pl * $(I(s)))) : :(v = $(froml(:v))))
      $(ystore(:(obase + ql + $(I(sp)) * ($(I(R)) * pl + $k))))
    end : Ny == 0 && ragged ? quote
      bl = $(lane(l)); ol = bl ÷ $(I(E)); el = bl - ol * $(I(E))
      v = $(froml(:v))
      @inbounds y[$(yr(:(ol * $(I(E * N)) + el + $(I(E)) * $k))) + one(Int32)] = v
    end : Ny == 0 ? quote
      $(twiddle ? twid(:($k * pss)) : nothing)
      $(twiddle ? nothing : :(v = $(froml(:v))))
      $(ystore(:(ybase + $l + $(I(sp)) * $k)))
    end : rader ? quote
      v = $(froml(:v))
      rb = $(rbase(l))
      @inbounds y[$(yr(:(rb + $(I(E)) * $(rpout(k))))) + one(Int32)] = v + x[$(xr(:rb)) + one(Int32)]
    end : ragged ? quote
      # line bl = e + E o: element k of line o
      v = $(froml(:v))
      bl = $(lane(l)); ol = bl ÷ $(I(E)); el = bl - ol * $(I(E))
      if $k < $(I(Ny))
        @inbounds y[$(yr(:(ol * $(I(E * Ny)) + el + $(I(E)) * $k))) + one(Int32)] = ccmul(v, $(blue2 ? :cin : :cout)[$k + one(Int32)])
      end
    end : quote
      # m = 1: lane b0 + l = e + E q, element q + s k along the dimension
      v = $(froml(:v))
      bl = b0 + $l; ql = bl ÷ $(I(E)); el = bl - ql * $(I(E)); ii = ql + $(I(s)) * $k
      if ii < $(I(Ny))
        @inbounds y[padmap(yob + el + $(I(E)) * ii, $(PY[1]), $(PY[2])) + one(Int32)] = ccmul(v, $(blue2 ? :cin : :cout)[ii + one(Int32)])
      end
    end
    # Bluestein input element ii at line offset `base`, element stride `str`
    bload(base, str, ii) = xreal ? quote
      bxa = Int32(2) * $ii; bxb = bxa + one(Int32)
      bxa = bxa <= $(I(Nx)) ? bxa : $(I(2Nx)) - bxa; bxb = bxb <= $(I(Nx)) ? bxb : $(I(2Nx)) - bxb
      complex(@inbounds(x[$base + $str * bxa + one(Int32)]), @inbounds(x[$base + $str * bxb + one(Int32)]))
    end : :(@inbounds x[padmap($base + $str * $ii, $(PX[1]), $(PX[2])) + one(Int32)])
    body = Any[]
    if spre
      # lane l, real pair k at logical complex address xbase + l R + k (batch lanes) or
      # xbase + l + Lp k; neighbouring threads take neighbouring addresses
      for i in 0:cld(nel, W)-1
        push!(body, quote
          idx = tid + $(I(W * i))
          if idx < $(I(nel))
            $(E == 1 ? :((k, l) = (idx % $(I(R)), idx ÷ $(I(R)))) : :((l, k) = (idx % $(I(G)), idx ÷ $(I(G)))))
            $(asplit(batchlanes ? :(xbase + l * $(I(R)) + k) : :(xbase + l + $(I(ies)) * k)))
            @inbounds $(lb(:(l + $(I(G)) * k))) = complex(x[abase + $(I(E)) * (Int32(2) * k) + one(Int32)],
                                                         x[abase + $(I(E)) * (Int32(2) * k + one(Int32)) + one(Int32)])
          end
        end)
      end
      push!(body, :(@synchronize))
    elseif batchlanes && pk !== nothing
      # packed real lines (see rpack): a loop in the kernel, the gathers are long
      push!(body, quote
        idx = tid
        while idx < $(I(nel))
          j = idx % $(I(R)); l = idx ÷ $(I(R))
          $(!blue2 ? :($(lb(:(l + $(I(G)) * j))) = $(pload(pline(:l), :j))) :
            rader ? :($(lb(:(l + $(I(G)) * j))) = $(pload(lane(:l), rpin(:j)))) :
            :($(lb(:(l + $(I(G)) * j))) = j < $(I(Nx)) ? ccmul($(pload(lane(:l), :j)), @inbounds(cin[j + one(Int32)])) : zero(VT)))
          idx += $(I(W))
        end
      end)
      push!(body, :(@synchronize))
    elseif batchlanes
      # G transforms stored one after another: contiguous load, element j of lane l to l + G j
      for i in 0:cld(nel, W)-1
        push!(body, quote
          idx = tid + $(I(W * i))
          if idx < $(I(nel))
            j = idx % $(I(R)); l = idx ÷ $(I(R))
            $(rpre && ahook ? :($(lb(:(l + $(I(G)) * j))) = $(aload(:(xbase + idx)))) :
              rpre ? :($(lb(:(l + $(I(G)) * j))) = $(xload(:(b0 + l), :j))) :
              Nx == 0 ? :(@inbounds $(lb(:(l + $(I(G)) * j))) = x[padmap(xbase + idx, $(PX[1]), $(PX[2])) + one(Int32)]) :
              rader ? :(@inbounds $(lb(:(l + $(I(G)) * j))) = x[$(xr(:($(rbase(:l)) + $(rpin(:j))))) + one(Int32)]) :
              :(@inbounds $(lb(:(l + $(I(G)) * j))) = j < $(I(Nx)) ? ccmul($(bload(:($(lane(:l)) * $(I(xreal ? Nx + 1 : Nx))), I(1), :j)), cin[j + one(Int32)]) : zero(VT)))
          end
        end)
      end
      push!(body, :(@synchronize))
    end
    for (ci, σc) in enumerate(blue2 ? (-1, 1) : (σ,))
    L = R; st = G; off = 0
    for (si, r) in enumerate(rs)
      mm = L ÷ r
      clast = si == length(rs)                       # last stage of this chain
      first = si == 1 && ci == 1; last = clast && (!blue2 || ci == 2)
      bfirst = blue2 && ci == 2 && si == 1           # backward chain: loads times b̂
      fload = first && !batchlanes && !spre
      nb = nel ÷ r                       # butterflies of this stage
      cnt = cld(nb, W)
      # the last round may run past nb: compute a clamped butterfly, skip its stores
      guard(c, ex) = W * (c + 1) > nb ? :(if tid + $(I(W * c)) < $(I(nb)); $ex; end) : ex
      stmts, a, X = intables(() -> FFTL.codelet(r, σc, native(T) ? Float64 : BigFloat), T)
      sl = limbs && (r <= LIMB_MAX_RADIX || length(rs) == 1)   # this stage on the limbs
      stol(ex) = sl ? tol(ex) : ex
      sfroml(ex) = sl ? froml(ex) : ex
      stmts = sl ? [limbs_code(e, LF) for e in stmts] : [retype(e, T) for e in stmts]
      for c in 0:cnt-1
        pc = Symbol("p_", c); qc = Symbol("q_", c)
        gc = W * (c + 1) > nb ? :(min(tid + $(I(W * c)), $(I(nb - 1)))) : :(tid + $(I(W * c)))
        push!(body, :(g = $gc), :($pc = g ÷ $(I(st))), :($qc = g - $pc * $(I(st))))
        for j in 1:r
          # first local stage: st = G, so local index q + G (p + j mm) is lane q, element p + j mm
          src = bfirst && rader && j == 1 ? quote
                  # X_0 = x_0 + A_0, from element 0 of the forward chain's result
                  ra = $(lb(:($qc + $(I(st)) * $pc)))
                  if $pc == zero(Int32)
                    $(pk === nothing ? quote
                        rb = $(rbase(qc))
                        @inbounds y[$(yr(:rb)) + one(Int32)] = ra + x[$(xr(:rb)) + one(Int32)]
                      end : quote
                        px0 = $(pload(lane(qc), :(zero(Int32))))
                        $(lb(:($qc + $(I(G * R))))) = ra + px0
                        $(lb(:($qc + $(I(G * R + G))))) = px0
                      end)
                  end
                  ccmul(ra, cout[$pc + one(Int32)])
                end :
                bfirst ? :(ccmul($(lb(:($qc + $(I(st)) * ($pc + $(I((j - 1) * mm)))))), cout[$pc + $(I((j - 1) * mm + 1))])) :
                first && spre ? sload(qc, :($pc + $(I((j - 1) * mm)))) :
                !fload ? lb(:($qc + $(I(st)) * ($pc + $(I((j - 1) * mm))))) :
                rpre && ahook ? aload(:(xbase + $qc + $(I(ies)) * ($pc + $(I((j - 1) * mm))))) :
                rpre && E > 1 ? quote   # lane b0 + q = e + E p: column e, element p + m t
                  dgl = b0 + $qc; dgt = $pc + $(I((j - 1) * mm)); dgp = dgl ÷ $(I(E))
                  $(dloadb(:(ob * $(I(E * 2N)) + dgl - dgp * $(I(E))), :(dgp + $(I(m)) * dgt)))
                end :
                rpre ? xload(:ob, :(b0 + $qc + $(I(ies)) * ($pc + $(I((j - 1) * mm))))) :
                ppost && s > 1 && E > 1 ? :(x[padmap(obase + $(rlaneE(qc)) + $(I(ies)) * ($pc + $(I((j - 1) * mm))), $(PX[1]), $(PX[2])) + one(Int32)]) :
                ppost && s > 1 ? :(x[padmap(obase + $(rlane(qc)) + $(I(ies)) * ($pc + $(I((j - 1) * mm))), $(PX[1]), $(PX[2])) + one(Int32)]) :
                pk !== nothing && Nx == 0 ? pload(pline(qc), :($pc + $(I((j - 1) * mm)))) :
                Nx == 0 && ragged ? quote
                  bl = $(lane(qc)); ol = bl ÷ $(I(E)); el = bl - ol * $(I(E))
                  x[$(xr(:(ol * $(I(E * N)) + el + $(I(E)) * ($pc + $(I((j - 1) * mm)))))) + one(Int32)]
                end :
                Nx == 0 ? :(x[padmap(xbase + $qc + $(I(ies)) * ($pc + $(I((j - 1) * mm))), $(PX[1]), $(PX[2])) + one(Int32)]) :
                pk !== nothing && rader ? pload(lane(qc), rpin(:($pc + $(I((j - 1) * mm))))) :
                pk !== nothing ? quote
                  pii = $pc + $(I((j - 1) * mm))
                  pii < $(I(Nx)) ? ccmul($(pload(lane(qc), :pii)), @inbounds(cin[pii + one(Int32)])) : zero(VT)
                end :
                rader ? :(x[$(xr(:($(rbase(qc)) + $(I(E)) * $(rpin(:($pc + $(I((j - 1) * mm)))))))) + one(Int32)]) :
                ragged ? quote   # line bl = e + E o, element ii
                  bl = $(lane(qc)); ol = bl ÷ $(I(E)); el = bl - ol * $(I(E))
                  ii = $pc + $(I((j - 1) * mm))
                  $(Nx >= N ? :(ccmul($(bload(:(ol * $(I(E * (xreal ? Nx + 1 : Nx))) + el), I(E), :ii)), cin[ii + one(Int32)])) :
                    :(ii < $(I(Nx)) ? ccmul($(bload(:(ol * $(I(E * (xreal ? Nx + 1 : Nx))) + el), I(E), :ii)), cin[ii + one(Int32)]) : zero(VT)))
                end :
                quote   # s = 1: lane b0 + q = e + E p, element p + m jR along the dimension
                  bl = b0 + $qc
                  pl = bl ÷ $(I(E)); el = bl - pl * $(I(E))
                  ii = pl + $(I(m)) * ($pc + $(I((j - 1) * mm)))
                  $(Nx >= N ? :(ccmul($(bload(:(xob + el), I(E), :ii)), cin[ii + one(Int32)])) :
                    :(ii < $(I(Nx)) ? ccmul($(bload(:(xob + el), I(E), :ii)), cin[ii + one(Int32)]) : zero(VT)))
                end
          push!(body, :($(rename(a[j], c)) = $(stol(:(@inbounds $src)))))
        end
        append!(body, [rename(e, c) for e in stmts])
      end
      fload || push!(body, :(@synchronize))
      for c in 0:cnt-1
        pc = Symbol("p_", c); qc = Symbol("q_", c)
        push!(body, :(o = $qc + $(I(st * r)) * $pc))
        stores = Any[]
        for k in 0:r-1
          v = rename(X[k+1], c)
          if last && !bufout
            # mm = 1: local index q + k st = l + G kel
            push!(stores, quote
              v = $v
              l = $qc % $(I(G)); kel = $qc ÷ $(I(G)) + $(I(k * (R ÷ r)))
              $(lanemajor_store(:l, :kel))
            end)
          else
            twv = stol(:(@inbounds tw[$(I(off + 1)) + $(I(r - 1)) * $pc + $(I(k - 1))]))
            val = sfroml((clast || k == 0) ? v : :(ccmul($v, $(ci == 2 ? :(conj($twv)) : twv))))
            push!(stores, :(@inbounds $(lb(:(o + $(I(k * st))))) = $val))
          end
        end
        push!(body, guard(c, Expr(:block, stores...)))
      end
      last && !bufout || push!(body, :(@synchronize))
      off += (r - 1) * mm
      L = mm; st *= r
    end
    end
    if pk !== nothing
      # element m of complex line l: l + G m times the chirp (Bluestein); Rader: chain index k at l + G k holds
      # X_(g^-k) - x_0, k from the inverse table in cin[R + m]; X_0 and x_0 behind the chain
      zat(l, mexp) = !blue2 ? lb(:($l + $(I(G)) * $mexp)) : rader ? quote
          zmi = $mexp
          zmi == zero(Int32) ? $(lb(:($l + $(I(G * R))))) :
            $(lb(:($l + $(I(G)) * Base.unsafe_trunc(Int32, real(@inbounds cin[$(I(R)) + zmi]))))) + $(lb(:($l + $(I(G * R + G)))))
        end : :(ccmul($(lb(:($l + $(I(G)) * $mexp))), @inbounds(cin[$mexp + one(Int32)])))   # Bluestein: times the chirp
      K = pk === :r2c ? Ph : pk === :r2ce ? PM ÷ 2 + 1 : pk === :c2re ? PM : pev ? PM + 1 : Pn
      cnt = G * K
      # a loop in the kernel, not unrolled: long lines (1009) would repeat the body 13 times
      begin
        push!(body, quote
          idx = tid
          while idx < $(I(cnt))
            # neighbouring threads: neighbouring elements of a line (S = 1) or neighbouring lines
            $(PS == 1 ? :((k, l) = (idx % $(I(K)), idx ÷ $(I(K)))) : :((l, k) = (idx % $(I(G)), idx ÷ $(I(G)))))
            pa = $(blue2 ? :(b0 + l) : pline(:l)); pb = pa + $(I(NL))
            # only the lane's own pair: with src === dst (r2r dimensions after the first) a
            # repeated last line must not be stored twice
            pa < $(I(NL)) && $(pk === :r2ce ? quote
                # X_k = h + d, X_(M-k) = conj(h - d), h = (Z_k + conj Z_(M-k))/2, d = u_k (Z_k - conj Z_(M-k))
                if k == zero(Int32)
                  z0 = $(zat(:l, :(zero(Int32))))
                  @inbounds y[$(paddr(:pa, :(zero(Int32)), PM + 1))] = complex(real(z0) + imag(z0), zero($T))
                  @inbounds y[$(paddr(:pa, I(PM), PM + 1))] = complex(real(z0) - imag(z0), zero($T))
                else
                  zk = $(zat(:l, :k)); zm = conj($(zat(:l, :($(I(PM)) - k))))
                  ph = (zk + zm) * $(T(0.5)); pd = ccmul($(ptab(:k)), zk - zm)
                  @inbounds y[$(paddr(:pa, :k, PM + 1))] = ph + pd
                  @inbounds y[$(paddr(:pa, :($(I(PM)) - k), PM + 1))] = conj(ph - pd)
                end
              end : pk === :c2re ? quote
                zv = $(zat(:l, :k))
                @inbounds y[$(paddr(:pa, :(Int32(2) * k), Pn))] = real(zv)
                @inbounds y[$(paddr(:pa, :(Int32(2) * k + one(Int32)), Pn))] = imag(zv)
              end : pev ? quote
                # u = t_k ((C_k + conj C_(M-k))/2 - i/2 w_k (C_k - conj C_(M-k))), C_M = C_0
                c1 = $(zat(:l, :(k == $(I(PM)) ? zero(Int32) : k)))
                c2 = conj($(zat(:l, :(k == zero(Int32) ? zero(Int32) : $(I(PM)) - k))))
                pu = ccmul($(ptab(:(k + $(I(PM + 1))))), (c1 + c2) * $(T(0.5)) + ccmul(complex(zero($T), $(T(-0.5))), ccmul($(ptab(:k)), c1 - c2)))
                ka = $(pk === :dst2e ? :($(I(Pn - 1)) - k) : :k)
                @inbounds y[$(paddr(:pa, :ka, Pn))] = 2real(pu)
                if zero(Int32) < k < $(I(PM))
                  kb = $(pk === :dst2e ? :(k - one(Int32)) : :($(I(Pn)) - k))
                  @inbounds y[$(paddr(:pa, :kb, Pn))] = -2imag(pu)
                end
              end : pk === :c2r ? quote
                zv = $(zat(:l, :k))
                @inbounds y[$(paddr(:pa, :k, Pn))] = real(zv)
                pb < $(I(PL)) && @inbounds(y[$(paddr(:pb, :k, Pn))] = imag(zv))
              end : quote
                zk = $(zat(:l, :k))
                zm = conj($(zat(:l, :(k == zero(Int32) ? zero(Int32) : $(I(Pn)) - k))))
                $(pk === :r2c ? quote
                    @inbounds y[$(paddr(:pa, :k, Ph))] = (zk + zm) * $(T(0.5))
                    pb < $(I(PL)) && @inbounds(y[$(paddr(:pb, :k, Ph))] = complex(imag(zk) - imag(zm), real(zm) - real(zk)) * $(T(0.5)))
                  end : quote
                    pw = @inbounds tw[$(I(offw + (1 << ebits) * TWLEV + 1)) + k]   # exp(-iπk/(2n)), behind the pass twiddles
                    kk = $(pk === :dst2 ? :($(I(Pn - 1)) - k) : :k)
                    @inbounds y[$(paddr(:pa, :kk, Pn))] = real(pw * (zk + zm))
                    pb < $(I(PL)) && @inbounds(y[$(paddr(:pb, :kk, Pn))] = imag(pw * (zk - zm)))
                  end)
              end)
            idx += $(I(W))
          end
        end)
      end
    elseif ppost
      # element k of local lane l is at l + G k in workgroup memory
      H = G ÷ 2
      cnt = s == 1 ? G * (R ÷ 2 + 1) : H * R
      for i in 0:cld(cnt, W)-1
        push!(body, quote
          idx = tid + $(I(W * i))
          if idx < $(I(cnt))
            $(s == 1 ? quote
              # lanes are whole lines: pairs k, R - k of a lane (along a strided dimension the
              # neighbouring threads take neighbouring columns, so that their stores coalesce)
              $(E == 1 ? :((k, l) = (idx % $(I(R ÷ 2 + 1)), idx ÷ $(I(R ÷ 2 + 1)))) :
                         :((l, k) = (idx % $(I(G)), idx ÷ $(I(G)))))
              ryl = $(E == 1 ? :((ob + b0 + l) * $(I(Lout))) : :(ob * $(I(E * Lout)) + b0 + l))
              if k == zero(Int32)
                $(rzero(lb(:l)))
              else
                $(rpair(:k, lb(:(l + $(I(G)) * k)), lb(:(l + $(I(G)) * ($(I(R)) - k)))))
              end
            end : E > 1 ? quote
              # front column l (q = qf) element k pairs with lane H + l (q = s - qf) element R - 1 - k
              l = idx % $(I(H)); k = idx ÷ $(I(H))
              dg = b0 ÷ $(I(G)); dqf = dg ÷ $(I(EB)); deb = dg - dqf * $(I(EB))
              ryl = ob * $(I(E * Lout)) + deb * $(I(H)) + l
              if dqf == zero(Int32)
                if k == zero(Int32)
                  $(rzero(lb(:l)))
                elseif k <= $(I(R ÷ 2))
                  $(rpair(:($(I(s)) * k), lb(:(l + $(I(G)) * k)), lb(:(l + $(I(G)) * ($(I(R)) - k)))))
                end
                if k < $(I(cld(R, 2)))
                  $(rpair(:($(I(s ÷ 2)) + $(I(s)) * k), lb(:($(I(H)) + l + $(I(G)) * k)), lb(:($(I(H)) + l + $(I(G)) * ($(I(R - 1)) - k)))))
                end
              else
                $(rpair(:(dqf + $(I(s)) * k), lb(:(l + $(I(G)) * k)), lb(:($(I(H)) + l + $(I(G)) * ($(I(R - 1)) - k)))))
              end
            end : quote
              # front lane l (q = b0/2 + l) element k pairs with lane H + l element R - 1 - k
              l = idx % $(I(H)); k = idx ÷ $(I(H))
              ryl = ob * $(I(Lout))
              if b0 == zero(Int32) && l == zero(Int32)
                # q = 0: elements k, R - k; q = s/2: elements k, R - 1 - k
                if k == zero(Int32)
                  $(rzero(lb(:(zero(Int32)))))
                elseif k <= $(I(R ÷ 2))
                  $(rpair(:($(I(s)) * k), lb(:($(I(G)) * k)), lb(:($(I(G)) * ($(I(R)) - k)))))
                end
                if k < $(I(cld(R, 2)))
                  $(rpair(:($(I(s ÷ 2)) + $(I(s)) * k), lb(:($(I(H)) + $(I(G)) * k)), lb(:($(I(H)) + $(I(G)) * ($(I(R - 1)) - k)))))
                end
              else
                $(rpair(:(b0 ÷ Int32(2) + l + $(I(s)) * k), lb(:(l + $(I(G)) * k)), lb(:($(I(H)) + l + $(I(G)) * ($(I(R - 1)) - k)))))
              end
            end)
          end
        end)
      end
    elseif transposed
      for i in 0:cld(nel, W)-1
        push!(body, quote
          idx = tid + $(I(W * i))
          if idx < $(I(nel))
            k = idx % $(I(R)); l = idx ÷ $(I(R))
            v = @inbounds $(lb(:(l + $(I(G)) * k)))
            $(twiddle ? twid(:((b0 + l) * k)) : nothing)
            $(rader ? :(rb = $(rbase(:l)); @inbounds y[$(yr(:(rb + $(rpout(:k))))) + one(Int32)] = v + x[$(xr(:rb)) + one(Int32)]) :
              Ny == 0 ? ystore(:(obase + $(I(R)) * (b0 + l) + k)) :
              :(if k < $(I(Ny)); @inbounds y[padmap($(lane(:l)) * $(I(Ny)) + k, $(PY[1]), $(PY[2])) + one(Int32)] = ccmul(v, $(blue2 ? :cin : :cout)[k + one(Int32)]); end))
          end
        end)
      end
    end
    gpb = batchlanes ? 1 : Lp ÷ G        # workgroups per batch item
    ngroups = ragged ? cld(NL, G) : batchlanes ? B ÷ G : B * gpb
    name = Symbol(crossing ? "ka_passx_" : "ka_pass_", R, "_", join(rs, "x"), "_G", G, "_s", s, "_N", N, "_E", E, "_B", B, "_",
                  σ < 0 ? "f" : "b", "_", T, limbs ? "_limbs" : "", "_x", Nx, "_y", Ny, padx isa Tuple ? (padx[2] > 0 ? "_px$(padx[1])x$(padx[2])" : "") : "_lx$(string(hash(padx), base = 36))",
                  pady isa Tuple ? (pady[2] > 0 ? "_py$(pady[1])x$(pady[2])" : "") : "_ly$(string(hash(pady), base = 36))",
                  dyn ? "_dyn" : "", rhook == 0 ? "" : string("_h", rhook, rpre ? "p" : "", rpost ? "q" : ""), xreal ? "_xr" : "", blue2 ? "_b2" : "", ragged ? "_rg" : "", rader ? "_rd" : "", pk === nothing ? "" : "_$(pk)S$(PS)L$(PL)")
    idxpre = quote
      ob = $(batchlanes || ragged ? :(zero(Int32)) : :(grp ÷ $(I(gpb))))
      b0 = (grp - ob * $(I(gpb))) * $(I(G))
      obase = ob * $(I(E * N))
      xbase = $(batchlanes ? :(b0 * $(I(N))) : :(obase + b0))
      p0 = b0 ÷ $(I(sp))
      ybase = obase + b0 - p0 * $(I(sp)) + $(I(sp * R)) * p0
      pss = p0 * $(I(s))
      xob = ob * $(I(E * (xreal ? Nx + 1 : Nx)))
      yob = ob * $(I(E * Ny))
      VT = Complex{$T}
    end
    if dyn || raw
      cuda_support!()
      ex = quote
        function $(Symbol(name, raw && !dyn ? "_raw" : ""))(y, x, tw, cin, cout)
          tid = CUDA.threadIdx().x % Int32 - Int32(1)
          grp = CUDA.blockIdx().x % Int32 - Int32(1)
          assume(Int32(0) <= tid < $(Int32(W))); assume(Int32(0) <= grp < $(Int32(ngroups)))
          $(dyn ? nothing : :((x, tw, cin, cout) = map(Base.Experimental.Const, (x, tw, cin, cout))))
          $(idxpre.args...)
          buf = $(dyn ? :(CUDA.CuDynamicSharedArray(Complex{$T}, ($nbuf,))) : :(CUDA.CuStaticSharedArray(Complex{$T}, ($nbuf,))))
          $((unsync(e) for e in body)...)
          return nothing
        end
      end
    else
      ex = quote
        @kernel function $name(y, @Const(x), @Const(tw), @Const(cin), @Const(cout))
          tid = (@index(Local, Linear) - 1) % Int32
          grp = (@index(Group, Linear) - 1) % Int32
          $(idxpre.args...)
          buf = @localmem Complex{$T} ($nbuf,)
          $(body...)
        end
      end
    end
    Core.eval(Kernels, ex)
    # the kernel exists from the next world age on
    (Base.invokelatest(getfield, Kernels, Symbol(name, raw && !dyn ? "_raw" : "")), W, ngroups,
     dyn ? nel * sizeof(Complex{T}) : 0)
  end
end

# local chain twiddles (stage i: w_L^(k p) at off_i + (r-1) p + k), then the factor tables of W_N
function pass_twiddles(T, R, σ, N, balanced = false, rmax = 16)
  t = Complex{T}[]; L = R
  for r in local_radices(R, balanced, rmax)
    mm = L ÷ r
    append!(t, vec(table(T) do; [cpi(T, 2σ * k * p, L) for k in 1:r-1, p in 0:mm-1]; end))
    L = mm
  end
  ebits = cld(8 * sizeof(Int) - leading_zeros(N - 1), TWLEV)
  [t; vec(table(T) do; [cpi(T, 2σ * mod(j << (i * ebits), N), N) for j in 0:(1 << ebits)-1, i in 0:TWLEV-1]; end)]
end

# largest G ≤ lim dividing d (1: G is always divisible; also covers lim < 1 from the W cap)
divisor_le(d, lim) = maximum(g for g in 1:min(d, lim) if d % g == 0; init = 1)

# G for a pass: G R ≤ cap (workgroup memory), G ≤ gmax, G | sp (or G | m when sp = 1, G | B for
# batch lanes).
function pass_G_cap(R, s, m, E, B, gmax, N, cap, wmax, rmax = 16)
  lim = min(cap ÷ R, gmax, E > 1 && R == N ? 16 : gmax)   # one-pass strided dimension: G ≤ 16 measured best
  # also keep W = cld(G·R, largest radix) ≤ wmax threads per workgroup
  lim = min(lim, (wmax * maximum(local_radices(R, false, rmax); init = 1)) ÷ R)
  sp = E * s
  # one-pass transforms of contiguous data: about 512 elements per workgroup measured best
  E * m * s == 1 && return divisor_le(B, min(lim, max(1, 512 ÷ R)))
  sp == 1 && return divisor_le(m, lim)
  # G dividing sp keeps p fixed per workgroup; otherwise lanes may span several p (any G | sp m)
  g1 = divisor_le(sp, lim); g2 = divisor_le(sp * m, lim)
  2g1 >= g2 ? g1 : g2
end

# G for a pass of the plan. The CUDA dynamic shared memory flavor (lim.nmax > lim.nstat) only
# adopts the larger G for power-of-two pass lengths of at least 1024 (passes of 512 lose with it:
# 2^17 [512, 256] 16.2 µs vs 10.0 µs static, 2^18 [512, 512] 19.2 vs 14.3 µs on the A6000), and only
# when the workgroup runs with (nearly) the maximum of threads: a >48 KB shared block is one workgroup per SM, so G growth that leaves W = 512 halves
# the occupancy of the static plan (2^22 [256] G32 dyn 1.39× cuFFT vs G16 static 1.24×), and
# the longer register chains of odd-radix stages do not pay either (10^6 [1000] G8 dyn 0.89×
# vs G4 static 0.80×); the measured wins are 2^20 [1024] G8, 2^21 [2048] G4 + [1024] G8,
# 2^22 [2048] G4 -- all W = 1000..1024 threads.
function pass_G(R, s, m, E, B, gmax, lim = LIM0)
  N = R * m * s
  G = pass_G_cap(R, s, m, E, B, gmax, N, lim.nstat, lim.wmax, lim.rmax)
  lim.nmax <= lim.nstat && return G
  Gd = pass_G_cap(R, s, m, E, B, gmax, N, lim.nmax, lim.wmax, lim.rmax)
  Gd > G && ispow2(R) && R >= 1024 && 8 * cld(Gd * R, maximum(local_radices(R, false, lim.rmax); init = 1)) >= 7 * lim.wmax ? Gd : G
end

# Pass lengths (powers of two). A last pass of radix ≤ 16 needs no exchange in threadgroup
# memory; on the M1 a last pass with exchange (large store stride) runs at half bandwidth
# once the data no longer fit the system level cache.
# Rule sets: :apple measured on an M1 Max against Metal.jl's FFT (48 MB system level cache, a
# pass with large power-of-two strides on both sides is slow there), :generic measured on an
# RTX A6000 against cuFFT (6 MB L2; passes up to 512 run at copy speed, no stride penalty).
device_profile(backend) = nameof(typeof(backend)) === :MetalBackend ? :apple : :generic

# Generic 1D rule (A6000): two balanced passes up to 2^21 (2^20 [1024, 1024] 1.11× cuFFT, three
# passes 1.22×); from 2^22 on at least three passes ≤ 512 (2^22 [256, 128, 128] 1.23× vs
# [1024, 256, 16] 1.41×; 2^24 [256, 256, 256] 0.97× vs [64, 64, 64, 64] 1.30×).
# With dynamic shared memory (lim.nmax > lim.nstat) two passes reach one pass further: 2^21 G 4/8 and
# 2^22 [2048, 2048] 1.09× (a 3rd pass is worth its cost only when W = 1024 workgroups saturate:
# 2^22 3-pass dyn 1.38×, at 2^24 nothing beats the static plan 0.97×).
function generic_passes(N, lim = LIM0)
  ispow2(N) || return mixed_passes(N, lim)
  e = trailing_zeros(N)
  N <= lim.nstat && return [N]
  e <= (lim.nmax > lim.nstat ? 22 : 21) && 1 << cld(e, 2) <= lim.nmax && return [1 << cld(e, 2), 1 << (e ÷ 2)]
  balance_passes(N, max(3, cld(e, 9)), lim.nstat)
end

function default_passes(N, prof = :apple, lim = LIM0)
  prof === :generic && return generic_passes(N, lim)
  ispow2(N) || return mixed_passes(N, Limits(lim.nstat, lim.nstat, lim.wmax, lim.slc, lim.rmax))
  e = trailing_zeros(N)
  N <= lim.nstat && return [N]
  # (the guards on lim.nstat hold for Float32 and Float64; values of more than 16 bytes, such as
  # double-word types of three Float32, fit fewer per workgroup)
  e <= 21 && 1 << cld(e, 2) <= lim.nstat && return [1 << cld(e, 2), 1 << (e ÷ 2)]   # 2^21 complex F32 still fit the SLC
  e <= 23 && 1024 <= lim.nstat && return [1024, 1 << (e - 14), 16]
  P = cld(e, 6)
  [1 << (e ÷ P + (i <= e % P)) for i in 1:P]
end

# Pass lengths along a dimension with inner size E. Strided dimensions (E > 1) beyond the SLC:
# on the M1 a pass whose workgroups touch more than ~32 rows far apart (load and store) runs
# at a fraction of the bandwidth, radix ≤ 16 passes run at copy speed.
# "Beyond the SLC" means more than 5/6 of it (M1 Max: 40 of 48 MB, measured).
beyond_slc(bytes, lim) = bytes > lim.slc ÷ 6 * 5
function dim_passes(N, E, bytes; padded = false, first = true, last = true, prof = :apple, gmax = 64, lim = LIM0)
  E == 1 && return default_passes(N, prof, lim)
  if prof === :generic   # A6000: 256³ [256] per dimension 0.99× cuFFT; 4096² dim 2 [64, 64]
    N <= min(1024, lim.nstat) && return [N]
    # one pass of a strided dimension when its workgroups read/write at least 4 lanes per row
    # (2048² dim 2: [2048] G 4;  4096² and 3000² stay multi-pass: W > 1024 or G < 4)
    pass_G(N, 1, 1, E, 1, gmax, lim) >= 4 && return [N]
    return balance_passes(N, max(2, cld(ceil(Int, log2(N)), 8)), lim.nstat)
  end
  if beyond_slc(bytes, lim) && padded
    # (measured, M1 Max) small stride (≤ 64 KB): one pass up to 1024 (1024×1024×32 dim 2).
    # Reading the unpadded input: passes ≤ 64 (4096² dim 2 only: [64, 64] 0.91×, [256, 16] 1.11×).
    # Between padded buffers passes ≤ 256; the one writing the unpadded result ≤ 16, unless the
    # whole dimension is ≤ 32 (1024×1024×32 dim 3: [32] instead of [2, 16]).
    E * 8 <= 64 << 10 && N <= min(1024, lim.nstat) && return [N]
    last && N <= 32 && return [N]
    first && return balance_passes(N, cld(ceil(Int, log2(N)), 6))
    if last
      f = divisor_le(N, 16); f < 4 && return pack_passes(N, 16)
      return [N ÷ f <= 256 ? [N ÷ f] : balance_passes(N ÷ f, cld(ceil(Int, log2(N ÷ f)), 8)); f]
    end
    N <= 256 && return [N]
    return balance_passes(N, cld(ceil(Int, log2(N)), 8))
  end
  beyond_slc(bytes, lim) && return pack_passes(N, 16)
  N <= min(1024, lim.nstat) && return [N]
  balance_passes(N, 2)
end

# Non-powers of two (M1 Max, F32, measured):
# - From 2^19 on, a small odd part o ≤ 256 is a pass of its own, padded with factors 2 to ≥ 12,
#   the power of two rest as default_passes: 15·2^16 [15, 256, 256] 0.89× Metal vs [1024, 960]
#   1.08×; 5·2^18 [20, 256, 256] 0.80× vs [5, 512, 512] 0.98× and [1280, 1024] (G = 2) 1.03×.
# - Two passes (launch-bound sizes): the split with the most lanes per workgroup in the worse
#   pass, then the most balanced one.
# - Otherwise balanced passes; one more pass if a pass gets G < 4 (3^13: [243, 81, 81]).
function mixed_passes(N, lim = LIM0)
  N <= lim.nstat && return [N]
  o = N >> trailing_zeros(N)
  if o <= 256 && N >= 1 << 19
    a = o; p2 = N ÷ o
    while a < 12 && p2 > 1; a *= 2; p2 ÷= 2; end
    p2 > 1 && return [a; p2 <= lim.nstat ? [p2] : default_passes(p2, :apple, lim)]
  end
  P = N <= 1 << 21 ? 2 : N <= 1 << 24 ? 3 : cld(ceil(Int, log2(N)), 6)
  if P == 2
    cands = [[d, N ÷ d] for d in 1:lim.nmax if N % d == 0 && N ÷ d <= lim.nmax]
    rs = argmax(c -> (minimum(passes_G(N, c, lim)), -abs(log(c[1] / c[2]))), cands)
  else
    rs = balance_passes(N, P, lim.nstat)
  end
  minimum(passes_G(N, rs, lim)) >= 4 && return rs
  rs2 = balance_passes(N, P + 1, lim.nstat)
  minimum(passes_G(N, rs2, lim)) > minimum(passes_G(N, rs, lim)) ? rs2 : rs
end

passes_G(N, rs, lim = LIM0) = (s = 1; [(G = pass_G(R, s, N ÷ (R * s), 1, 1, 64, lim); s *= R; G) for R in rs])

# N as few pass lengths ≤ cap as first-fit decreasing packing of the prime factors finds
function pack_passes(N, cap)
  f, rest = FFTL.factorize(N, KA_MAX_PRIME); @assert rest == 1
  bins = Int[]
  for p in sort!(reduce(vcat, [fill(p, k) for (p, k) in f]; init = Int[]); rev = true)
    i = findfirst(b -> b * p <= cap, bins)
    i === nothing ? push!(bins, p) : (bins[i] *= p)
  end
  sort!(bins; rev = true)
end

# N as a product of P pass lengths ≤ cap: prime factors, largest first, each to the pass with
# the smallest product (more passes if a length exceeds cap)
function balance_passes(N, P, cap = NMAX)
  f, rest = FFTL.factorize(N, KA_MAX_PRIME); @assert rest == 1
  ps = sort!(reduce(vcat, [fill(p, k) for (p, k) in f]; init = Int[]); rev = true)
  while true
    bins = ones(Int, P)
    for p in ps; bins[argmin(bins)] *= p; end
    maximum(bins) <= cap && return sort!(bins; rev = true)
    P += 1
  end
end

# Lines per workgroup of a one-pass strided dimension with ragged lanes (as pass_G_cap without
# the divisibility; 128 and 224 along E = 101 on the M1: G = 1 runs at a third of the bandwidth).
# Only below G = 4: with a good divisor ragged lanes are mixed (whole transforms, interleaved:
# 125³ G 5 → 16 0.88×, 243² G 9 → 16 1.12×, 99³, 105³, 135²×64 1.00–1.03×). Apple GPUs only:
# on an RTX A6000 the second dimension of rfft 256² (129 lines of 256, G 3 → 16) took 1.8× as long
# in Float64 (1.08× in Float32).
ragged_G(R, E, B, gmax, lim) = max(1, min(lim.nstat ÷ R, gmax, 16, (lim.wmax * maximum(local_radices(R, false, lim.rmax))) ÷ R, E * B))

# Rader along a dimension of prime length p whose p - 1 is smooth and fits one pass: with a
# generator g of the multiplicative group mod p, a_q = x_(g^q) and b_m = W^(g^-m) (W = e^(σ2πi/p)),
#   X_(g^-k) = x_0 + (a ⊛ b)_k,  X_0 = x_0 + Σ_q a_q,
# the cyclic convolution of length p - 1 by FFT, product with b̂ = FFT(b)/(p - 1), backward FFT,
# all in one kernel as the fused Bluestein convolution (half the length of Bluestein's, no
# padding). Rader inside the radix kernels and the limit 13 follow the VkFFT paper (Tolmachev,
# IEEE Access 11, 2023, §IV.A; no VkFFT code was read). The permutations g^q and g^-q (mod p) are the real and imaginary parts of the cin
# table (exact integers), followed by the inverse of the second (cin[p - 1 + m] = k with
# g^-k = m, for rpack); b̂ is the cout table.
# p - 1 with prime factors up to 13 only: a radix-23 stage makes the fused kernel slower than
# Bluestein (139³ dimension 1, 138 = 2·3·23)
const RADER_MAX_PRIME = 13

function rader_ok(p, lim)
  p > KA_MAX_PRIME && FFTL.factorize(p, KA_MAX_PRIME)[2] == p || return false
  all(p % d != 0 for d in 2:isqrt(p)) || return false
  FFTL.factorize(p - 1, RADER_MAX_PRIME)[2] == 1 && p - 1 <= lim.nstat
end

function primitive_root(p)
  qs = [q for q in 2:p-1 if (p - 1) % q == 0 && all(q % r != 0 for r in 2:isqrt(q))]
  for g in 2:p-1
    all(powermod(g, (p - 1) ÷ q, p) != 1 for q in qs) && return g
  end
  error("no primitive root mod $p")
end

function rader_tables(backend, ::Type{T}, p, σ) where {T}
  g = primitive_root(p); gi = powermod(g, p - 2, p); L = p - 1
  pin = [powermod(g, q, p) for q in 0:L-1]; pout = [powermod(gi, k, p) for k in 0:L-1]
  b = [cispi(2σ * pout[m+1] / p) for m in 0:L-1]
  bhat = FFTL.plan_fft(b) * b ./ L
  kinv = zeros(Int, L); for k in 0:L-1; kinv[pout[k+1]] = k; end
  dcin = KA.allocate(backend, Complex{T}, 2L); copyto!(dcin, [Complex{T}.(pin, pout); Complex{T}.(kinv)])
  dbh = KA.allocate(backend, Complex{T}, L); copyto!(dbh, Complex{T}.(bhat))
  dcin, dbh
end

# Lines per workgroup of the fused Bluestein kernel with ragged lanes (any number of lines).
# M1, 101³, M = 256, µs: dimension 2 G 4/8 148/142; dimension 1 G 1/2/4/8/16 179/124/128/165/222
# (two launches with G = 1: 193), about 512 values per workgroup as for other contiguous passes.
# Along dimension 1 only with the Apple rule for M: at M = 224 the two launches were faster
# (284 µs against 364 µs fused at G = 8).
blue_ragged_G(M, E, B, lim, prof = :apple) =
  E == 1 && prof !== :apple ? 1 :
  max(1, min(lim.nstat ÷ M, (lim.wmax * maximum(local_radices(M, true, lim.rmax))) ÷ M, E > 1 ? 8 : max(1, 512 ÷ M), E * B))

# Bluestein along a dimension of length N (prime factor > KA_MAX_PRIME):
# X_k = c_k Σ_j (x_j c_j) conj(c_{k-j}), c_j = exp(σ iπ j²/N), as a cyclic convolution of length
# M ≥ 2N - 1. Forward passes of length M read x times c (load hook, zero padding), the first
# backward pass reads times b̂ = FFT_M(conj(c) wrapped) / M, the last one writes the first N
# elements times c (store hook): 2P launches, scratch arrays of E·M·B elements.
# On Apple GPUs a power of two whenever it fits one pass: the fused kernel runs its odd radix
# stages slowly (M1, 101³ dim 2, µs: 256 [16, 16] 142, 224 [16, 2, 7] 335, 240 [16, 3, 5] 385,
# 288 [16, 2, 9] 454, 320 [16, 4, 5] 434; c2c 101³ 1008 → 482).
function bluestein_length(n, prof = :generic, lim = LIM0)
  prof === :apple && nextpow(2, n) <= lim.nstat && return nextpow(2, n)
  minimum(o << max(0, ceil(Int, log2(n / o))) for o in (1, 3, 5, 7, 9, 15))
end

function bluestein_tables(backend, T, N, σ)
  M = bluestein_length(2N - 1, device_profile(backend), device_limits(backend, T))
  c = table(T) do; [cpi(T, σ * mod(j * j, 2N), N) for j in 0:N-1]; end   # j² mod 2N keeps the argument small
  b = zeros(Complex{T}, M)
  b[1] = conj(c[1])
  for j in 1:N-1; b[j+1] = b[M-j+1] = conj(c[j+1]); end
  db = KA.allocate(backend, Complex{T}, M); copyto!(db, b)
  bhat = KA.allocate(backend, Complex{T}, M)
  P = KAPlan(backend, T, (M,), -1)
  launch!(bhat, db, P); KA.synchronize(backend)
  bhat .*= native(T) ? T(1 / M) : intables(() -> T(inv(big(M))), T)
  dc = KA.allocate(backend, Complex{T}, N); copyto!(dc, c)
  M, dc, bhat
end

mutable struct KAPlan{T,N,B} <: AbstractFFTs.Plan{Complex{T}}
  sz::NTuple{N,Int}
  region::Vector{Int}
  σ::Int
  radices::Vector{Vector{Int}}  # pass lengths per transformed dimension (of M for Bluestein)
  steps::Vector{Any}            # (kernel instance | RawLaunch (CUDA), ndrange, tw, cin, cout, src, dst); src, dst: :x, :y or a scratch array
  bufs::Dict{Symbol,Any}        # :a, :b array-shaped; :c, :d Bluestein scratch
  backend::B
  gmax::Int
  rhook::Int                    # real-transform hook in use (see pass_kernel), 0 for complex plans; 9: rpack
  layout::Vector{Tuple{Symbol,Int,Int}}   # (buffer, offset, length) in a caller's scratch vector
  buffers::Bool                 # false: no own buffers, the steps name them and each call passes a scratch
  lines::Any                    # the selected lines (the `lines` keyword) or nothing for all lines
  pinv::AbstractFFTs.Plan       # set by AbstractFFTs.inv on first use
  KAPlan{T,N,B}(sz, region, σ, radices, steps, bufs, backend, gmax, rhook = 0, layout = Tuple{Symbol,Int,Int}[], buffers = true, lines = nothing) where {T,N,B} =
    new{T,N,B}(sz, region, σ, radices, steps, bufs, backend, gmax, rhook, layout, buffers, lines)
end

# DFT along the dimensions `region` of an array of size `dims` (column major). The buffers :a
# and :b may use a padded layout (`pad` elements after each run of dims[1]).
# `rhook` = ±1 with the table `rtab` (region 1:1, no Bluestein): the half-length line plan of a
# real transform, see pass_kernel; the r2c hook is dropped (plan.rhook = 0) when the last pass
# has an odd G. `rhook` = 2 / 3 with `rtab` = (w, t): DCT-II / DST-II lines of length 2·dims[d]
# along the one dimension d of `region` (pre hook in the first pass, post hook in the last);
# dropped as a whole (plan.rhook = 0) when the workgroups of the first or last pass do not fit
# the hooks (see pass_kernel).
# Largest lanes per workgroup for a pass: on CUDA, one-dimensional transforms of 2^13 to 2^18
# values run best with 8 lanes (A6000 kernel times, F32 c2c: 8192 4.6 µs against 9.0 µs with 64,
# 65536 6.0 against 8.0; 2^12 and 2^20 do not change or prefer 16–64).
plan_gmax(backend, dims) =
  nameof(typeof(backend)) === :CUDABackend && length(dims) == 1 && 2^13 <= dims[1] <= 2^18 ? 8 : 64

function KAPlan(backend, ::Type{T}, dims::NTuple{D,Int}, σ; region = 1:D, radices = nothing, gmax = plan_gmax(backend, dims), rhook = 0, rtab = nothing, xreal = false, blueG = nothing, rpack = nothing,
                buffers = true, lines = nothing,
                lim = device_limits(backend, T),   # override: hardware limits (rule tuning)
                limbs = FFTL.double_word(T) !== nothing,   # override: limb arithmetic of double-word types (A/B)
                pad = default_pad(dims, region, T, device_profile(backend), lim)) where {T,D}
  region = FFTL.normregion(region, D)
  all(>=(1), dims) || throw(ArgumentError("array size must be positive"))
  limbs && FFTL.double_word(T) === nothing && throw(ArgumentError("limbs = true needs a double-word type (FFTL.double_word), got $T"))
  # selected lines: the passes run on the compact array (the other dimensions cut to their
  # selected counts); the first pass reads x and the last writes y through the line map
  fulldims = dims; lm = nothing
  if lines !== nothing
    length(region) == 1 || throw(ArgumentError("lines needs a plan along one dimension (region = d)"))
    rhook == 0 && rpack === nothing && !xreal || throw(ArgumentError("lines works with complex plans only"))
    dims[region[1]] > 1 || throw(ArgumentError("lines along a dimension of length 1"))
    dims, lm = line_layout(dims, region[1], lines)
    lm === nothing && (lines = nothing)
  end
  filter!(d -> dims[d] > 1, region)          # a DFT of length 1 is the identity
  empty = KAPlan{T,D,typeof(backend)}(fulldims, region, σ, Vector{Int}[], Any[], Dict{Symbol,Any}(), backend, gmax, 0, Tuple{Symbol,Int,Int}[], buffers, lines)
  (isempty(region) || any(==(0), dims)) && return empty
  prof = device_profile(backend)
  specs = Any[]; rsall = Vector{Int}[]
  dummy = KA.allocate(backend, Complex{T}, 1)
  cur = :x; scratch = 0
  arr_next(src) = src === :a ? :b : :a
  scr_next(src) = src === :c ? :d : :c
  for (i, d) in enumerate(region)
    N = dims[d]; E = prod(dims[1:d-1]; init = 1); B = prod(dims[d+1:end]; init = 1)
    # a single line of a large prime runs in one workgroup: Bluestein's passes are faster there
    # (M1, c2c 1009: Rader 55 µs, Bluestein 47 µs; c2c 101: Rader 30 µs, Bluestein 67 µs)
    # Rader's permutation tables are integers in T, read with unsafe_trunc: Float32 and Float64
    # only, the other element types take Bluestein
    if radices === nothing && !xreal && native(T) && rader_ok(N, lim) && (E * B > 1 || N <= 512)
      # one kernel: X_0 and the cyclic convolution of length N - 1 (see rader_tables)
      cin, bhat = rader_tables(backend, T, N, σ)
      push!(rsall, [N - 1])
      dst = arr_next(cur)
      push!(specs, (R = N - 1, s = 1, m = 1, M = N - 1, E = E, B = B, σ = -1, Nx = N, Ny = N, blue2 = true,
                    # no two-launch variant here: the contiguous G rule on every device; W ≤ 256
                    # on Metal (1008 [8, 2, 9, 7] at G = 4 needs 448 threads, Metal allows 384)
                    ragged = true, rader = true, rpack = rpack,
                    G = something(blueG, min(blue_ragged_G(N - 1, E, B, hook_limits(lim, backend), :apple),
                                             rpack === nothing ? typemax(Int) : max(1, lim.nstat ÷ (N + 1)))),
                    cin = cin, cout = bhat, src = cur, dst = dst))
      cur = dst
      continue
    end
    blue = FFTL.factorize(N, KA_MAX_PRIME)[2] > 1
    M, cin, bhat = blue ? bluestein_tables(backend, T, N, σ) : (N, dummy, dummy)
    rs = radices === nothing ? dim_passes(M, E, E * M * B * sizeof(Complex{T}); padded = pad > 0, first = i == 1, last = i == length(region), prof, gmax = gmax, lim = lim) : radices[i]
    @assert prod(rs) == M
    push!(rsall, collect(rs))
    # one pass of M: the whole convolution in one kernel without scratch, unless its workgroups
    # are below one SIMD group and ragged lanes give no larger G (then the two launches run
    # more workgroups at once)
    G0 = blue && length(rs) == 1 ? pass_G(M, 1, 1, E, B, gmax, lim) : 0
    hlim = hook_limits(lim, backend)
    Gb = blue && length(rs) == 1 ? max(blue_ragged_G(M, E, B, hlim, prof), min(G0, (hlim.wmax * maximum(local_radices(M, true, lim.rmax))) ÷ M)) : 0
    if blue && length(rs) == 1 && (G0 * M ÷ maximum(local_radices(M, false, lim.rmax)) >= 32 || Gb > G0)
      # G from the kernel's own (balanced) radices, W ≤ 256 on Metal; ragged lanes unless the
      # divisor G stays (a single line keeps the plain kernel) and nothing is packed
      dst = arr_next(cur)
      rg = blueG !== nothing || rpack !== nothing || Gb != G0
      push!(specs, (R = M, s = 1, m = 1, M = M, E = E, B = B, σ = -1, Nx = N, Ny = N, blue2 = true,
                    ragged = rg, rpack = rpack, G = something(blueG, Gb), cin = cin, cout = bhat, src = cur, dst = dst))
      cur = dst
      continue
    end
    chains = blue ? [(-1, rs), (1, rs)] : [(σ, rs)]
    blue && (scratch = max(scratch, E * M * B))
    for (ci, (σc, rsc)) in enumerate(chains)
      s = 1
      for (pi, R) in enumerate(rsc)
        m = M ÷ (R * s)
        Nx = blue && pi == 1 ? (ci == 1 ? N : M) : 0
        Ny = blue && ci == 2 && pi == length(rsc) ? N : 0
        dst = !blue || Ny > 0 ? arr_next(cur) : scr_next(cur)
        sp = (R = R, s = s, m = m, M = M, E = E, B = B, σ = σc, Nx = Nx, Ny = Ny,
              cin = Nx == N ? cin : Nx > 0 ? bhat : dummy, cout = Ny > 0 ? cin : dummy, src = cur, dst = dst)
        # one pass over contiguous lines: the real lines are packed in its loads and stores
        rpack !== nothing && !blue && length(rsc) == 1 && E == 1 && (sp = merge(sp, (rpack = rpack,)))
        push!(specs, sp)
        cur = dst; s *= R
      end
    end
  end
  specs[end] = merge(specs[end], (dst = :y,))
  if xreal
    @assert length(region) == 1 && specs[1].Nx > 0
    specs[1] = merge(specs[1], (xreal = true,))
  end
  if 4 <= rhook <= 7
    # element-wise hooks: the first pass must not cross lanes (G | E)
    @assert length(region) == 1 && specs[1].Nx == 0 && specs[end].Ny == 0
    sf = specs[1]; E = sf.E
    Gf = pass_G(sf.R, sf.s, sf.m, E, sf.B, gmax, hook_limits(lim, backend))
    if E == 1 || E % Gf == 0
      ta, tb = rtab
      specs[1] = merge(specs[1], rhook <= 5 ? (rh = rhook, pre = true, cin = ta, cout = tb) : (rh = rhook, pre = true, cin = ta))
      specs[end] = merge(specs[end], rhook <= 5 ? (rh = rhook, post = true) : (rh = rhook, post = true, cout = tb))
    else
      rhook = 0
    end
  elseif rhook >= 2   # 2, 3, 8: pair post hook; pre hook in the first pass
    @assert length(region) == 1 && specs[1].Nx == 0 && specs[end].Ny == 0
    sf = specs[1]; sp = specs[end]; E = sf.E
    Gf = pass_G(sf.R, sf.s, sf.m, E, sf.B, gmax, lim)
    G = pass_G(sp.R, sp.s, sp.m, E, sp.B, gmax, lim)
    # mirrored lanes q, s - q need an even s (the lane s/2 pairs with q = 0)
    if (E == 1 || E % Gf == 0) && (sp.s == 1 || (iseven(sp.s) && iseven(G) && (E == 1 || E % (G ÷ 2) == 0)))
      w, t = rtab
      specs[1] = merge(specs[1], (rh = rhook, pre = true))
      specs[end] = merge(specs[end], (rh = rhook, post = true, cout = w, cin = t))
    else
      rhook = 0
    end
  elseif rhook != 0
    @assert collect(region) == [1] && specs[1].Nx == 0 && specs[end].Ny == 0
    i = rhook > 0 ? 1 : length(specs)
    G = pass_G(specs[i].R, specs[i].s, specs[i].m, 1, specs[i].B, gmax, lim)
    if rhook > 0 || specs[i].s == 1 || (iseven(specs[i].s) && iseven(G))
      specs[i] = merge(specs[i], rhook > 0 ? (cin = rtab, rh = 1) : (cout = rtab, rh = -1))
    else
      rhook = 0
    end
  end
  # rpack (ka_real.jl's odd real transforms): only a single step packs (fused or one plain pass); else the caller
  # runs its own kernels around the complex plan
  if rpack !== nothing
    @assert length(region) == 1
    if length(specs) == 1 && get(specs[1], :rpack, nothing) !== nothing
      rhook = 9
    else
      specs = Any[merge(sp, (rpack = nothing,)) for sp in specs]
    end
  end
  # Pad an intermediate result when its writer or its reader has a load or store stride ≥ 256 KB
  # and the other one ≥ 32 KB (4096² dim 2 [256, 16]: 512 KB / 32 KB and 8 MB / 8 MB); the
  # index map costs a little in every pass that uses it (1024×1024×32 padded throughout: 1.01×
  # vs 0.94×, but unpadded the dim-3 pass varies from 0.95× to 1.53× between runs).
  function bigstride(sp)
    L = sp.E * (sp.M ÷ sp.R) * sizeof(Complex{T}); S = sp.E * sp.s * sizeof(Complex{T})
    max(L, S) >= 256 << 10 && min(L, S) >= 32 << 10
  end
  # Kernels with ragged lanes (one-kernel Bluestein, Rader) address the plain layout only
  # (pass_kernel asserts it): the arrays they read or write stay unpadded.
  ragged(sp) = get(sp, :ragged, false)
  padded = [pad > 0 && specs[i].dst in (:a, :b) && !ragged(specs[i]) && !ragged(specs[i+1]) &&
            (bigstride(specs[i]) || bigstride(specs[i+1])) for i in 1:length(specs)-1]
  push!(padded, false)
  lay(p) = p ? (dims[1], pad) : (1, 0)
  # y holds intermediate results too, where they are complex values of the plain layout: going
  # backwards from y, each array-sized intermediate takes y unless its reader writes y (then :a);
  # padded ones alternate between :a and :b. A chain of passes then needs one buffer, not two.
  if lm === nothing && rhook == 0 && all(sp -> get(sp, :rpack, nothing) === nothing && !get(sp, :xreal, false), specs)
    nxt = :y
    for i in length(specs)-1:-1:1
      v = specs[i].dst
      if v in (:a, :b)
        v = padded[i] ? (nxt === :a ? :b : :a) : (nxt === :y ? :a : :y)
        specs[i] = merge(specs[i], (dst = v,)); specs[i+1] = merge(specs[i+1], (src = v,))
      end
      nxt = v
    end
  end
  # CUDA launches every pass as a raw kernel compiled here: a call costs about the bare CUDA.jl
  # launch, the KernelAbstractions path about 2 µs more per pass (A6000, small transforms)
  raw = nameof(typeof(backend)) === :CUDABackend && native(T)
  steps = Any[]
  for (i, sp) in enumerate(specs)
    G = haskey(sp, :G) ? sp.G : pass_G(sp.R, sp.s, sp.m, sp.E, sp.B, gmax, 4 <= get(sp, :rh, 0) <= 7 ? hook_limits(lim, backend) : lim)
    # one pass along a strided dimension whose line count has no good divisor: ragged lanes
    if prof === :apple && !haskey(sp, :G) && sp.s == 1 && sp.m == 1 && sp.E > 1 && sp.Nx == 0 && sp.Ny == 0 && get(sp, :rh, 0) == 0 &&
       !(i > 1 && padded[i-1]) && !padded[i] && G < 4 && ragged_G(sp.R, sp.E, sp.B, gmax, lim) > G
      G = ragged_G(sp.R, sp.E, sp.B, gmax, lim)
      sp = merge(sp, (ragged = true,))
    end
    k, W, groups, bytes = pass_kernel(sp.R, G, sp.σ, T, sp.s, sp.M, sp.E, sp.B; Nx = sp.Nx, Ny = sp.Ny,
                                      padx = i == 1 && lm !== nothing ? lm : lay(i > 1 && padded[i-1]),
                                      pady = i == length(specs) && lm !== nothing ? lm : lay(padded[i]), lim = lim,
                                      rhook = get(sp, :rh, 0), pre = get(sp, :pre, get(sp, :rh, 0) == 1),
                                      post = get(sp, :post, get(sp, :rh, 0) == -1), xreal = get(sp, :xreal, false),
                                      blue2 = get(sp, :blue2, false), ragged = get(sp, :ragged, false), rader = get(sp, :rader, false), rpack = get(sp, :rpack, nothing), raw,
                                      limbs)
    t = pass_twiddles(T, sp.R, sp.σ, sp.M, get(sp, :blue2, false), lim.rmax)
    # packed DCT-II/DST-II: the post twiddles exp(-iπk/(2n)) behind the pass twiddles
    if get(sp, :rpack, nothing) !== nothing
      pm, pn = sp.rpack[1], sp.rpack[3]; M2 = pn ÷ 2
      pm in (:dct2, :dst2) && append!(t, table(T) do; [cpi(T, -k, 2pn) for k in 0:pn-1]; end)
      pm === :r2ce && append!(t, table(T) do; [complex(0, -0.5) * cpi(T, -2k, pn) for k in 0:M2]; end)
      pm === :c2re && append!(t, table(T) do; [complex(0, 1) * cpi(T, 2k, pn) for k in 0:M2]; end)
      pm in (:dct2e, :dst2e) && append!(t, table(T) do; [[cpi(T, -2k, pn) for k in 0:M2]; [cpi(T, -k, 2pn) for k in 0:M2]]; end)
    end
    tw = KA.allocate(backend, Complex{T}, length(t)); copyto!(tw, t)
    if raw || bytes > 0
      # CUDA: compile the raw kernel for exactly the argument types this step launches with
      # (user arrays: the plan's ndims, buffers: vectors)
      cu = cuda_mod()
      d1 = cu.CuArray{Complex{T},1}(undef, (0,))
      dD = cu.CuArray{Complex{T},D}(undef, ntuple(zero, D))
      dcc = Base.invokelatest(getfield, Kernels, :cuda_dyn_compile)
      # DCT hooks read and write the real lines
      rD = cu.CuArray{T,D}(undef, ntuple(zero, D))
      pkm = get(sp, :rpack, nothing) === nothing ? nothing : sp.rpack[1]
      if pkm !== nothing
        # packed real lines: the call passes the user's arrays, of their own ndims
        nd = sp.rpack[5]
        rD = cu.CuArray{T,nd}(undef, ntuple(zero, nd)); dD = cu.CuArray{Complex{T},nd}(undef, ntuple(zero, nd))
      end
      ya = sp.dst === :y ? ((get(sp, :post, false) && get(sp, :rh, 0) >= 2) || pkm in (:dct2, :dst2, :c2r, :c2re, :dct2e, :dst2e) ? rD : dD) : d1
      xa = sp.src === :y ? dD : sp.src === :x ? ((get(sp, :pre, false) && get(sp, :rh, 0) >= 2) || get(sp, :xreal, false) || pkm in (:r2c, :dct2, :dst2, :r2ce, :dct2e, :dst2e) ? rD : dD) : d1
      kk = Base.invokelatest(dcc, k, ya, xa, tw, tw, tw, bytes, bytes > 0 ? 0 : W)
      push!(steps, (RawLaunch(kk, W, groups, bytes, (ya, xa, tw, sp.cin, sp.cout), cu), groups * W, tw, sp.cin, sp.cout, sp.src, sp.dst))
    else
      kk = Base.invokelatest(k, backend, W)
      push!(steps, (kk, groups * W, tw, sp.cin, sp.cout, sp.src, sp.dst))
    end
  end
  n = prod(dims)
  used = Set(x for st in steps for x in st[6:7])
  layout = Tuple{Symbol,Int,Int}[]; off = 0
  for b in (:a, :b, :c, :d)
    b in used || continue
    len = b in (:a, :b) ? n + pad * (n ÷ dims[1]) : scratch
    push!(layout, (b, off, len)); off += len
  end
  bufs = Dict{Symbol,Any}()
  if buffers
    for (b, _, len) in layout; bufs[b] = KA.allocate(backend, Complex{T}, len); end
    # the steps hold their scratch arrays themselves (:x and :y stay names of the call's arrays)
    res(b) = b === :x || b === :y ? b : bufs[b]
    steps = Any[(st[1:5]..., res(st[6]), res(st[7])) for st in steps]
  end
  KAPlan{T,D,typeof(backend)}(fulldims, region, σ, rsall, steps, bufs, backend, gmax, rhook, layout, buffers, lines)
end

# Passes with the element-wise hooks 4–7 hold more values per thread. Metal allows only 448 threads
# for the DCT-III hook kernel of 1024² (instead of 1024), so other backends keep the 256 cap. On CUDA
# the cap would force G ≤ 4 in the first pass of a 2^20 DCT-IV and cost up to 1.4× (A6000).
hook_limits(lim::Limits, backend) =
  nameof(typeof(backend)) === :CUDABackend ? lim : Limits(lim.nstat, lim.nmax, min(lim.wmax, 256), lim.slc, lim.rmax)

# Padding the intermediate arrays: a pass that reads and writes with a large power-of-two
# stride (64 rows 2 MB apart) runs at a third of the bandwidth beyond the SLC; with padded
# buffers each pass has at most one such side (4096²: 0.83× Metal instead of 1.03×).
# From half the SLC on, a pass along a dimension whose stride is a power of two depends on
# where its two arrays lie: with source and destination close modulo its stride it takes up
# to 3.2 times as long (M1 Max, 2048² second pass of dim 2, stride 1 MiB). Padding removes
# that (2048²: mean over placements 612 → 577 µs, worst 882 → 587). Up to 16 MB placement does
# not matter; without a power-of-two stride padding only costs its index map (0–2 %).
function pads(dims, region, bytes, lim)
  beyond_slc(bytes, lim) && return true
  bytes > lim.slc ÷ 2 && any(d -> d > 1 && ispow2(prod(dims[1:d-1])), region)
end
default_pad(dims, region, T, prof = :apple, lim = LIM0) = prof === :apple && length(dims) > 1 && any(>(1), region) && pads(dims, region, prod(dims) * sizeof(Complex{T}), lim) ? 64 : 0


# y = DFT(x) without synchronization: kernels are queued in order on the backend's stream
# A raw CUDA pass with its parameter block built at plan time: the kernel state and the five
# arguments, of which each call rewrites y and x only. CUDA.jl's call path converts, boxes and
# registers every argument and sets launch attributes per launch, about 2 µs on an A6000, as
# much as the whole kernel of a small transform. Without these CUDA.jl internals, or for
# arguments of other types than the plan's arrays (views), the pass is launched through the
# kernel object.
struct RawLaunch{K,F,A,B,C,L,S}
  kern::K                      # CUDA.jl HostKernel
  fun::F                       # its CuFunction
  W::Int
  groups::Int
  bytes::Int
  ry::Base.RefValue{A}         # device array y of the parameter block
  rx::Base.RefValue{B}         # device array x
  refs::Vector{Any}            # all parameter Refs (kernel state, y, x, tw, cin, cout), kept alive
  ptrs::Vector{Ptr{Cvoid}}
  fast::Bool                   # CUDA.jl internals found
  conv::C                      # cudaconvert
  launch::L                    # cuLaunchKernel
  stream::S                    # current stream
end

function RawLaunch(kern, W, groups, bytes, args, cu)
  lib = parentmodule(typeof(kern))
  fast = isdefined(lib, :cuLaunchKernel) && hasfield(typeof(kern), :state) && hasfield(typeof(kern), :fun)
  ry = Ref(cu.cudaconvert(args[1])); rx = Ref(cu.cudaconvert(args[2]))
  refs = Any[fast ? Ref(kern.state) : Ref(nothing); ry; rx; [Ref(cu.cudaconvert(a)) for a in args[3:end]]]
  RawLaunch(kern, fast ? kern.fun : nothing, W, groups, bytes, ry, rx, refs,
            Ptr{Cvoid}[Base.unsafe_convert(Ptr{Cvoid}, r) for r in refs], fast, cu.cudaconvert,
            fast ? lib.cuLaunchKernel : nothing, cu.stream)
end

# A real array where the pass reads or writes complex values (r2c and c2r lines of even length
# along dimension 1): reinterpreted here, on the device array in the fast path, which costs far
# less than reinterpreting the CuArray (about 1 µs, as much as half a small transform).
ascomplex(a, ::Type{D}) where {D} = eltype(a) <: Real && eltype(D) <: Complex ? reinterpret(eltype(D), a) : a

function launch_raw!(r::RawLaunch{K,F,A,B}, y, x, tw, cin, cout) where {K,F,A,B}
  if r.fast
    a = ascomplex(r.conv(y), A); b = ascomplex(r.conv(x), B)
    if a isa A && b isa B
      r.ry[] = a; r.rx[] = b
      GC.@preserve r y x r.launch(r.fun, r.groups, 1, 1, r.W, 1, 1, r.bytes, r.stream(), r.ptrs, C_NULL)
      return
    end
  end
  r.kern(ascomplex(y, A), ascomplex(x, B), tw, cin, cout; threads = r.W, blocks = r.groups, shmem = r.bytes)
  return
end

# `sc`: the plan's buffers as a NamedTuple of scratch views (plans without own buffers)
function launch!(y, x, P::KAPlan, sc = nothing)
  isempty(P.steps) && return P.lines === nothing ? copyto!(y, x) : y   # no selected line
  P.buffers || sc !== nothing || throw(ArgumentError("the plan has no own buffers: pass a scratch array, mul!(y, p, x, scratch) (FFTL.scratch_size(p) elements)"))
  for st in P.steps
    run_step!(st, y, x, sc)
  end
  y
end

# the plan's buffers as views of `scratch` (any dense array of Complex{T}; at least
# scratch_size(p) elements)
function scratch_views(P::KAPlan{T}, scratch) where {T}
  P.buffers && return nothing
  eltype(scratch) === Complex{T} || throw(ArgumentError("scratch must have element type Complex{$T}"))
  n = FFTL.scratch_size(P)
  length(scratch) >= n || throw(DimensionMismatch("scratch has $(length(scratch)) elements, the plan needs $n"))
  v = vec(scratch)
  NamedTuple{Tuple(first.(P.layout))}(Tuple(view(v, off+1:off+len) for (_, off, len) in P.layout))
end

FFTL.scratch_size(P::KAPlan) = P.buffers ? 0 : sum(l[3] for l in P.layout; init = 0)

buffer(b, y, x, sc) = b === :x ? x : b === :y ? y : b isa Symbol ? getfield(sc, b) : b

# a function barrier per step: the step's tuple type is concrete here
function run_step!((kern, nd, tw, cin, cout, src, dst), y, x, sc = nothing)
  s = buffer(src, y, x, sc)
  d = buffer(dst, y, x, sc)
  if kern isa RawLaunch
    launch_raw!(kern, d, s, tw, cin, cout)
  else
    Base.invokelatest(kern, d, s, tw, cin, cout; ndrange = nd)
  end
  nothing
end

FFTL.plan_ka(backend, ::Type{T}, dims::Tuple, σ::Integer; region = 1:length(dims), kw...) where {T<:AbstractFloat} =
  KAPlan(backend, check_eltype(T), Tuple(Int.(dims)), Int(σ); region, kw...)

Base.size(p::KAPlan) = p.sz
Base.ndims(::KAPlan{T,N}) where {T,N} = N
AbstractFFTs.AdjointStyle(::KAPlan) = AbstractFFTs.FFTAdjointStyle()
AbstractFFTs.fftdims(p::KAPlan) = Tuple(p.region)

function Base.show(io::IO, p::KAPlan{T}) where {T}
  print(io, "FFTL KernelAbstractions plan: ", p.σ < 0 ? "forward" : "backward", " Complex{", T, "} ",
        join(p.sz, "×"), ", dims ", Tuple(p.region), ", ", typeof(p.backend).name.name,
        ", passes ", join(string.(p.radices), " "))
end

function LinearAlgebra.mul!(y::AbstractArray{Complex{T}}, p::KAPlan{T}, x::AbstractArray{Complex{T}}) where {T}
  size(x) == p.sz && size(y) == p.sz || throw(DimensionMismatch("plan for $(p.sz), arrays $(size(x)), $(size(y))"))
  y === x && throw(ArgumentError("in-place transforms are not supported: y and x must differ"))
  launch!(y, x, p)
end

function LinearAlgebra.mul!(y::AbstractArray{Complex{T}}, p::KAPlan{T}, x::AbstractArray{Complex{T}}, scratch::AbstractArray) where {T}
  size(x) == p.sz && size(y) == p.sz || throw(DimensionMismatch("plan for $(p.sz), arrays $(size(x)), $(size(y))"))
  y === x && throw(ArgumentError("in-place transforms are not supported: y and x must differ"))
  launch!(y, x, p, scratch_views(p, scratch))
end

Base.:*(p::KAPlan{T}, x::AbstractArray{Complex{T}}) where {T} = mul!(similar(x), p, x)
Base.:*(p::KAPlan{T}, x::AbstractArray{<:Number}) where {T} = p * Complex{T}.(x)

function AbstractFFTs.plan_inv(p::KAPlan{T}) where {T}
  AbstractFFTs.ScaledPlan(KAPlan(p.backend, T, p.sz, -p.σ; region = p.region, gmax = p.gmax, buffers = p.buffers, lines = p.lines),
                          AbstractFFTs.normalization(T, p.sz, p.region))
end

include("ka_real.jl")

# In-place plans (FFTL.InplacePlan) of these plans, which run out of place only: the output array
# is kept in the in-place plan instead of a new device array per call (FFTL.inplace_reuse!)
FFTL.inplace!(p::Union{KAPlan{T},AbstractFFTs.ScaledPlan{<:Any,<:KAPlan{T}}}, x::AbstractArray{Complex{T}},
              q::FFTL.InplacePlan) where {T} = FFTL.inplace_reuse!(p, x, q)
FFTL.inplace!(p::Union{KAR2RPlan{T},AbstractFFTs.ScaledPlan{<:Any,<:KAR2RPlan{T}}}, x::AbstractArray{T},
              q::FFTL.InplacePlan) where {T} = FFTL.inplace_reuse!(p, x, q)

end
