# User interface: plans are AbstractFFTs plans (`p * x`, `mul!`, `inv`, `\`). `fft`, `plan_fft`
# and the other functions here are FFTL's own, exported under FFTW.jl's names; the methods that
# make AbstractFFTs's generic functions reach FFTL are in src/abstractffts.jl.

const FFTLFloat = Union{Float32,Float64}

# The thread default for new plans: set_num_threads(n) sets it (the drop-in for
# FFTW.set_num_threads); 0 means Threads.nthreads().
const DEFAULT_THREADS = Ref(0)
plan_threads() = DEFAULT_THREADS[] == 0 ? Threads.nthreads() : DEFAULT_THREADS[]
"""
    FFTL.set_num_threads(n)

Default number of threads for the plans made afterwards (`threads` keyword not given), as
`FFTW.set_num_threads`. Without a call, plans use `Threads.nthreads()`.
"""
set_num_threads(n::Integer) = (DEFAULT_THREADS[] = Int(n); nothing)

# The planning flags of FFTW.jl's interface, accepted and ignored: an FFTL plan does not
# depend on measurements made while planning, so there is nothing for them to select.
"""
    FFTL.ESTIMATE, FFTL.MEASURE, FFTL.PATIENT, FFTL.EXHAUSTIVE

Values for the `flags` keyword of the plan functions, accepted for FFTW.jl compatibility.
They have no effect: an FFTL plan does not depend on measurements made while planning.
"""
const ESTIMATE = UInt32(1 << 0)
const MEASURE = UInt32(1 << 1)
const PATIENT = UInt32(1 << 2)
const EXHAUSTIVE = UInt32(1 << 3)

# The FFTW-style keywords: num_threads maps to threads, flags and timelimit are accepted and
# ignored (documented); the remaining keywords go to the plan constructors.
planthreads(threads, num_threads) =
  num_threads !== nothing ? Int(num_threads) : threads !== nothing ? Int(threads) : plan_threads()

# The transformed dimensions: sorted, without duplicates, each within 1:N (an integer is one
# dimension). The message is a literal: the run-time plans are compiled ahead of time.
function normregion(region, N::Int)
  reg = sort!(unique!(collect(Int, region isa Integer ? (region,) : region)))
  all(d -> 1 <= d <= N, reg) || throw(ArgumentError("region is not within the array dimensions"))
  reg
end

# The dimensions of a real transform: the halved dimension first (the first entry of `region`, as
# in AbstractFFTs), then the others sorted.
function realregion(region, N::Int)
  reg = normregion(region, N)
  isempty(reg) && return reg
  d1 = Int(first(region))
  deleteat!(reg, searchsortedfirst(reg, d1))
  pushfirst!(reg, d1)
end

"""
    FFTLPlan{T,N}

Plan for the complex DFT of `N`-dimensional arrays of size `sz` along the dimensions `region`,
with sign `σ` (-1 forward, +1 backward, unnormalised). The dimensions are transformed one after
the other, each by a kernel that handles all lanes of the dimension (see kernels.jl).
"""
mutable struct FFTLPlan{T<:FFTLFloat,N,D,Ks<:Tuple} <: AbstractFFTs.Plan{Complex{T}}
  sz::NTuple{N,Int}
  region::NTuple{D,Int}
  σ::Int
  kernels::Ks
  work1::Vector{Complex{T}}
  work2::Vector{Complex{T}}
  nthreads::Int
  tbuf::Vector{Vector{Complex{T}}}     # two work buffers per thread
  pinv::AbstractFFTs.Plan{Complex{T}}
  FFTLPlan{T,N,D,Ks}(sz, region, σ, kernels, w1, w2, nt, tbuf) where {T,N,D,Ks} =
    new{T,N,D,Ks}(sz, region, σ, kernels, w1, w2, nt, tbuf)
end

function FFTLPlan{T}(sz::NTuple{N,Int}, region, σ::Int; threads::Integer = Threads.nthreads()) where {T<:FFTLFloat,N}
  reg = Tuple(normregion(region, N))
  nt = check_plan(sz, σ, threads)
  # dimensions with the same length and stride class share the kernel; a single long contiguous
  # transform on several threads uses the four-step algorithm
  cache = Dict{Tuple{Int,Int},Kernel{T}}()
  function dim_kernel(d)
    fourstep_dim(T, sz, d, nt) && return FourStep{T}(sz[d], σ, nt)
    composite_mt_dim(T, sz, d, nt) && return CompositeMT{T}(sz[d], σ, nt)
    resample_mt_dim(sz, d, nt) && return line_mt(T, sz[d], σ, nt)
    S, _ = dim_extent(sz, d)
    lines_mt_dim(sz, d, nt) && return LinesMT{T}(sz[d], σ, S, nt)
    get!(() -> kernel(T, sz[d], σ, S), cache, (sz[d], S > LARGE_STRIDE || !smooth(sz[d]) ? S : 0))
  end
  kernels = Tuple(dim_kernel(d) for d in reg)
  nwork, ntwork = work_sizes(sz, reg, nt)
  tbuf = thread_buffers(T, ntwork, 2nt)
  FFTLPlan{T,N,length(reg),typeof(kernels)}(sz, reg, σ, kernels, Vector{Complex{T}}(undef, nwork),
                                            Vector{Complex{T}}(undef, nwork), nt, tbuf)
end

Base.size(p::FFTLPlan) = p.sz
Base.ndims(::FFTLPlan{T,N}) where {T,N} = N
AbstractFFTs.fftdims(p::FFTLPlan) = p.region
AbstractFFTs.AdjointStyle(::FFTLPlan) = AbstractFFTs.FFTAdjointStyle()

function Base.show(io::IO, p::FFTLPlan{T}) where {T}
  dir = p.σ == -1 ? "forward" : "backward"
  print(io, "FFTL $dir plan for $(join(p.sz, "×")) Complex{$T}, dims $(p.region)")
end

function Base.show(io::IO, ::MIME"text/plain", p::FFTLPlan{T}) where {T}
  show(io, p)
  for (d, k) in zip(p.region, p.kernels)
    print(io, "\n  dim $d: ")
    k isa RChain && print(io, "radices ", radix_tuple(k))
    k isa Resample && print(io, "resampled, grid length ", k.fwd.n)
    k isa Bluestein && print(io, "Bluestein, convolution length ", length(k.buf))
    k isa Composite && print(io, "chain of length ", k.s, ", ", leftover_name(k.rs), " of length ", k.q, ", grid length ", grid_size(k.rs))
    k isa CompositeMT && print(io, "chain of length ", k.s, ", ", leftover_name(k.rss[1]), " of length ", k.q, " on threads, grid length ", grid_size(k.rss[1]))
    k isa LinesMT && print(io, "one kernel per thread, blocks of ", k.B, " lines")
    k isa ResampleMT && print(io, "resampled on threads, grid length ", k.fwd.n)
    k isa BluesteinMT && print(io, "Bluestein on threads, convolution length ", k.fwd.n)
    k isa FourStep && print(io, "four-step $(k.n1) × $(k.n2), radices ", radix_tuple(k.k1), " and ", radix_tuple(k.k2))
  end
end
radix_tuple(k::RChain) = Tuple(k.rs)
leftover_name(k) = k isa Bluestein ? "Bluestein DFT" : "resampled DFT"

check_size(p, x) = size(x) == p.sz ||
  throw(DimensionMismatch("plan for size $(p.sz) applied to an array of size $(size(x))"))

# Dimensions one after the other; the tuple of kernels is peeled so that each call is static.
# Dimensions 1 and 2 are fused per plane when a plane fits in cache (`run_planes!`).
function apply_dims!(y::StridedArray{Complex{T}}, x::StridedArray{Complex{T}}, p::FFTLPlan{T}, ks::Tuple, ds::Tuple) where {T}
  isempty(ks) && return nothing
  if length(ks) >= 2 && ds[1] == 1 && ds[2] == 2 && ks[1] isa RChain && ks[2] isa RChain
    n1, n2 = p.sz[1], p.sz[2]
    outer = dim_extent(p.sz, 2)[2]
    if fuse_planes(n1, n2, outer, p.nthreads)
      GC.@preserve x y p run_planes!(Ptr{T}(pointer(y)), Ptr{T}(pointer(x)), p, ks[1], ks[2], n1, n2, outer)
      return apply_dims!(y, y, p, Base.tail(Base.tail(ks)), Base.tail(Base.tail(ds)))
    end
  end
  k, d = first(ks), first(ds)
  S, outer = dim_extent(p.sz, d)
  n = p.sz[d]
  GC.@preserve x y p run_dim!(Ptr{T}(pointer(y)), Ptr{T}(pointer(x)), p, k, S, n, outer)
  apply_dims!(y, y, p, Base.tail(ks), Base.tail(ds))
end

function LinearAlgebra.mul!(y::Array{Complex{T},N}, p::FFTLPlan{T,N}, x::Array{Complex{T},N}) where {T,N}
  check_size(p, x); check_size(p, y)
  isempty(p.region) && return copyto!(y, x)
  apply_dims!(y, x, p, p.kernels, p.region)
  y
end

# Contiguous views can use the same fused and threaded passes as dense arrays.
function dense_layout(x::StridedArray)
  s = 1
  for d in 1:ndims(x)
    size(x, d) == 1 || stride(x, d) == s || return false
    s *= size(x, d)
  end
  true
end

function LinearAlgebra.mul!(y::StridedArray{Complex{T},N}, p::FFTLPlan{T,N}, x::StridedArray{Complex{T},N}) where {T,N}
  check_size(p, x); check_size(p, y)
  isempty(p.region) && return copyto!(y, x)
  if dense_layout(x) && dense_layout(y)
    apply_dims!(y, x, p, p.kernels, p.region)
  else
    apply_strided_dims!(y, x, p, p.kernels, p.region)
  end
  y
end

# Keep the output identity visible to inference through normalisation as well (Julia 1.10).
function LinearAlgebra.mul!(y::StridedArray{Complex{T},N},
                            p::AbstractFFTs.ScaledPlan{<:Any,<:FFTLPlan{T,N}},
                            x::StridedArray{Complex{T},N}) where {T,N}
  mul!(y, p.p, x)
  LinearAlgebra.lmul!(p.scale, y)
  y
end

function apply_strided_dims!(y, x, p::FFTLPlan{T}, ks::Tuple, ds::Tuple) where {T}
  isempty(ks) && return nothing
  GC.@preserve x y p run_strided_dim!(Ptr{T}(pointer(y)), Ptr{T}(pointer(x)), p,
                                     first(ks), first(ds), strides(y), strides(x))
  apply_strided_dims!(y, y, p, Base.tail(ks), Base.tail(ds))
end

# As in PassPlan, merge contiguous leading dimensions into lanes, but require contiguity in
# both operands. Remaining dimensions are batch groups; their offsets use independent strides.
function strided_lanes(sz, sx, sy, d)
  lanes = 1; m = 0
  for j in 1:d-1
    (sz[j] == 1 || sx[j] == sy[j] == lanes) || break
    lanes *= sz[j]; m = j
  end
  lanes, m
end

function run_strided_dim!(py::Ptr{T}, px::Ptr{T}, p, k::Kernel{T}, d::Int,
                          sy::NTuple{N,Int}, sx::NTuple{N,Int}) where {T,N}
  n = p.sz[d]
  lanes, m = strided_lanes(p.sz, sx, sy, d)
  groups = CartesianIndices(ntuple(j -> j <= m || j == d ? 1 : p.sz[j], N))
  # LinesMT owns a kernel and buffers per task; a composite kernel holds at most k.B lanes.
  nt = k isa LinesMT ? min(p.nthreads, length(k.kernels)) :
       k isa RChain && threaded(lanes, n, length(groups), p.nthreads) &&
       length(p.tbuf[1]) >= n ? p.nthreads : 1
  nw = nt == 1 ? length(p.work1) : length(p.tbuf[1])
  B = k isa LinesMT ? min(lanes, k.B) : min(lanes, lane_block(lanes, n, nt), nw ÷ n)
  nb = cld(lanes, B); CT = 2sizeof(T)
  parallel_items(length(groups) * nb, nt) do c, it
    local g, b; g, b = divrem(it, nb)
    local I = groups[g + 1]; local i0 = b * B
    local ox = i0; local oy = i0
    for j in 1:N
      ox += (I[j] - 1) * sx[j]
      oy += (I[j] - 1) * sy[j]
    end
    local line = k isa LinesMT ? k.kernels[c] : k
    local pw1 = cptr(k isa LinesMT ? k.tbuf[2c-1] : nt == 1 ? p.work1 : p.tbuf[2c-1])
    local pw2 = cptr(k isa LinesMT ? k.tbuf[2c] : nt == 1 ? p.work2 : p.tbuf[2c])
    if k isa LinesMT && line isa Composite && B == 1 && sx[d] != 1 && length(p.tbuf[1]) >= n
      # Packing one line lets the composite's first stage run in blocks instead of one tiny
      # transform per leftover element. LinesMT uses its own scratch, leaving p.tbuf available.
      local w = p.tbuf[2c-1]; local cx = Ptr{Complex{T}}(px + ox * CT)
      @inbounds for j in 1:n
        w[j] = unsafe_load(cx, 1 + (j - 1) * sx[d])
      end
      run_lanes!(py + oy * CT, cptr(w), pw1, pw2, line, 1, sy[d], 1)
    elseif B == 1 && sx[d] == sy[d] == 1
      run!(py + oy * CT, px + ox * CT, pw1, pw2, line, 1)
    else
      run_lanes!(py + oy * CT, px + ox * CT, pw1, pw2, line, sx[d], sy[d], min(B, lanes - i0))
    end
  end
  nothing
end

# These kernels represent a single long line and own their transform buffers. Reuse the plan's
# serial workspace to gather/scatter only when that line is not contiguous.
function run_strided_dim!(py::Ptr{T}, px::Ptr{T}, p, k::Union{FourStep{T},ResampleMT{T},BluesteinMT{T},CompositeMT{T}},
                          d::Int, sy::NTuple{N,Int}, sx::NTuple{N,Int}) where {T,N}
  n = p.sz[d]
  if sx[d] == sy[d] == 1
    return run_dim!(py, px, p, k, 1, n, 1)
  end
  cx = Ptr{Complex{T}}(px); cy = Ptr{Complex{T}}(py)
  @inbounds for j in 1:n
    p.work1[j] = unsafe_load(cx, 1 + (j - 1) * sx[d])
  end
  run_dim!(cptr(p.work2), cptr(p.work1), p, k, 1, n, 1)
  @inbounds for j in 1:n
    unsafe_store!(cy, p.work2[j], 1 + (j - 1) * sy[d])
  end
  nothing
end

function LinearAlgebra.mul!(y::AbstractArray{Complex{T},N}, p::FFTLPlan{T,N}, x::AbstractArray{Complex{T},N}) where {T,N}
  check_size(p, x); check_size(p, y)
  copyto!(y, mul!(Array{Complex{T},N}(undef, p.sz), p, Array{Complex{T},N}(x)))
end

Base.:*(p::FFTLPlan{T,N}, x::StridedArray{Complex{T},N}) where {T,N} =
  mul!(Array{Complex{T},N}(undef, p.sz), p, x)

Base.:*(p::FFTLPlan{T,N}, x::AbstractArray{<:Number,N}) where {T,N} =
  mul!(Array{Complex{T},N}(undef, p.sz), p, convert(Array{Complex{T},N}, x))

AbstractFFTs.plan_inv(p::FFTLPlan{T}) where {T} =
  AbstractFFTs.ScaledPlan(FFTLPlan{T}(p.sz, p.region, -p.σ; threads = p.nthreads),
                          AbstractFFTs.normalization(T, p.sz, p.region))

"""
    plan_fft(x::AbstractArray, region = 1:ndims(x); threads, num_threads, flags, timelimit)
    plan_bfft(x, region = 1:ndims(x); …), plan_ifft(x, region = 1:ndims(x); …)

Plans for the forward, unnormalised backward and normalised inverse DFT along the dimensions
`region` of arrays like `x`. Float32 and Float64 (real or complex) use the SIMD kernels, and
transforms large enough to profit run on up to `threads` threads (default: the value of
[`FFTL.set_num_threads`](@ref), else `Threads.nthreads()`; `num_threads` is a synonym).
`flags` and `timelimit` are accepted for FFTW.jl compatibility and have no effect: FFTL does
not measure while planning. Other floating-point types (BigFloat, Double64, Float128, …) are
transformed in their own precision by a generic, single-threaded path; Float16, integers and
other numbers are converted to ComplexF64.

Accuracy: the largest error over the largest output is a few ε of the element type for lengths
whose prime factors are at most 73. The part of a length made of larger primes is resampled:
up to about 25 ε in Float64 (2–4 ε with the preference [`FFTL.FLOAT64_LARGE_PRIMES`](@ref) set
to `"bluestein"`, at 1.1–1.6 times the time) and 2.5 ε in Float32.
"""
function plan_fft(x::AbstractArray, region = 1:ndims(x); threads = nothing, num_threads = nothing,
                  flags = nothing, timelimit = nothing, kw...)
  generic_float(elreal(x)) && return GPlan{elreal(x)}(size(x), region, -1)
  FFTLPlan{plan_type(x)}(size(x), region, -1; threads = planthreads(threads, num_threads), kw...)
end
function plan_bfft(x::AbstractArray, region = 1:ndims(x); threads = nothing, num_threads = nothing,
                   flags = nothing, timelimit = nothing, kw...)
  generic_float(elreal(x)) && return GPlan{elreal(x)}(size(x), region, 1)
  FFTLPlan{plan_type(x)}(size(x), region, 1; threads = planthreads(threads, num_threads), kw...)
end
# the normalisation over the plan's dimensions (the region without duplicates)
function plan_ifft(x::AbstractArray, region = 1:ndims(x); kw...)
  p = plan_bfft(x, region; kw...)
  AbstractFFTs.ScaledPlan(p, AbstractFFTs.normalization(generic_float(elreal(x)) ? elreal(x) : plan_type(x), size(x), AbstractFFTs.fftdims(p)))
end

elreal(x::AbstractArray) = real(eltype(x))

plan_type(::AbstractArray{Complex{T}}) where {T<:FFTLFloat} = T
plan_type(::AbstractArray{T}) where {T<:FFTLFloat} = T
plan_type(::AbstractArray) = Float64

"""
    fft(x, region = 1:ndims(x))

Forward DFT of `x` along `region` (all dimensions by default), unnormalised. Equal to
`plan_fft(x, region) * x`.
"""
fft(x::AbstractArray, region = 1:ndims(x)) = plan_fft(x, region) * x

"""
    bfft(x, region = 1:ndims(x))

Backward DFT along `region`, unnormalised: applying `bfft` to `fft(x)` multiplies `x` by the
number of transformed elements.
"""
bfft(x::AbstractArray, region = 1:ndims(x)) = plan_bfft(x, region) * x

"""
    ifft(x, region = 1:ndims(x))

Normalised inverse DFT along `region`: `ifft(fft(x)) ≈ x`.
"""
ifft(x::AbstractArray, region = 1:ndims(x)) = plan_ifft(x, region) * x

"""
    InplacePlan(p)

A plan that applies `p` in place: `q * x` overwrites `x` and returns it, as FFTW.jl's in-place
plans do. Returned by `plan_fft!`, `plan_bfft!`, `plan_ifft!`, `plan_r2r!`, `plan_dct!` and
`plan_idct!`.

The GPU plans (KernelAbstractions: complex, and real-to-real of real arrays) cannot run with their
output on their input. Their in-place plan writes an output array that it makes at its first call
and keeps for the next ones, and copies it back. The kept array has the size of `x`, and the
inverse plan (`inv(q)`) keeps its own. As with the plans' own buffers, one such plan should not
run on two tasks at once. An `x` of another array type than `similar(x)` returns (a view, a
reshaped array) gets a new output array per call. Other plans that cannot run in place make a
new output array per call.
"""
mutable struct InplacePlan{T,P<:AbstractFFTs.Plan{T}} <: AbstractFFTs.Plan{T}
  p::P
  # the output array kept for `p` (GPU plans, see inplace_reuse!), or nothing. Its type is known
  # at the first call only; the one dynamic dispatch per call costs little next to a GPU launch.
  out::Any
  pinv::AbstractFFTs.Plan{T}
  InplacePlan(p::AbstractFFTs.Plan{T}) where {T} = new{T,typeof(p)}(p, nothing)
end

Base.size(q::InplacePlan) = size(q.p)
Base.ndims(q::InplacePlan) = ndims(q.p)
AbstractFFTs.fftdims(q::InplacePlan) = AbstractFFTs.fftdims(q.p)
AbstractFFTs.plan_inv(q::InplacePlan) = InplacePlan(inv(q.p))
LinearAlgebra.mul!(y::AbstractArray, q::InplacePlan, x::AbstractArray) = mul!(y, q.p, x)
Base.:*(q::InplacePlan, x::AbstractArray) = inplace!(q.p, x, q)
Base.show(io::IO, q::InplacePlan) = (print(io, "in-place "); show(io, q.p))

# The complex CPU plans may run with y === x: every pass loads a line before it stores it.
# Other plans go through a temporary.
inplace!(p::Union{FFTLPlan{T},AbstractFFTs.ScaledPlan{<:Any,<:FFTLPlan{T}}}, x::StridedArray{Complex{T}}) where {T} = mul!(x, p, x)
inplace!(p::AbstractFFTs.Plan, x::AbstractArray) = copyto!(x, p * x)
# with the InplacePlan q: plans of the extensions that keep their output array in q add methods
inplace!(p::AbstractFFTs.Plan, x::AbstractArray, q::InplacePlan) = inplace!(p, x)

# Output array kept in q: a GPU plan that writes a new device array per call spends more on the
# allocation than on the transform. The array is made again when x changes its type or size.
function inplace_reuse!(p::AbstractFFTs.Plan, x::AbstractArray, q::InplacePlan)
  y = q.out
  if !(y isa typeof(x) && size(y) == size(x))
    y = similar(x)
    q.out = y
  end
  mul!(y, p, x)
  copyto!(x, y)
  return x
end

"""
    plan_fft!(x, region = 1:ndims(x); …), plan_bfft!, plan_ifft!
    fft!(x, region = 1:ndims(x)), bfft!, ifft!

In-place forms: the plans overwrite the array they are applied to with `p * x`, and `fft!`,
`bfft!` and `ifft!` overwrite `x`. Keywords as for [`plan_fft`](@ref).
"""
plan_fft!(x::AbstractArray{<:Complex}, region = 1:ndims(x); kw...) = InplacePlan(plan_fft(x, region; kw...))
plan_bfft!(x::AbstractArray{<:Complex}, region = 1:ndims(x); kw...) = InplacePlan(plan_bfft(x, region; kw...))
plan_ifft!(x::AbstractArray{<:Complex}, region = 1:ndims(x); kw...) = InplacePlan(plan_ifft(x, region; kw...))
fft!(x::AbstractArray{<:Complex}, region = 1:ndims(x)) = plan_fft!(x, region) * x
bfft!(x::AbstractArray{<:Complex}, region = 1:ndims(x)) = plan_bfft!(x, region) * x
ifft!(x::AbstractArray{<:Complex}, region = 1:ndims(x)) = plan_ifft!(x, region) * x
