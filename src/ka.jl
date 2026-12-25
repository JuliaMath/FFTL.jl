# Scalar versions of the codelet operations (complexvec.jl works on SIMD vectors): the generated
# codelets run unchanged on scalar Complex values, as in the KernelAbstractions extension.
@inline fcadd90(a::Complex{T}, b::Complex{T}) where {T} = Complex(real(a) - imag(b), imag(a) + real(b))
@inline fcadd270(a::Complex{T}, b::Complex{T}) where {T} = Complex(real(a) + imag(b), imag(a) - real(b))
@inline ccmul(a::Complex{T}, w::Complex{T}) where {T} =
  Complex(muladd(real(a), real(w), -imag(a) * imag(w)), muladd(real(a), imag(w), imag(a) * real(w)))
@inline cconst(::Type{Complex{T}}, re, im) where {T} = Complex{T}(re, im)

"""
    FFTL.itembase(a, o, len)

How the GPU kernels of real transforms (`plan_ka_rfft`, `plan_ka_brfft`, `plan_ka_r2r`) read
their input and write their output where they turn real lines into complex ones and back. The
lines along the transformed dimension `d` of an array of size `dims` form batch items: item `o`
(0-based) is the block of `len = prod(dims[1:d])` elements at linear indices `o len` to
`o len + len - 1`. A kernel asks `itembase(a, o, len)` once for each item it reads or writes
and then reaches element `r` of the item (0-based, linear index `o len + r`) through
`loaditem(a, b, r)` and `storeitem!(a, b, r, v)`, `b` being what `itembase` returned. The
defaults are `b = o len`, `a[b + r + 1]` and `a[b + r + 1] = v`. An array type can define them to
lay the items out its own way, for example to find an item's place in a table once rather
than for every element. Such an array still needs linear `getindex` and `setindex!`: the
kernels that do not cross between real and complex lines (and plans whose hooks do not fit a
workgroup) use them. The arguments `o`, `len` and `r` are `Int32`.

These three methods are internal, not public: an array type can add methods to them, but they
may change in any release.
"""
@inline itembase(a, o, len) = o * len

"""
    FFTL.loaditem(a, b, r)

Element `r` of the batch item of `a` whose base is `b`; see [`FFTL.itembase`](@ref).
"""
@inline loaditem(a, b, r) = @inbounds a[b + r + one(r)]

"""
    FFTL.storeitem!(a, b, r, v)

Store `v` as element `r` of the batch item of `a` whose base is `b`; see [`FFTL.itembase`](@ref).
"""
@inline storeitem!(a, b, r, v) = (@inbounds a[b + r + one(r)] = v; nothing)

"""
    plan_ka(backend, T, dims, σ; region = 1:length(dims), gmax = 64, radices = nothing, buffers = true, lines = nothing)

DFT plan (σ = -1 forward, +1 unnormalised backward) for arrays of size `dims` with element type
`Complex{T}` on a KernelAbstractions `backend` (Metal, CUDA, ROCm, oneAPI, CPU), along the
dimensions `region`. `T` is `Float32`, `Float64` or another isbits floating-point type other
than `Float16` (for example a double-word type, computed to its own precision). Requires
`using KernelAbstractions`; with a GPU package loaded, `FFTL.plan_fft(x)` etc. return these
plans for GPU arrays. Apply with `p * x` or `mul!(y, p, x)`
(`y !== x`); kernels are queued on the backend without synchronization.

With `buffers = false` the plan allocates no device memory for intermediate results: each call
passes a scratch array, `mul!(y, p, x, scratch)`, with at least [`scratch_size(p)`](@ref
scratch_size) elements of type `Complex{T}`. Plans that never run at the same time can share one
scratch array (for example a forward and a backward plan).

`lines` (experimental: the form may change, and the CPU plans do not take it yet) restricts a
plan along one dimension `d` (`region = d`) to some of its lines: one entry
per other dimension, in order, each `Colon()` (all), a `UnitRange` or a tuple of two
`UnitRange`s (for example a periodic wrap `(1:a, n-b+1:n)`). `mul!(y, p, x)` transforms the
lines whose indices lie in these ranges and leaves the other values of `y` unchanged. The cost
is that of the selected lines.
"""
function plan_ka end

"""
    scratch_size(p)

Number of `Complex{T}` elements of the scratch array that a GPU plan made with `buffers = false`
needs per call (`mul!(y, p, x, scratch)`); 0 for plans with their own buffers. Any dense device
array of that element type with at least this many elements will do; its contents are
overwritten.
"""
function scratch_size end

"""
    plan_ka_rfft(backend, T, dims; region = 1:length(dims), buffers = true)
    plan_ka_brfft(backend, T, dims; region = 1:length(dims), buffers = true)
    plan_ka_r2r(backend, T, dims, kinds; region = 1:length(dims))

Real-input forward DFT (half spectrum along `region[1]`), its unnormalised inverse (`dims` is
the size of the real array in both) and real-to-real transforms (one `R2RKind` per dimension) on
a KernelAbstractions `backend`. Requires `using KernelAbstractions`; with a GPU package loaded,
`FFTL.plan_rfft`, `plan_brfft`, `plan_irfft` and `plan_r2r` return these plans for GPU arrays.
`buffers = false` works as for [`plan_ka`](@ref) (r2c and c2r plans): the scratch array has
element type `Complex{T}`.
"""
function plan_ka_rfft end
function plan_ka_brfft end
function plan_ka_r2r end
