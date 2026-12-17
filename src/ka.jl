# Scalar versions of the codelet operations (complexvec.jl works on SIMD vectors): the generated
# codelets run unchanged on scalar Complex values, as in the KernelAbstractions extension.
@inline fcadd90(a::Complex{T}, b::Complex{T}) where {T} = Complex(real(a) - imag(b), imag(a) + real(b))
@inline fcadd270(a::Complex{T}, b::Complex{T}) where {T} = Complex(real(a) + imag(b), imag(a) - real(b))
@inline ccmul(a::Complex{T}, w::Complex{T}) where {T} =
  Complex(muladd(real(a), real(w), -imag(a) * imag(w)), muladd(real(a), imag(w), imag(a) * real(w)))
@inline cconst(::Type{Complex{T}}, re, im) where {T} = Complex{T}(re, im)

"""
    double_word(T)

`F` if values of the floating-point type `T` are the unevaluated sum `hi + lo` of two values of
the hardware type `F` (`Float32` or `Float64`) with `|lo| ≤ ulp(hi)/2`, else `nothing` (the
default). Such double-word types, for example MultiFloats.jl's `Float32x2`, give about twice the
precision of `F` on GPUs that lack a wider type. The package that defines the type opts in by
adding methods to `double_word`, [`dw_limbs`](@ref) and [`dw_value`](@ref); FFTL does not depend
on any such package. MultiFloats.jl's `MultiFloat{F,2}` (`Float32x2`, `Float64x2`) has them through
a package extension of FFTL, loaded with MultiFloats.

With these methods the GPU kernels ([`plan_ka`](@ref)) of `Complex{T}` compute on the limbs: sums
and products keep an unnormalized pair (hi, lo) whose low limb collects the rounding errors, and
the pair is normalized once per butterfly output. The operations of `T` are used only outside the
butterflies (Bluestein's chirps, the hooks of real transforms) and in stages of radix 23 to 31
that share a pass with other stages. Without these methods, the kernels compute with `T`'s own
arithmetic.
"""
double_word(::Type) = nothing

"""
    dw_limbs(x)

The limbs `(hi, lo)` of a value `x` of a double-word type `T` (see [`double_word`](@ref)): two
values of `double_word(T)` with `hi + lo == x`.
"""
function dw_limbs end

"""
    dw_value(T, hi, lo)

The value `hi + lo` of the double-word type `T` from its normalized limbs (`hi == hi + lo` in
`double_word(T)`), without further rounding (see [`double_word`](@ref)).
"""
function dw_value end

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
