# GPU

With [KernelAbstractions.jl](https://github.com/JuliaGPU/KernelAbstractions.jl) and a GPU package
loaded, the same functions accept GPU arrays. The example needs a GPU, so it is shown but not
run during the documentation build. Some GPU packages, Metal.jl among them, export
AbstractFFTs's `fft`, `plan_fft`, …, which are different functions from FFTL's. With such a
package loaded, an unqualified `fft` is ambiguous, so the example writes `FFTL.fft`.

```julia
using FFTL, Metal, KernelAbstractions, LinearAlgebra  # or CUDA, AMDGPU, oneAPI

xd = MtlArray(randn(ComplexF32, 1024, 1024))
yd = FFTL.fft(xd)                      # a new GPU array
p = FFTL.plan_fft(xd, 2)               # plan along dimension 2
yd2 = similar(xd)
mul!(yd2, p, xd)                       # out of place: yd2 !== xd

Rd = FFTL.rfft(MtlArray(randn(Float32, 1024, 1024)))
```

## What to expect

- **Out of place.** GPU transforms write into a new array. `mul!(y, p, x)` needs `y !== x`.
- **Asynchronous.** Kernels are queued on the device without waiting. Copying a result to the
  host waits for them. For timing, call `KernelAbstractions.synchronize(backend)` before reading
  the clock.
- **Threads are ignored.** The device runs the parallelism.
- **Plans cost memory.** A plan holds one or two buffers of the array's size on the device
  (two where the intermediate results use the padded layout, on Apple GPUs from half the
  system level cache on). Plans made with `buffers = false` hold none, see below. An in-place
  plan (`plan_fft!` & co.) also keeps one output array of the array's size from its first call;
  its inverse keeps its own.
- **Plans compile.** Making a plan for a new size generates and compiles its kernels. Make plans
  once and keep them, as on the CPU.
- **Element types.** `Float32` and `Float64` where the device supports `Float64`. Complex
  transforms are the tuned path. Other floating-point types run in the same kernels, see
  [Double-word and other floating-point types](@ref).

## What is tuned

Complex transforms use multi-stage kernels. Each kernel computes one pass of a large radix (up to
4096 points) in workgroup memory, and a transform is one to five passes per dimension. Pass and
workgroup sizes are tuned on an Apple M1 Max: there, `Float32` transforms were faster than
Metal.jl's FFT in nearly all measured cases. The CUDA path is tuned and measured on an NVIDIA RTX A6000 against cuFFT and VkFFT
([Benchmarks](@ref "Benchmarks")).

Real transforms (`rfft`, `irfft`, `brfft`) compute the half spectrum through a complex transform
of half the length, with the pre- and post-processing inside its first and last pass. Odd lengths
put two real lines into one complex line, a complex DFT of length ``n`` per pair.

The real-to-real kinds are reduced to complex DFTs: of half the length for DCT-II to DCT-IV and
DST-II to DST-IV of even length, of length ``n - 1`` for DCT-I and ``n + 1`` for DST-I, mostly
with the extra steps inside the passes. On CUDA, a DCT-I whose length ``n - 1`` has a prime factor
above 31 takes a four-step DFT instead of Bluestein's algorithm (the pass radices stop at 31).
DCT-II and DST-II of odd length take one complex DFT of length ``n`` per two lines; odd lengths of
the other kinds take a complex DFT of length ``2n``, the Hartley and halfcomplex kinds one of length ``n``.

Lengths with a prime factor above 31: a prime whose ``p - 1`` has prime factors up to 13 runs
Rader's algorithm in one kernel per dimension, other lengths Bluestein's algorithm (one kernel
when the convolution fits one pass). Odd real transforms of such lengths do the packing of the
real lines inside that kernel. DCT-II and DST-II are the
most tuned of them; for the other kinds the speed relative to VkFFT depends on the kind and the
size, from faster to several times slower.

Other GPUs run through the same code. They are not tuned, and AMD and Intel GPUs have not been
tested.

## Sharing one scratch array between plans

With `buffers = false` a plan allocates no device memory for intermediate results. Each call
passes a scratch array instead, and plans that never run at the same time can share it:

```julia
pf = FFTL.plan_fft(xd; buffers = false)
pb = FFTL.plan_bfft(xd; buffers = false)
scratch = similar(xd, max(FFTL.scratch_size(pf), FFTL.scratch_size(pb)))
mul!(yd, pf, xd, scratch)
mul!(xd, pb, yd, scratch)
```

The scratch array is any dense device array of element type `Complex{T}` with at least
`FFTL.scratch_size(p)` elements, also a larger one that holds other data between the calls. r2c
and c2r plans (`plan_rfft`, `plan_brfft`, `plan_ka_rfft`, `plan_ka_brfft`) take the same keyword
and a complex scratch array.

## Transforming selected lines

!!! warning "Experimental"
    The `lines` keyword may still change, and the CPU plans do not take it yet.

`lines` restricts a plan along one dimension to the lines whose indices in the other
dimensions lie in given ranges. Each other dimension takes `Colon()`, a range, or a pair of
ranges for a periodic wrap. A pruned three-dimensional transform, for example of an oversampled
grid whose nonzero values lie in a box of half the size around the corners, transforms one
quarter of the lines along the first dimension, half along the second and all along the
third:

```julia
n = 256; k = 128; w = (1:k ÷ 2, n - k ÷ 2 + 1:n)
p1 = FFTL.plan_fft(xd, 1; lines = (w, w))   # xd of size (n, n, n)
p2 = FFTL.plan_fft(xd, 2; lines = (:, w))
p3 = FFTL.plan_fft(xd, 3)
mul!(t1, p1, xd); mul!(t2, p2, t1); mul!(yd, p3, t2)
```

The values of the output outside the selected lines stay as they were. The passes run on the
selected lines only, at the speed of a contiguous array of their size. `lines` works with complex
plans along one dimension.

## Double-word and other floating-point types

Apple GPUs have no `Float64`. A double-word type stores a value as the unevaluated sum of two
`Float32` values, and so gives about 48 bits with `Float32` arithmetic only. FFTL's GPU plans take
such types, for example `Float32x2` and `Float32x3` of
[MultiFloats.jl](https://github.com/dzhang314/MultiFloats.jl), and any other isbits
floating-point type of FFTL's generic path:

```julia
using FFTL, Metal, MultiFloats

x = randn(ComplexF64, 128, 128, 128)
xd = MtlArray(Complex{Float32x2}.(x))   # converted on the host
p = FFTL.plan_fft(xd)
yd = p * xd
```

- **Accuracy.** The twiddle tables and the constants of the kernels are computed beyond
  `Float64` when the plan is made, so the error is that of the type: with `Float32x2`
  ``3.6 \cdot 10^{-15}`` to ``1.2 \cdot 10^{-14}``, with `Float32x3` about ``2 \cdot 10^{-22}``
  (relative 2-norm, complex, real and real-to-real transforms, on an Apple M4 Max).
- **Speed.** These types do several `Float32` operations per operation and move more bytes: with
  `Float32x2` a transform took 2.1 to 5.4 times as long as in `Float32`, with `Float32x3` 5.6 to
  17 times (M4 Max, 64³ to 4096² and 2²⁰ points). At these sizes, `Float32x2` on the GPU was
  faster than the `Float64` transform on all CPU threads of the same machine. Their local
  Stockham chains use radices up to 4 and no radix 9 (see [Design decisions](@ref "GPU: other floating-point element types")).
- **Plan time.** Comparable to `Float32` for grids; long lines take up to a few tenths of a
  second (r2c of 2²²: 0.16 s).
- **Requirements.** The type is isbits, has a method of `precision` and converts from
  `BigFloat` on the host. For types of at most 106 bits, a conversion from `Float64`, if there
  is one, gives faster tables. The arithmetic of the type (`+`, `-`, `*`, `muladd`) must compile for
  the device, and on Apple GPUs it must not use `Float64`.
- **Limits.** Lengths that take Rader's algorithm in `Float32` take Bluestein's. On CUDA these
  plans use KernelAbstractions' launches instead of the raw kernels; this path is not measured
  on CUDA. ROCm and oneAPI are not tested; there the plans of these types count on 32 KB of
  workgroup memory. Making a plan computes its tables in `BigFloat` inside `setprecision`. On
  Julia 1.10 this sets the `BigFloat` precision of all tasks while the plan is made; from Julia
  1.11 on, it sets the precision of the planning task only.

## Arrays of other types

A plan also transforms arrays of other types than the ones it was made for, as long as they hold
their elements on the same device: wrappers of device arrays, or arrays that keep their elements
somewhere else in memory. The kernels reach them through linear `getindex` and `setindex!`, so
such an array type needs `IndexLinear()` indexing and an `Adapt.adapt_structure` method, like
any other kernel argument. On CUDA, a plan compiles its kernels for each new combination of
argument types, on the first call with it.

This array keeps the columns of a matrix at places that a table of starts gives, for example
segments of one long vector:

```julia
import Adapt
struct Columns{T,D,I} <: AbstractArray{T,2}
  data::D       # the elements, column after column, in any order and with gaps
  starts::I     # column j starts after element starts[j] of data (0-based)
  n::Int32; m::Int32
end
Columns(data, starts, n, m) = Columns{eltype(data),typeof(data),typeof(starts)}(data, starts, Int32(n), Int32(m))
Base.size(a::Columns) = (Int(a.n), Int(a.m))
Base.IndexStyle(::Type{<:Columns}) = IndexLinear()
Base.getindex(a::Columns, i::Int) = ((j, r) = divrem(i - 1, a.n); a.data[a.starts[j + 1] + r + 1])
Base.setindex!(a::Columns, v, i::Int) = ((j, r) = divrem(i - 1, a.n); a.data[a.starts[j + 1] + r + 1] = v; a)
Adapt.adapt_structure(to, a::Columns) = Columns(Adapt.adapt(to, a.data), Adapt.adapt(to, a.starts), a.n, a.m)

p = FFTL.plan_ka_r2r(backend, Float32, (n, m), (FFTL.REDFT10,); region = 1:1)
mul!(Y, p, X)                       # X, Y: Columns of device arrays
```

On CUDA, the kernels read their input through `Base.Experimental.Const` (read-only loads) when
the array type has a method for it, and as it is otherwise.

## Making plans without a GPU array

`FFTL.plan_ka(backend, T, dims, σ; region)` makes a plan for any KernelAbstractions backend,
including the CPU backend, which is useful for testing GPU code without a GPU.
`plan_ka_rfft`, `plan_ka_brfft` and `plan_ka_r2r` do the same for the real transforms.
