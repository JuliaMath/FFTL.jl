# News

## 0.3.6

- GPU plans take floating-point element types other than `Float32` and `Float64`. This holds
  for `plan_ka`, `plan_ka_rfft`, `plan_ka_brfft`, `plan_ka_r2r`, and for `plan_fft` & co. on GPU
  arrays. A type qualifies if it is an isbits type of the generic path (not `Float16`), converts
  from `BigFloat` and has a method of `precision`. Double-word types such as MultiFloats.jl's
  `Float32x2` give about 48 bits on GPUs that have no `Float64`. The twiddle tables and kernel
  constants of these types are computed beyond `Float64`, so that the error is that of the type
  (`Float32x3`: about 2e-22). Their local chains use radices up to 4 and no radix 9, and their
  passes fit in the workgroup memory. Lengths that take Rader's algorithm in `Float32` take
  Bluestein's. `Float32` and `Float64` plans are unchanged (#84).
- On CUDA, plans transform arrays of other types than their own (wrappers of `CuArray`s, or
  arrays that keep their elements elsewhere): the passes compile for each new combination of
  argument types on the first call with it, and launch through a parameter block of their own
  (2.6 µs of host time per call on an RTX A6000, against 4.3 µs through CUDA.jl's call path).
  See "Arrays of other types" in the GPU how-to (#86).
- GPU plans of the same lines for another number of batch items reuse their kernels and, on
  CUDA, the compiled functions, except where a kernel's code depends on the number (Bluestein's
  and Rader's lines, ragged lanes, packed real lines). A new number of batch items compiles
  only when it needs a new shape of workgroup: on an RTX A6000, DCT-IIs of four lengths took
  2.1 to 2.9 s to plan and run for each new number of lines, and after the first few numbers
  now take no compilation (#85).
- In-place plans of GPU arrays (`plan_fft!`, `plan_bfft!`, `plan_ifft!`, and `plan_r2r!` of real
  arrays) keep their output array from the first call on, instead of a new device array per call:
  0.33 to 0.70 of the time on an Apple M4 Max (`Float32`, 64³ to 4096², 2²⁰; 4096 points a tie).
  The kept array has the size of the input (the inverse plan keeps its own), and as with the
  plans' own buffers, one such plan should not run on two tasks at once. CPU plans and
  `plan_dct!`, `plan_idct!` are unchanged (#83).
- Generic real plans (`plan_rfft`, `plan_brfft` of element types other than `Float32` and
  `Float64`, such as `BigFloat`) are type-stable: `*` and `inv` infer their result type. The
  orthonormal DCT plans (`plan_dct`, `plan_idct`) scale the first slice without allocating on the
  CPU (#80, #81).
- Fixed: GPU plans whose intermediate arrays take the padded layout (on Apple GPUs beyond 5/6 of
  the system level cache, or from half of it with a power-of-two stride; or with `pad > 0`) and
  that run Bluestein's or Rader's algorithm in one kernel along a dimension failed with
  an `AssertionError` (`Float32` 400×113×139 on an Apple M4 Max). The arrays next to those kernels
  now stay unpadded (#82).

## 0.3.5

- GPU plans without own buffers: `buffers = false` in `plan_ka`, `plan_fft`, `plan_bfft`,
  `plan_rfft`, `plan_brfft` (and the `plan_ka_*` forms of the real ones) makes a plan that
  allocates no device memory for intermediate results. Each call passes a scratch array,
  `mul!(y, p, x, scratch)`, of at least `FFTL.scratch_size(p)` elements; plans that never run at
  the same time can share it (#77).
- GPU plans over selected lines (experimental): `lines = (r_1, …)` with `region = d` transforms
  only the lines whose indices in the other dimensions lie in the given ranges (`Colon()`, a range,
  or a pair of ranges for a periodic wrap) and leaves the rest of the output unchanged (#77).
- A chain of GPU passes keeps its intermediate results in the output array where they have the
  plain layout, so a plan holds one buffer of the array's size instead of two (#77).
- On Apple GPUs, multi-dimensional plans of 24 to 40 MB (half to 5/6 of the system level cache on
  an M1 Max) with a power-of-two stride pad their intermediate arrays. Their time no longer
  depends on where the arrays lie in memory: 2048² `Float32` took up to 892 µs depending on the
  placement (mean 634 µs), now at most 605 µs (mean 595 µs) (#78).
- `cpu_features = "baseline"` leaves out `FCADD`/`FCMLA` on Apple silicon too, so the kernels
  compile for any target, `generic` and WebAssembly included (#75, #76). Code compiled for `apple-m1`
  or later keeps `"host"`: without these instructions transforms take 1.2 to 2.4 times as long.

## 0.3.4

- `rfft`, `brfft`, `irfft` and their plans halve the first dimension of `region`, as AbstractFFTs
  specifies, also when `region` is not sorted: `rfft(x, (2, 1, 3))` halves dimension 2. Before,
  FFTL sorted the region and halved its smallest dimension. This holds for the CPU, generic
  (`BigFloat`), run-time and KernelAbstractions/GPU plans (#70).
- The cache sizes are read on Windows too (`GetLogicalProcessorInformationEx`); before, Windows
  always used the defaults. The x86 default for the L2 per core, used where no query works, is
  256 KiB instead of 512 KiB (#71).
- Citation metadata (`CITATION.cff`) for GitHub and Zenodo (#68, #69).

## 0.3.3

- Real-to-real transforms of complex arrays, as in FFTW.jl: `FFTL.r2r`, `dct`, `idct` and their
  plans transform the real and imaginary parts separately. On the CPU both parts go through one
  real plan over the interleaved layout. Before, the plan was built and failed with an
  `InexactError` when applied (#63).
- `FFTL.r2r!` and `FFTL.plan_r2r!`, the in-place forms of FFTW.jl (#63).
- `mul!` with r2r plans accepts views and reinterpreted arrays; dense ones are transformed without
  a copy (#63).
- A single line takes the four-step algorithm on several threads only where it is faster than one
  thread: on aarch64 from 128 KiB with at least 2 threads, on x86 from 2^15 values with at least
  6 threads (new `TUNING` fields `fourstep_min_bytes`, `fourstep_min_threads`). Before, it started
  at 2^13 values with 2 threads and was up to 11 times slower than one thread there (#65).
- Documentation: page on the other pure-Julia FFT packages (#64).

## 0.3.2

- AVX-512 CPUs that Julia compiles for an older CPU name without 512-bit registers (Julia 1.13
  compiles for `znver3` on a Zen 4 Ryzen 5 PRO 215): FFTL failed to precompile with "LLVM ERROR:
  Do not know how to split the result of this operator!". FFTL now uses 32-byte kernels there, as
  with `simd_bytes = 32` (new constant `FFTL.HAS_ZMM`), and the ±i step of the 512-bit kernels
  uses the generic `fma` instead of the target intrinsic `llvm.x86.avx512.vfmaddsub.*.512`, which
  LLVM cannot split (#59).
- The x86 kernels take AVX2, AVX-512 and the 512-bit registers from Julia's code generation target,
  checked on compiled code, instead of the CPU and a list of CPU names. Julia started with `-C` for
  a target below the CPU no longer aborts precompilation (`-C x86-64` on an AVX2 CPU did). CI tests
  on Windows and with `-C x86-64` and `-C haswell` (#60).

## 0.3.1

- The run-time pass plans (`plan_pass_runtime`, `plan_r2c_pass_runtime`, `plan_c2r_pass_runtime`)
  compile with `juliac --trim=safe` again; in 0.3.0 the new kernels for large prime factors left
  calls the trim verifier could not resolve. A trim probe of these plans now runs in the libfftl
  workflow (#57).
- Documentation: benchmark panels of the 0.3.0 campaign (#56).

## 0.3.0

- Lengths with prime factors above 73: the large-prime part is resampled onto a smooth grid
  (one transform of about twice its length) instead of Bluestein's algorithm (two such
  transforms); batched over the lanes of a composite length, and on threads for a long line (#29).
  Faster on most such lengths. `Float64` on aarch64 keeps Bluestein's algorithm for single lines.
- Accuracy for such lengths: up to about 25 ε in `Float64` (largest error over the largest output,
  about 5·10⁻¹⁵; FFTL 0.2: 2–4 ε), up to 2.5 ε in `Float32` (more accurate than before). The
  preference `float64_large_primes = "bluestein"` restores Bluestein's algorithm for every `Float64`
  transform of such a length, at 1.1–1.6 times the time on most of them (#47, #49).
- Four-step transforms of long lines with cache buffers; the row copy and the non-temporal output
  only with 64-byte vectors (#33).
- Preference `cpu_features = "baseline"`: kernels with only the instructions every CPU of the
  platform has, for code compiled ahead of time for other CPUs, such as a PackageCompiler app
  with `cpu_target = "generic"` (#53).
- The precompile workload no longer calls `randn`, so loading FFTL does not need Random (#48, #50).
- libfftl: `fftl_version` reports the version of the package the library is built from.
- Documentation: Benchmarks in the main menu, an accuracy section, two tutorials on any length
  and on precision (#51, #52).

## 0.2.1

- Julia 1.10 is supported again (#45).
