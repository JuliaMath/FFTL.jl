# Design decisions

The decisions that shape FFTL, each with the reason and the evidence it rests on. A decision
stays here until something replaces it; a replaced decision is marked, so a reader who finds the
old reasoning elsewhere can see that it no longer holds. Numbers are measurements on an Apple M1 Max
and on AMD EPYC (Zen 2) unless a line says otherwise.

## Licence and provenance

**Decision.** FFTL is MIT-licensed. No GPL code is read, copied, translated or closely paraphrased.
FFTW is a benchmark competitor only. Concepts known from the literature are used; code structure,
naming and style deliberately do not follow FFTW (a 25-year-old C library with generated codelets and a
measuring planner). Permissive sources may be read; a close take-over keeps its notice. The rules for
contributors are on the [Contribute](@ref "Contribute") page and in `AGENTS.md`.

## Codelets with complex values in SIMD registers

**Decision.** A codelet works on complex values interleaved in SIMD registers. On aarch64 with the
ARMv8.3 complex-number extension it uses `FCADD` and `FCMLA`, elsewhere shuffles (x86: `vfmaddsub` for
products, `addsub` for ±i). Whether the extension is present is decided when the package is compiled:
Apple silicon always, Linux by the `fcma` flag in `/proc/cpuinfo` (LLVM's host feature query returns
nothing on macOS). With the preference `cpu_features = "baseline"` the extension is not used on any
CPU, Apple silicon included, so the kernels compile for targets without it (`generic`,
WebAssembly); on an M1 Max that costs a factor of 1.2 to 2.4.

**Why.** On the M1 this layout with `FCADD`/`FCMLA` was the first variant that beat FFTW; keeping
split real and imaginary parts in registers spilled for `Float64`. The layout is a per-platform choice
behind dispatch on the vector type, so the generator and the plan structure stay shared.

## A heuristic radix choice, no measuring planner

**Decision.** The radix sequence of a length comes from a fixed rule on its prime factorisation
(`src/factor.jl`). There is no measuring planner by default.

**Why.** Brute-force searches over all decompositions put the best and the second-best within 1–3 %,
and the large losses of an estimate-only planner are cache effects the algorithm has to avoid anyway.
A per-machine calibration or an optional measuring mode can follow if the rule leaves too much on the
table.

One such cache effect is part of the rule: single lines on AVX-512 take radix 16 only while the 16
streams of a stage are less than an L1 set stride (4 KB) apart, that is up to 4096 for `Float32` and
2048 for `Float64`. Beyond that the streams share one cache set and radix 8 wins. AMD EPYC 9354, one
line, all buffers at fixed page offsets, time of the radix-16 sequence over the radix-8 sequence:
`Float32` 4096: 0.88, 8192: 1.06, 16384: 1.06; `Float64` 4096: 1.33, 8192: 1.03, 16384: 1.11.

## Rules for lengths are derived on some lengths and checked on others

**Decision (2026-11-04).** The radix choice and the grid length of a resampled transform are rules on the prime
factorisation, not tables per length. A rule is derived from one part of the lengths (a brute-force
search over all decompositions, or a cost model) and checked on lengths that were not used for the
derivation, for example by parity of n or by a random split; only the checked result counts as
evidence. A mechanism with a stated cause (a cost estimate) is preferred over a list of lengths. Rules
are per architecture where the search differs. After every change of a rule, the dense sweep is
repeated and its distribution (median, share above 1.2×, 1.5×, 2×, worst lengths) is the criterion,
not single points.

**Why.** The first rules were fitted to a few dozen lengths, mostly powers of two and smooth lengths on
the M1. A dense sweep of every length 2…1024 against FFTW MEASURE (one thread, Zen 2, 2046 cases)
showed 100 `Float32` and 64 `Float64` lengths slower than 1.5×, the worst at 3.4×.

## Lengths with large prime factors: split off the smooth part, resample the rest

**Decision (2026-11-07).** For n = s·q, with q the part made of primes above `MAX_RADIX_PRIME` (73, at the
time of the decision 31): one Cooley–Tukey step, a chain of length s, twiddles, and s resampled
transforms of length q (`Composite`): one batched pass from 32 lanes on, lane by lane below
(2026-11-12). A leftover q stays one resampled transform while its grid is at most 4 MiB; above that,
q is split into its prime powers, recursively. Grids (and Bluestein convolutions) on one thread are
transformed by a four-step where `grid_fourstep` says so: with 64-byte vectors where a line of their
length would (see "Long lines: the four-step's rows go through cache buffers"), on other x86 machines
from 8 MiB (1.3× from 2²⁰ on, Zen 2), not on aarch64, where the chain is faster up to 2²² (M1 Max).
With threads, `CompositeMT` is used when s is at least the number of threads and is bitwise equal to
the serial kernel; otherwise the whole length is one `ResampleMT`.

**Why.** The grids of length about 2q stay in cache. On 45 non-smooth lengths (Zen 2) FFTL moved from
×0.64 to ×1.04 of the fastest other library with one thread, and from ×0.77 to ×1.16 with 16 threads
(measured with Bluestein's algorithm on the leftover). Resampling needs one transform of a length of
at least 2q where Bluestein's algorithm needs two: it took 0.51–0.82 of Bluestein's time for primes
from 1009 to 100003 (Tiger Lake, one thread), at a larger error in `Float64` (see "Accuracy" below).
The batched pass vectorises across the lanes and loses with few of them: against the lanes one by one it took 1.7–3.8 times as long at s = 2, 1.1–1.6 at s = 7, 0.73–1.04 at s = 16 and 0.56–1.04 at
s = 32 (`Float64`, q = 37, 1009, 10007, EPYC 9354, one thread; `Float32` 2.1–7.3, 1.6–2.9, 0.84–1.31,
0.87–0.96). The switch is on the lane count and not on the number of threads, which keeps serial and
threaded plans bitwise equal.

The grid of a single resampled transform has a margin on each side that holds copies of the other end
(2026-11-12), so every output is interpolated from one contiguous load. Without it the outputs whose
window wraps around the grid ends (7 per `Float64` transform, 3 per `Float32`) took a scalar loop at
about ten times the cost of the others: 250 of 559 ns at n = 37 and 290 of 1104 ns at n = 101. With the
margin, time over the time without it: n = 37: 0.55, 101: 0.75, 127: 0.79, 1009: 0.96, 100003: 0.98,
101³: 0.78; against `main`: 0.81, 0.81, 0.77, 0.64, 0.80, 0.83, and 0.85 for 101³ on 8 threads (1.17
before). `Float64`, EPYC 9354, minima of interleaved runs, the same code against itself within 6 %.
The margin is a whole page: a margin of 128 bytes moves the grid off the page offset of the work
buffers, and the prime length 100003 then took 1.03–1.05 of the time without margins.

Against Bluestein's algorithm with the looped prime kernel in both (2026-11-14; `main` at 540d876, AMD
EPYC 9354, one NUMA node of a shared machine, one process per variant and thread count, 3 rounds in
rotating order, a second copy of `main` as A/A): over 73 one-thread cases (1-D lines up to 10⁷, planes,
3-D, `rfft`, run-time plans, composite dimensions) the geometric mean of the time ratio is 0.74, 55
cases faster beyond the A/A band and none slower; over 30–31 cases at 2, 4, 8, 16 and 32 threads 0.83,
0.66, 0.68, 0.68 and 0.66, none slower beyond the band (A/A median deviation 5–23 %, largest at 2, 4
and 32 threads). The seven cases with a median above 1.05 were measured again in 7 rounds: 0.60–1.01.
1009·2¹⁶ (`Float64`, 16 threads) took 165 ms instead of 552–555 ms: on `main` the second step, lane
by lane, took 445 of 554 ms, almost all of it in writing each output 2¹⁶ values from the last (107 ms
with the same outputs written contiguously); the batched pass writes runs of consecutive outputs. Error against FFTW in
`Float64` precision, largest over the cases: `Float64` 3.3·10⁻¹⁵ (Bluestein 1.0·10⁻¹⁵), `Float32`
1.8·10⁻⁷ (Bluestein 3.1·10⁻⁷).

**Accuracy (2026-11-17): accepted, `Float64` up to about 25 ε.** Error = largest |y − ref| over
the largest |ref|, against a reference in double-double arithmetic, in units of ε of the precision;
primes 101–1000003, composites s·q, 101², 1009², 101³, `rfft`, `brfft` and DCT-II on such lengths.

| | `Float64` | `Float32` |
|---|---|---|
| resampling, AMD EPYC 7702 | 6.7–23 ε (2-D, 3-D 11–24 ε) | 0.5–1.9 ε |
| resampling, Apple M1 Max (batched leftover, threaded line) | 17–27 ε | 1.0–2.4 ε |
| Bluestein's algorithm (v0.2.0, same cases) | 1.4–4.3 ε | 1.2–3.9 ε |

The cause is the deconvolution, not the window: the input is multiplied by 1/ψ̂, which spans a
factor of about 8 over the band at w = 16 and m ≈ 2n, and the rounding of the grid transform is
amplified by that factor. The truncation error of the window is below ε there. A wider window raises β
and the factor (14 at w = 20, 25 at w = 24): w = 20 gave 19 ε rms and w = 24 39–54 ε rms at m ≈ 2n
(w = 16: 16 ε rms), whatever β. A larger grid lowers the factor (3.4 at m ≈ 2.5n, 2.3 at 3n):
m ≈ 2.5n gave 8.5–14 ε in 1-D and 18 ε for 1009² (the errors of the dimensions add up) at 1.12–1.27
times the time, m ≈ 3n no better at 1.16–1.42. On x86 the grid length is the fastest smooth length
in [2n, 2.8n], so the factor and the error vary with n (101: grid 256, 8.7 ε). The rms error does
not grow with q (15.4–15.8 ε rms for 1009 to 1000003); the maximum grows slowly with the number of
outputs. Bluestein's algorithm for `Float64` on x86 as well would take 1.07–1.55 times the time of
resampling on most cases (EPYC 7702, one thread, 3 interleaved rounds). The bound is stated in the
docstring of `Resample`, and the tests check 40 ε (`Float64`) and 4 ε (`Float32`) against a 128-bit
reference.

**Preference (2026-11-17).** The default stays resampling; `float64_large_primes = "bluestein"`
(`FFTL.FLOAT64_LARGE_PRIMES`, read at precompile time like `simd_bytes`) makes every `Float64` kernel of
such a length Bluestein's: single lines (`bluestein_lines`), composite leftovers of any lane count (no
`RsBatch`) and the threaded long line (`BluesteinMT`, the kernel of FFTL 0.2, in place of
`ResampleMT`). `Float32` resamples in both modes. CI runs the tests in both modes, with the bound
8 ε instead of 40 ε for `Float64`; measured 2.1–4.3 ε in this mode on the M1 Max (batched leftover
32·1009, threaded 20011 and 100003, 101³ included) against 20–24 ε by default. Time with the
preference over the default on the M1 Max (`Float64`, 3 interleaved rounds, a loaded machine):
batched leftovers 32·79, 32·1009, 64·1009 on one thread 1.20–1.31, but 64·10007 0.72 (the batched
pass is slower than Bluestein's lanes there; not followed up); long lines on eight threads 100003,
1000003, 1009·2¹², `rfft` 2·100003 1.24–1.57. On x86 see the times above (1.07–1.55 on most cases).

On the same machine Bluestein's algorithm (v0.2.0) was faster than resampling for 10007 and 16·10007
(0.87–0.89 of the time, c2c, `rfft`, `brfft`, DCT-II); not followed up.

**Replaced.** Bluestein's algorithm on the leftover and `BluesteinMT` for a whole line on threads
(2026-11-07). Generic number types and the GPU passes keep Bluestein's algorithm.

**Exception (2026-11-16): `Float64` on aarch64 keeps Bluestein's algorithm for single lines**
(`bluestein_lines`): a whole line of a non-smooth length, a composite leftover lane by lane (fewer
than 32 lanes), and the run-time plans. With two `Float64` values per NEON register the 16-tap
interpolation costs more than Bluestein's second transform. Apple M1 Max, one thread, resampled
against Bluestein (`main` at 540d876): `Float64` 1.18–1.53 for 10007, `rfft` 20014, 100003, 101²
and 127², `Float32` 0.60–0.84. The batched leftover pass (`RsBatch`, from 32 lanes) and the threaded
kernels (`ResampleMT`, `CompositeMT` with the batched pass) resample in both precisions; they were
faster in `Float64` as well (64·1009 one thread 0.80; 1000003 on 8 threads 0.72). With the exception,
against `main` at 1ae621e (M1 Max, minimum over 5 blocks, 2 rounds in alternating processes, a
loaded machine): `Float64` one thread 0.96–1.02 for the single lines above, 0.79 for 64·1009 and 0.85
for 64·79; `Float32` one thread 0.57–0.81; smooth lengths 0.97–1.01. On x86 nothing changes.

**Not done / not checked.** Rader's algorithm (5 of the 45 sweep lengths qualify). Both thresholds were
measured on Zen 2 only, and the 4 MiB rule is checked on 12 lengths that also took part in its
derivation. The 32-lane rule was measured on one AVX-512 machine only, not on AVX2 or aarch64, and the grid
margin on x86 only (512-bit and 256-bit vectors), not on aarch64.

## Plan tables of long lines from a few exact values

**Decision (2026-11-14).** Two tables that a plan builds over the indices of a long line no longer
take one transcendental call per entry:

- The deconvolution factors of a resampled transform (`resample_corr`) are a sum of 26 (`Float64`) or
  18 (`Float32`) cosines over the quadrature nodes, each sampled at consecutive indices t. With
  t = t0 + k (t0 a multiple of 64), every cosine is one product of two correctly rounded values: one
  `sincospi` per node and block of 64, and a table over k shared by all blocks. The node weights
  a_q = w_q ψ(z_q) are computed once, not per index, and the factors are even in t, so half of them
  are computed.
- The factor tables of a long four-step (above `TUNING[].factor_twiddles`) take their n1 + n2 roots
  from `unit_root`, which applies the symmetries of `unit_roots` to one index. The tables are bitwise
  the same as before, without the table of all n roots they were taken from (2 GiB for 2²⁷).

**Why.** Planning a prime length near 2²⁶ took 32 s, 30 of them in the deconvolution factors (67·10⁶
indices, 26 `exp`, `sqrt` and `cospi` each). AMD EPYC 9354, 16 threads, a fresh plan with the cache
cleared, 2 rounds in alternating processes, before → after:

| length | kernel | plan |
|:--|:--|:--|
| 2²⁶ − 5 | `ResampleMT` | 32.0–32.8 s → 0.70 s |
| 2²⁷ | `FourStep` | 1.65–1.69 s → 0.003 s |
| 2²⁶ | `FourStep` | 0.81 s → 0.002 s |
| 100003 | `ResampleMT` | 0.041 s → 0.006 s |

`resample_corr` alone for 2²⁶ − 5 on one thread: 30.2 s → 0.68 s (`Float32` 0.43 s). Against 256-bit
arithmetic (the same quadrature rule; n from 2 to 2²⁶ − 5, both ends of the index range and random
indices), the product form has the error of one `cospi` per term: median 2.4–2.7 ulp, at most 8.9 ulp
in `Float64` for both forms; in `Float32` the factors are bitwise the same for n up to 10⁶. A rotation
recurrence (one complex multiply per step) is as fast but its error grows along the block: 1.2·10⁻¹³
after 512 steps. Transform times are unchanged (the four-step's output is bitwise the same).

**Not done.** The twiddles of the composite kernel (`Composite.tw`, `CompositeMT.tw`) are still a table
of all n roots: 1 GiB and 1.4 s of planning for 1009·2¹⁶. The kernel reads it at run time, so factor
tables there change the kernel.

## One chain form: the radix sequence is data

**Decision (2026-11-13).** Every smooth length runs on `RChain`: the radix sequence and the stage
records are data, the codelets come from a fixed set. There is no chain type with the radix sequence
in its type, and nothing is compiled per length. `RChain` is also the only form the trimmed C library
can contain.

**Why.** The compiled chain (`Chain{T,Rs,σ,K}`, used for smooth lengths up to 128 until this decision)
existed because the run-time chain cost 9–20 ns more per call on x86. That cost was not the choice of
the codelet at run time (about 1 ns per stage) but the code around it: GC frames for references loaded
from the chain, the copy of an immutable chain into each caller, bounds checks, and one more call level
per stage. With those removed (see [Implementation](@ref "Implementation")) the compiled chain has no
advantage left. AMD EPYC 9354 (AVX-512), one thread, `plan_fft` and `mul!`, 92 cases (`Float64` and
`Float32`; lines of 2 to 4096, planes of 8 × 8 to 128 × 128, cubes of 8³ to 64³, in-place, backward and
real transforms), 8 rounds in alternating processes, median time over the median time with the compiled
chain:

- geometric mean 0.973; 27 cases below 0.95, 8 above 1.05;
- lines of one stage (2, 4, 16): 0.80–0.95; 8 × 8, 8 × 8 × 8, 7 × 12, 5 × 64: 0.85–0.91;
- the cases above 1.05 are short lines of two or three stages: `Float32` 20, 32, 96 and 100 (1.09–1.10),
  37 rows of 64 (1.13), `rfft` of 64 (1.07 and 1.09), and `Float64` 12 × 7 (1.05). The stage loop runs
  about 50 instructions per stage around the codelet (no mispredicted branches), 2.4 ns per stage
  against direct calls of the two kernels of `Float32` 32.
- The machine was shared during the measurement: over the 8 rounds the slowest time of the compiled
  chain over its fastest is 1.04 in the median over the cases, 1.19 at the 90th percentile and 1.55 at
  most.

Not verified on aarch64.

What the single form removes: 583 compiled chain methods and their generators, the dispatch trees from
an `RChain` of a short length into the compiled chains, and the compilation at the first plan of a
short length with a radix sequence outside the compiled set (a short dimension with a large stride).
The package has 1796 methods instead of 2385, the package image on this machine is 61 MB instead
of 72 MB, and `libfftl.so` (x86-64-v3, `--trim=safe`) is 49.5 MB instead of 55.6 MB.

**Replaced.** The two chain forms (2026-11-09: compiled `Chain` for smooth lengths up to 128, `RChain`
for the rest), and before that the idea of removing `Chain` without changing the stage loop
(2026-11-08) and the separate JIT and run-time plan families (2026-11-02).

## Kernels of a fixed set are plain methods, not `@generated`

**Decision (2026-11-10, fallback removed 2026-11-13).** The stage kernels of the codelet set that `RChain`
dispatches to are plain methods, defined with `@eval` in `src/kernel_methods.jl` from the functions that
build their bodies. One table (`STAGE_KERNELS` in `src/kernels.jl`) lists the kernels and their arguments;
the methods and the dispatch switches of `RChain` are made from it. There are no `@generated` stage
kernels: every combination the chain can select has a plain method, so a fallback would never run.

**Why.** A package image keeps the complete optimised IR of every precompiled `@generated`
specialisation, 130 MB of the 146 MB image. See [Package size and load time](@ref "Package size and load time").

## The first stage of a single line runs at full vector width

**Decision (2026-11-12).** Where the widest vector holds 8 complex values (`Float32` on AVX-512), the
first stage of a single line runs `stage_small!`: vectorised over the butterflies, with the outputs
interleaved in registers into contiguous stores. It exists for the power-of-two radices and belongs to
the fixed set of plain methods.

**Why.** The grouped first stage handles at most 4 complex values per vector. Intel Core i7-1185G7,
one line, `Float32`, lengths 128–16384 with radices of 16s and 8s: 12–26 % faster (the same code
against itself differs by up to 3 %).

**Not done.** The same for later stages with a stride of 2 or 4. It needs a per-lane twiddle table and
one kernel per stride, and only `Float32` lengths whose radices start with 4, 4 have such a stage. On an
AMD EPYC 9354 it gained 6–8 % at 192 and 320 and nothing measurable at other lengths.

## Stage kernels keep twiddles in memory and address streams from few registers

**Decision (2026-11-12).** In the stages vectorised over q, the twiddle multiply reads re(w) and im(w)
from the table (`ccmul_at`; memory operands on x86), and the R input and R output streams are addressed
as base + odd·stride·2^e from one base per 8 streams (`stream_addr`). The base pointer is hidden from
LLVM's loop optimiser (`opaque_ptr`), which otherwise goes back to one pointer per stream. The base is
formed in the integer domain (`inttoptr` of the address), which scalar evolution does not analyse; the
same stage kernels as with `llvm.launder.invariant.group` (inner loops identical up to register names
and, in three `Float32` range kernels, instruction order; AMD EPYC 9354, Julia 1.13). The scaled
addresses stay a typed `getelementptr` in `llvmcall`: Julia's pointer arithmetic is a byte GEP of a
separate shift, which LLVM hoists and merges into an invalid x86 scale, and the middle stages of
radix 8 and 16 then spill (radix 16, `Float64`: 196 → 224–232 instructions per inner loop). On Julia 1.10
(LLVM 15, typed pointers, a `Ptr` passed to `llvmcall` as an integer) `scaled_ptr` is the same GEP
written with typed pointers between `inttoptr` and `ptrtoint`; LLVM folds the conversions into the
address of the load. The kernels compiled by 1.10 are not the same as those of 1.13 (some are
unrolled, and some range and middle stages of radix 5, 7 and 16 reload values from the stack);
1.10 is supported for correctness, its speed is not tuned.

**Why.** A radix-16 stage has 15 twiddles and 32 streams, more than fit in registers, so its inner loop
reloaded vectors and pointers from the stack. AMD EPYC 9354 (AVX-512), instructions per butterfly:
radix 16 middle stage 284 → 198, radix 8 100 → 79. One line, `plan_fft`, medians of 8 interleaved
rounds: lengths 512–16384 take 0.79–0.94 (`Float32`) and 0.82–0.92 (`Float64`) of the time, lengths
from 32768 on are unchanged (the same code against itself differs by 1–5 %). Not verified on aarch64.

**Not done.** Radix 16 as two radix-4 passes (the first into the output slots, the second in place on
them, blocked so that a block stays in L1), which needs no addressing tricks: its inner loops do not
spill, but the extra pass through L1 costs what radix 16 saves over radix 8. AMD EPYC 9354, one line,
medians of 5–6 interleaved rounds, against the one-pass radix 16: `Float32` 256, 2048, 4096: 1.24,
1.24, 1.31; `Float64` 256, 2048: 1.17, 1.05 (same code against itself: 0.99–1.02), and slower than
the best radix-4/8 chain at each length. With 256-bit vectors and 16 registers (`-C haswell`,
`simd_bytes = 32`) 1.05–1.08 against the one-pass radix 16, and both lose to radix-4/8 chains by
7–20 %.

## The prime radices from 17 to 73 share one looped kernel

**Decision (2026-11-13).** A stage of a prime radix from 17 on runs `prime_stage!` (`src/primestage.jl`):
one kernel for all such radices, with the radix and a table of cosines and sines as arguments, compiled
once per vector type. It uses the symmetric form of the odd-prime codelet as loops and computes up to
eight output pairs (four with 16 vector registers) in one pass over the inputs. It covers the stage
kinds that the codelets have separate kernels for: stages vectorised over the lanes, the last stage,
lane blocks, and the grouped first stage. `MAX_RADIX_PRIME` is 73. The radices up to 16 keep their
straight-line codelets. The KernelAbstractions kernels and the generic number types keep their limit
of 31.

**Why.** A straight-line codelet of a prime r has about r²/2 statements with as many different
constants, which do not fit in registers (525 statements for 31), and every radix needed 82 kernel
methods on AVX-512 (kind × sign × vector type). The codelets of 17–31 were therefore compiled at first
use and not with the package (decision of 2026-11-10, replaced by this one). With the loop, a prime
costs a table.

Measurements: AMD EPYC 9354 (AVX-512), one thread, `plan_fft` and `mul!`, rounds in alternating
processes, median time over the median time of the previous code.

- Lengths and shapes with a factor 17–31 against the codelets (40 cases, 4 rounds): geometric mean
  0.82, 36 cases below 0.95, one above 1.05 (`Float64` 100 × 31, 1.06: a single stage in place, which
  copies the inputs of a butterfly first). 17 and 31 alone: 0.63–0.84; 1088 = 17·64: 0.96 and 0.89;
  837 = 27·31 and 841 = 29²: 0.72–0.82; 62 × 62: 0.70–0.74.
- Long lengths (36 cases, 3 rounds; 31·2⁶ to 17·2²⁰, and a factor 17–31 times a prime above 1000):
  geometric mean 0.94, one case above 1.05 (`Float64` 19·2¹⁷, 1.08). 31·2⁶ to 31·2¹⁴: 0.74–0.91;
  17·2²⁰: 0.99 and 1.01.
- The primes 37–73 against Bluestein's algorithm, which they used before (100 cases, 2 rounds; p, 8p,
  64p, 1024p, 16384p): geometric mean 0.29. The prime alone: 0.43–0.79 (`Float64`) and 0.48–0.90
  (`Float32`); as a factor of a longer length: 0.13–0.53.
- 92 general cases without such factors (the set of the decision above, 4 rounds): geometric mean 1.00
  without the two cases with a dimension of 37 (0.10 and 0.16), 3 cases above 1.05 (`Float64` lines of
  32, 48 and 60: 1.07–1.15). In 6 rounds on 20 short lines alone these three were at 1.04, 0.83 and
  1.05 and the geometric mean 1.00; the stage kernels of these lengths compile to the same machine code
  as before.
- Accuracy against a 200-bit reference, `Float64`, 841, 6256 and 6859: 1.4–1.8 ε, with the codelets
  3.5–4.6 ε (the table is built from angles reduced to one turn).

What made the loop as fast as the unrolled sums: several rows per pass, so that the inputs are loaded
once for all of them and the multiply-add chains of the rows run side by side; no buffer for the sums
and differences of the inputs (storing whole registers was the slowest part: 1.3–1.4× per butterfly
with the buffer); the pass over a block of rows out of line and the outputs of a block written by
recursion over the tuples of accumulators (a loop with an index into them, or a closure over them, put
the accumulators on the stack: up to 1.4× for a whole transform).

**The limit.** With the limit at 127 for the measurement, a prime from 79 on is still 1.3–4× faster than
Bluestein's algorithm as a factor of a longer length, but the line of that prime alone is slower from
79 on for `Float32` (1.05, 1.5 at 127) and from 97 on for `Float64` (1.01, 1.15 at 127). 73 is the
largest prime for which every measured case is faster.

Against resampling, which replaced Bluestein's algorithm (2026-11-14, EPYC 9354, one thread, the kernels
called directly, median of 3 rounds): as a factor of 64p the looped kernel takes 0.29–0.44 of the
composite kernel's time for every prime p from 37 to 73, in both precisions. A line of the prime alone
in `Float64` takes 0.59–0.97 of the resampled time (0.97 at 73). In `Float32` resampling is faster
from 47 on: the looped kernel takes 1.10–1.96 times as long (1.96 at 73), at 37–43 they are even
(0.91–1.08). The looped kernel takes the same time in both precisions, the resampled transform
0.49–0.64 of its `Float64` time in `Float32`. The limit stays at 73; a rule for `Float32` lines of a prime alone is not
done.

**Not done.** The loop for 11 and 13: with one kernel per radix (an earlier form of the loop) it was at
0.98 of the codelets for `Float64` and 1.05–1.06 for `Float32`, and 1.08–1.10 for 7; not measured with
the single kernel. A larger limit for lengths that are not a prime alone. aarch64 is not verified.

**Costs.** The kernel and its tables are in the package image, which the lazy codelets were not: the
image file is 66 MB instead of 59 MB on this machine (68.5 MB before the decision on the chain form).
The C library contains every kernel in either case and shrinks: `libfftl.so` (x86-64-v3, `--trim=safe`)
is 26.8 MB instead of 49.5 MB, its code 8.8 MB instead of 18.6 MB.

## Long lines: the four-step's rows go through cache buffers

**Decision (2026-11-14).** The four-step (`FourStep`, `src/threads.jl`) works on blocks of columns
that pass through a buffer in cache:

- With 64-byte vectors, step 1 copies a block's rows into the buffer and transforms them there; no
  butterfly stage reads the input with its row stride n1 (`FOURSTEP_COPY`).
- The twiddle multiplication and the transposition into the intermediate array A are done in
  registers, C × C complex values at a time (`ctranspose`, C values per vector), and A is written
  with non-temporal stores where each store is a whole aligned line (64-byte vectors; the rows of A
  are padded by 64 bytes).
- With 64-byte vectors, step 2 writes its output through the buffer with non-temporal stores from
  `TUNING[].fourstep_nt_bytes` (8 MiB) of output; below that, and with narrower vectors, its last
  stage writes the output.
- A block's rows are at least 128 bytes on several threads (`TUNING[].fourstep_row_bytes`; `Float32`
  takes 16 columns, `Float64` 8) and 256 bytes on one thread.
- With 64-byte vectors, a single line on one thread takes the four-step from 16 times the last-level
  cache of a core, in `Float32` for powers of two only (`serial_fourstep`); the grids of resampling
  and Bluestein's algorithm follow the same rule (`grid_fourstep`; elsewhere from 8 MiB on x86 and
  never on aarch64).

**Why.** AMD EPYC 9354 (32 MiB L3 per four cores), measurements in one process with the variants
alternating unless noted:

- A large power of two was the slow case: 2²⁶ `Float64` took 1.6–1.8 times as long per element as
  10⁸ (16 threads and one thread), in both steps, while its chains in cache cost about the same. The chains' first stage read the
  input with a stride of 2¹³ values. Without the copy, 2²⁶ took 1.41 times as long (16 threads).
- Writing A cost about as much as the chains (35–48 % of step 1 on one thread), one complex value
  per instruction. In registers: 1.7–2.2 times faster (`Float64`), 3–3.6 (`Float32`) alone. In the
  whole transform with ordinary stores it was slower for `Float32` at 2²² and 3·2²⁰ (16 threads,
  step 1 0.36 → 0.50 ns per element): step 2 reads A on other threads, so the lines of A are still
  held by other cores when step 1 writes them, and every store first takes ownership. With the
  lines read by other threads first, the vectorised writes took 7 times as long as on untouched
  lines. Non-temporal whole-line stores need no ownership: time with them over the time without,
  16 threads, `Float32` 2¹³ 0.90, 2¹⁶ 0.83, 2²² 0.67, 6¹⁰ 0.89; `Float64` 2¹⁶ 0.81, 10⁶ 0.54,
  2²² 0.73, 2²⁶ 0.96; 4 threads 0.56–0.85.
- Step 2 without non-temporal output: 1.05–1.32 times as long in `Float64` from 16 MB, 1.01–1.14 in
  `Float32` from 8 MiB; with a threshold of 4 MiB instead of 8, `Float64` 2¹⁸ took 0.87 of the time
  (not adopted: the output then leaves the cache, which a benchmark of the transform alone does
  not charge). Writing the output through the buffer with ordinary stores was never better
  than the last stage writing it.
- Rows of 128 bytes for `Float32` on 16 threads: 0.86–0.88 at 2²⁴ and 6¹⁰, 0.99–1.04 elsewhere.
  256-byte rows: 1.06–1.19 times as long for `Float64` at 2²⁶ and 6¹⁰. On one thread 256-byte rows
  took 2²⁶ `Float64` from 14.1 to 11.5 ns per element.
- Copying the rows below 16 MiB costs 1–5 % (`Float32` 10⁶ 0.95 without it, `Float64` 2¹⁶ and 2¹⁸
  0.96), within the noise of transforms of a millisecond; the copy is unconditional.
- One thread, four-step time over chain time: `Float64` 2¹⁹ 1.88, 2²² 1.08, 2²⁴ 0.96, 3·2²³ 0.81,
  2²⁵ 0.80, 2²⁶ 0.64, 6¹⁰ 0.98, 10⁸ 0.95, three lengths near 2²⁵ with power-of-two parts 2¹¹–2¹⁷
  0.88–0.97; `Float32` 2²⁰ 1.61, 2²⁵ 1.09, 2²⁶ 0.94, 2²⁷ 0.76, 10⁸ 1.17, three lengths near 2²⁶ with
  power-of-two parts 2¹²–2¹⁸ 1.11–1.16. Beyond the cache a chain makes one pass over memory per
  stage (10–13 at these lengths) at 34 GB/s on one core, 22 GB/s for 2²⁶ (strides); the four-step's
  work in cache costs about as much as 13 such passes. From 512 MiB the rule takes no measured case
  where the four-step is slower; `Float64` lengths of 384–506 MiB (0.81–0.97) stay on the chain.
- Against `main` (2026-11-14, `plan_fft` and `mul!`, one process per variant and thread count with
  as many threads in Julia's pool, 2 rounds in rotating order, A/A within 2.9 % at 4 threads and
  0.8 % at 16): 22 cases each (2¹⁶–2²⁶, 10⁶, 6¹⁰, 3·2²⁰, the prime 1000003, `rfft` 2²², both
  precisions), none slower; time ratio 0.46–0.81 at 4 threads (2²⁶ 0.55–0.57), 0.58–0.85 at 16
  (2²⁶ 0.58–0.59); geometric mean of the ratio normalised by FFTW in the same process 0.62 and 0.69.

**Not done / not checked.** The radix sequence inside the four-step: radix 8 or 16 for the chains of
a block (the rule given the block's stride, or the single-line rule) was not consistently faster,
mostly 1.00–1.24 times the current time; chains of 2048 with radix 8 took 0.89–0.90 (8 threads).
The lane-block kernels themselves are slower than single lines of the same length (1.1–1.9 times
per element in cache for powers of two), which is the larger gain left. A three-factor (nested) four-step for lengths whose blocks outgrow L2. The
multiple of the cache for the one-thread rule and every threshold here are measured on this machine
only; 32 threads could not be measured on the shared machine (one thread of the pool waits for a
core).

**Limited to 64-byte vectors (2026-11-16).** The one-thread rule, the copy in step 1 and the
non-temporal output hold only with 64-byte vectors, where they were measured. On an Apple M1 Max
(12 MiB last-level cache) the one-thread rule took 2²⁴ `Float64` to the four-step at 1.59 times the
chain's time, and the copy cost 5–15 % (4 threads, in one process, without it: `Float64` 0.85–0.92,
`Float32` 0.90–1.01 at 2¹⁶–2²⁴, 10⁶ and 6⁸). The register transpose and the row widths hold
everywhere: on the M1 the transpose took `Float32` to 0.86–0.92 of the loop over single values
(`Float64`, one value per vector, 0.99–1.00), and row widths of 16–128 bytes were within 3 %. Against
`main` before the four-step changes (M1 Max, 2 rounds in alternating processes, a second copy of
`main` as A/A): one thread 0.94–1.04, 4 threads `Float64` within the A/A spread and `Float32`
0.87–0.92 at 2²², 3·2²⁰, 2²⁴ and 10⁶. AMD EPYC 7763 (AVX2, 32-byte vectors: only the register
transpose and the row widths apply), one socket pinned, same protocol: one thread 0.96–1.03 (A/A
0.94–1.08); 4 and 16 threads `Float64` 0.86–1.03, `Float32` 0.70–0.87 (A/A 0.85–1.10).

## When one line takes the four-step on several threads

**Decision (2026-11-21).** A single smooth line takes the four-step on several threads only where it
beats the chain on one thread (`use_fourstep`, fields `fourstep_min`, `fourstep_min_bytes` and
`fourstep_min_threads` of `TUNING`): on aarch64 from 128 KiB with two threads or more, on x86 from
2¹⁵ values with six threads or more. Before, every smooth line from 2¹³ values took it with two
threads or more.

**Why.** Four-step time on nt threads over chain time on one thread, single lines of 3·10³–3·10⁵
values (2^k, 3·2^k, 5·2^k, 7·2^k, 9·2^k, 15·2^k, 25·2^k), interleaved medians in one process per
thread count; range and median below the new threshold | from it:

| machine | precision | nt = 2 | nt = 4 | nt = 8 |
|:--|:--|:--|:--|:--|
| Apple M1 Max | `Float32` | 0.82–3.6 (1.50) \| 0.27–0.91 (0.59) | 1.03–4.8 (2.05) \| 0.18–0.98 (0.40) | 1.27–11 (3.0) \| 0.12–1.03 (0.42) |
| Apple M1 Max | `Float64` | 0.89–2.2 (1.40) \| 0.22–1.14 (0.65) | 1.17–2.9 (1.66) \| 0.13–1.30 (0.44) | 1.16–4.2 (1.92) \| 0.11–1.39 (0.38) |

| machine | precision | nt = 2 | nt = 4 | nt = 6 | nt = 8 | nt = 16 |
|:--|:--|:--|:--|:--|:--|:--|
| AMD EPYC 7702 | `Float32` | 1.9–4.5 (2.56) \| 1.42–2.4 (1.68) | 1.47–4.3 (2.08) \| 1.00–1.44 (1.15) | 0.91–3.6 (1.81) \| 0.72–1.05 (0.86) | 0.87–3.9 (1.72) \| 0.56–0.89 (0.69) | 0.91–3.5 (1.90) \| 0.43–0.95 (0.60) |
| AMD EPYC 7702 | `Float64` | 1.8–3.3 (2.56) \| 1.11–2.1 (1.69) | 1.27–2.9 (1.83) \| 0.84–1.33 (1.11) | 0.97–2.8 (1.43) \| 0.63–1.04 (0.84) | 0.86–2.7 (1.41) \| 0.57–0.84 (0.71) | 0.76–2.7 (1.48) \| 0.41–0.82 (0.52) |

The EPYC columns split at 2¹⁵ values for every thread count; with two and four threads the
four-step is slower on both sides in the median, so these lines stay on one thread. On the M1 the crossover sits
at about the same number of bytes in both precisions, on the EPYC at the same number of values. The
thresholds were set on 2^k and 3·2^k and checked on the other lengths: the mean loss against the
better of the two kernels is at most 1.7 % for every machine, thread count and precision (worst
single length 1.39, `Float64` 2¹³ with 8 threads on the M1, which the old rule took as well); with
the old rule it was up to 85 % (EPYC, two threads: 1.7–1.8 times on average).

**Not checked.** Machines with 64-byte vectors (AVX-512) were not measured; x86 uses the EPYC 7702
values. Lengths with a large prime factor keep their own threshold (`resample_mt_min`). Real lines
and `plan_pass` follow the new rule (for real lines on their half-length line, together with
`real_fourstep_bytes`), but were not measured separately. The tests take the four-step from 2¹³ values and two threads, so the path
is covered with test-sized lines on every machine.

## Run-time pass plans for trimmed programs

**Decision (2026-11-10).** A pass plan (`plan_pass`, `plan_r2c_pass`, `plan_c2r_pass`) built with
`_runtime` (`plan_pass_runtime`, `plan_r2c_pass_runtime`, `plan_c2r_pass_runtime`) uses run-time kernels
only: RChain, resampled and composite transforms over RChain, the four-step algorithm over RChain. Its
type depends on the element type and the number of dimensions, not on the length. The specialised plans
are unchanged.

**Why.** A library that holds passes of many lengths in one container (as NFFT.jl does for its boxes)
has a container of an abstract or length-dependent type, and `juliac --trim` cannot resolve the calls
through it. The first attempt was a keyword `runtime = true`; the verifier then still checks the
specialised branch, whose kernel types depend on the length, so the separate functions were needed.
A probe library compiled with `juliac --trim=safe` holds run-time pass plans in a vector, applies them,
and matches the direct DFT to 3·10⁻¹⁴ when called from C. Planning on 64 × 64 × 64 views is 1.8 µs for
`d = 1` and 0.9 µs for `d = 2` on the M1 (the specialised plan: 4.7 µs and 2.8 µs). Applying the
specialised and the run-time plans is within noise of each other on the same views.

**Costs.** For real lengths with large prime factors, the run-time kernel is one resampled transform,
without the composite split of the specialised plan.

**Kernel unions are split by hand (0.3.1).** The kernel field of a run-time plan is the union
`RPassKern`, ten concrete types since 0.3.0 (the leftover of a composite is batched or lane by lane,
with table or polynomial weights, or Bluestein). Inference splits unions of at most four types; above
that the closures that run the lines on the tasks and the `Composite` constructor became dynamic calls,
and `juliac --trim=safe` rejected them. `runtime_kernel` and `run_pass!` therefore branch on each
concrete type with `isa`, so every call below the branch is static. libfftl does not build run-time pass
plans and did not show the regression; `libfftl/probe/` (a vector of run-time pass plans of
Float32/Float64, complex and real, applied with `mul!` and called from C) is built in the libfftl
workflow with `--trim=safe` and keeps these paths trimmable. A new kernel type in `RPassKern` needs a
branch in both functions.

## x86 instruction sets come from the code generation target

**Decision (2026-11-20).** `HAS_AVX2`, `HAS_AVX512` and `HAS_ZMM` (512-bit registers, 64-byte
kernels) require the feature both in CPUID and in Julia's code generation target. The target is
checked with `Core.Intrinsics.have_fma` and by compiling three small functions and searching the
machine code: a 256-bit integer addition (`vpaddd ymm`, AVX2), a 512-bit addition (a `zmm`
register) and an unsigned integer to `Float32` conversion (`vcvtudq2ps`, AVX-512F). The 512-bit
`addsub` is the generic `fma(c, (-1, 1, …), a)` instead of the `vfmaddsub` intrinsic: the same
exact result in one instruction, and LLVM can split it.

**Why.** Julia can compile for fewer features than the CPU reports. Since LLVM 18, 512-bit
registers need the feature `evex512`, which LLVM derives from the CPU name; Julia 1.13 compiles
for `znver3` on a Zen 4 Ryzen 5 PRO 215, so the target has the AVX-512 instructions but no
512-bit registers, and FFTL 0.3.1, which read CPUID only, aborted while precompiling (issue #59:
"LLVM ERROR: Do not know how to split the result of this operator!"). `-C` gives the same kind of
mismatch: with `-C x86-64` on an AVX2 machine the SSE3 `addsub` intrinsic failed ("Cannot select:
X86ISD::ADDSUB"). A list of CPU names without 512-bit registers (#61) fixed the reported machine;
the compiled probes replace it because they need no update for new CPU names and also cover `-C`.
Julia exports no query for the target's features besides FMA. `llc` 20 gives the expected probe
results for x86-64, sandybridge, haswell, znver3, znver3 with the AVX-512 features (instructions
but no `zmm`), znver4, skylake-avx512 and x86-64-v4. CI runs the tests with `-C x86-64` and
`-C haswell`; the second covers an AVX-512 target only when the runner's AVX-512 is usable, which
the test log reports.

**Costs.** Three small compilations at precompile time. aarch64 is unchanged: `FCMA` still comes
from the platform (Apple) or `/proc/cpuinfo`, so a target without it needs
`cpu_features = "baseline"`.

## The interface: FFTW.jl's names, FFTL's own functions, AbstractFFTs as a backend

**Decision (2026-11-06).** FFTL exports FFTW.jl's names (`fft`, `bfft`, `ifft`, `rfft`, `brfft`,
`irfft`, the `plan_` and in-place forms, the `dct` family, and the AbstractFFTs helpers), so `using FFTL`
can take the place of `using FFTW`. `r2r`, the kinds, the flags and `set_num_threads` stay public with
the prefix, as in FFTW.jl. The DFT and DCT functions are FFTL's own, not AbstractFFTs's; the package only
does `import AbstractFFTs`, never `using AbstractFFTs` or `import AbstractFFTs: fft`. Generic code that
calls `AbstractFFTs.fft` reaches FFTL through methods of `plan_fft` and its relatives for
`AbstractArray`s of floating-point numbers (`src/abstractffts.jl`), which are less specific than
FFTW.jl's `StridedArray` methods: with FFTW loaded, the generic functions take FFTW for its arrays and
FFTL for the rest.

**Why, and what was rejected.**
- Exported names that are AbstractFFTs's functions (re-exported bindings) made `FFTL.fft === FFTW.fft`:
  any dependency that loads FFTW would take the standard arrays away from code that wrote `using FFTL`,
  and the GPU extension's methods would have landed next to CUDA.jl's.
- Methods with FFTW.jl's exact signatures: the package loaded last overwrites the other for the whole
  process, and a package depending on both fails to precompile ("Method overwriting is not permitted
  during Module precompilation").
- Methods are global per process, so this is the only arrangement in which a scope with `using FFTL`
  reaches FFTL whatever a dependency loads. Tested: with `B -> FFTL` and `B -> A -> FFTW`, B gets FFTL and
  A gets FFTW; a scope that loads both must qualify the name.

## GPU: large prime factors in multi-dimensional transforms

**Decision (2026-11-14).** In the KernelAbstractions extension:

- **Ragged lanes.** A one-pass kernel takes the lines of a dimension in memory order with any number
  of lines per workgroup; the lanes past the last line repeat it and store nothing new. It is used
  where the old rule (the lines per workgroup divide the line count) leaves fewer than four lines per
  workgroup, and in the fused convolution kernels.
- **Rader's algorithm** for a prime length ``p`` whose ``p - 1`` has prime factors up to 13 and fits
  one pass: the cyclic convolution of length ``p - 1`` in one kernel, with the same structure as the
  fused Bluestein kernel (permuted loads and stores from a table, ``X_0`` from the forward result).
  A single line of a prime above 512 keeps Bluestein's algorithm.
- **Balanced radices** in the fused Bluestein and Rader kernels: the fewest stages of radices up to 16,
  the smallest largest radix among them (1008 as ``[12, 12, 7]``, 100 as ``[10, 10]``). Ordinary passes
  keep the chain of small radices.
- **Odd real transforms by a DFT of ``n`` per two lines.** r2c, c2r, DCT-II and DST-II of odd length
  pack two real lines into one complex line (Makhoul's permutation for DCT-II/DST-II) instead of a
  complex DFT of ``2n`` (DCT-II/DST-II) or of each real line (r2c/c2r). With a fused line plan the
  packing and the separation of the pair run inside that kernel.
- On Apple GPUs the Bluestein length is the next power of two when it fits one pass.

**Why.** On a GPU, multi-dimensional transforms with a dimension of 101 or 1009 were 5–20× slower than
cuFFT or VkFFT (harness dev runs on an NVIDIA RTX A6000 and an Apple M1 Max). The causes, measured one
by one on the M1 Max:

- A prime line count (101, 101²) left one line per workgroup, 14 threads for a pass of 224: passes of
  128 and 224 along a stride of 101 ran at 145 GB/s, along a stride of 128 at 470 GB/s. With ragged
  lanes the stride of 101 runs at 470 GB/s.
- Bluestein's convolution needs a length of at least ``2p - 1`` (224 or 256 for 101), Rader's ``p - 1``
  (100): 101³ dimension 2, 89 µs against 141 µs.
- In the fused kernels the split of the length into radices decides the speed: one thread per
  butterfly of the largest radix, so a small radix next to 16 takes many rounds per thread (1009²
  dimension 1: 1008 as ``[12, 12, 7]`` 141 µs, as ``[8, 2, 9, 7]`` 249 µs; 101³: 224 as ``[16, 2, 7]``
  335 µs, 256 as ``[16, 16]`` 142 µs). A single line runs in one workgroup, where more threads win, so
  ordinary passes keep many small stages (r2c 3000, a line of 1500: 300 threads 41 µs, 100 threads 58 µs).
- Code size: loops over long lines unrolled at generation (1009 elements, 84 threads) made the fused
  kernel slower than separate kernels; as loops in the kernel the packed kernel is faster.

Measurements (`Float32` unless noted; µs; harness timing, back-to-back transforms):

| case | before | after | fastest other library |
|---|---|---|---|
| Apple M1 Max, c2c 101³ | 1333 | 222 | 228 (VkFFT) |
| Apple M1 Max, REDFT10 101³ | 3405 | 257 | 210 (VkFFT) |
| Apple M1 Max, REDFT10 1009² | 1592 | 279 | 373 (VkFFT) |
| NVIDIA RTX A6000, c2c 101³ | 372 | 85 | 80.5 |
| NVIDIA RTX A6000, c2c 101³ `Float64` | 3904 | 868 | 935 |
| NVIDIA RTX A6000, REDFT10 101³ | 1035 | 61 | 49 |
| NVIDIA RTX A6000, REDFT10 1009² | 548 | 60 | 61.5 |

Harness dev runs on the M1 Max GPU (341 cases, three rounds, the code before and after measured on the
same day): FFTL's speed-up over the fastest of MPSGraph and VkFFT, geometric mean, went from 0.76 to
1.20 on the non-smooth sizes, from 1.08 to 1.20 on the held-out sizes (not used during this work), and
stayed at 1.52/1.54 on the tuned sizes. An A/B over 245 tuned and non-smooth cases against the previous
code, three rounds: geometric mean of the time ratio 0.95; cases above 1.1 were within the noise of the
previous code in four further rounds.

**Provenance.** Rader's algorithm (1968) inside the radix kernels instead of Bluestein, and the limit of
13 for the prime factors of ``p - 1``, follow the VkFFT paper (D. Tolmachev, IEEE Access 11, 2023,
§IV.A); the limit was confirmed by measurement (139, with ``138 = 2·3·23``, is 1.7× slower with Rader).
No VkFFT code was read. Ragged lanes, the packed odd real transforms and the radix split were found by
measurement before the paper was read.

**Not done.** Rader for primes whose ``p - 1`` has a factor above 13 (REDFT10 139×117×156 is at 0.92 of the
fastest library on the M1 and 2.3× slower than it on the A6000), and for a ``p - 1`` beyond one pass. The
radix split of ordinary passes on many lines. The length rule for Bluestein on CUDA (224 kept there).

## GPU: small real transforms in one launch

**Decision (2026-11-15).** A real transform along the first dimension (r2c, c2r, DCT-II, DST-II)
runs in a single kernel launch wherever its complex DFT is a single kernel:

- **Odd lengths:** a plain one-pass kernel packs two real lines into one complex line, as the fused
  kernels already did.
- **Even lengths whose half is a Rader or one-pass Bluestein length:** that fused kernel reads the
  real line as a complex line of half the length (Makhoul's permutation for DCT-II and DST-II) and
  separates the result in its last loop.
- **Less host work per call:** no tuple slices and a function barrier in the r2r `mul!`, and
  user arrays reinterpreted on the device instead of on the host.

**Why.** Small GPU transforms are bound by the host's launch rate. On an NVIDIA RTX A6000 with an
AMD EPYC 7763 host, a raw CUDA launch costs about 2.3 µs of host time and a KernelAbstractions launch
about 3.8 µs, while the kernels of these transforms run for 1.5–3 µs. FFTL ran a pack kernel, the
DFT and a post kernel, three launches where cuFFT and VkFFT use one: c2r 21 `Float32` took 14 µs
against 2.3 µs.

Measurements on the NVIDIA RTX A6000, µs. Interleaved, pinned to one core, 50 ms warm-up, blocking
wait, median of 7 samples of 100 back-to-back transforms; "before" is the previous `main`:

| case | before | after |
|---|---|---|
| r2c 27 `Float32` | 14.5 | 3.48 |
| c2r 225 `Float32` | 14.7 | 3.41 |
| REDFT10 21 `Float32` | 17.8 | 3.60 |
| REDFT10 74 `Float32` | 19.7 | 5.65 |
| r2c 32 `Float32` | 4.69 | 3.62 |
| REDFT10 21 `Float64` | 17.9 | 4.75 |
| controls: c2c 16, 128; REDFT10 64; r2c 37 | | 0.97–1.01 × before |

On the Apple M1 Max GPU, 25 cases: geometric mean 0.79 of the previous time (c2r 21 21.0 → 8.1 µs),
controls 0.97–1.00.

**Not done.** About 1 µs per call above cuFFT and VkFFT remains on the single launch. Real
transforms along other dimensions, and multi-pass lines, keep their pack and post kernels.
Multi-dimensional small cases are bound by the device, not by launches: REDFT10 37×37 runs two Rader
passes, 11.7 µs against 7.0 µs.

## GPU: scratch passed per call, and plans over selected lines

**Decision (2026-12-01).** GPU plans serve as the FFT of a GPU NFFT, which needs two things
the vendor FFTs offer and FFTL's plans did not:

- **Less device memory.** A chain of passes keeps its intermediate results in the output array
  where they have the plain layout; going backwards from the output, each intermediate takes the
  output array unless the pass reading it writes the output, and then one buffer. A plan holds
  one buffer of the array's size instead of two (padded intermediates on Apple GPUs keep two).
  With `buffers = false` a plan holds none: the caller passes a scratch array per call
  (`mul!(y, p, x, scratch)`, at least `scratch_size(p)` elements), so a forward and a backward
  plan, or the r2c, c2r and complex plans of one real NFFT, share one array. An r2c or c2r plan
  lays out its half-spectrum buffer, its two line buffers and its inner plans' scratch in that
  array; the inner plans that never run at the same time overlap.
- **Selected lines.** A plan along one dimension takes `lines`, the index ranges in the other
  dimensions (a periodic wrap is a pair of ranges). The passes run on the compact array of the
  selected lines; only the first pass reads `x` and the last writes `y` through a map from the
  compact to the full index. The map is a type parameter of the generated kernels: per group of
  dimensions a remainder and a quotient by a constant and one comparison per wrapped range, in
  the same place as the index map of the padded layout. Consecutive whole dimensions form one
  group. The selection logic stays with the caller (as with the CPU's pass plans on views); a plan
  over all lines is the plain plan.

**Why.** For an oversampled grid of size 2N in each dimension whose nonzero values lie in a box of
size N, the NFFT transforms one quarter of the lines along its first dimension and half along the
second. Without selected lines a GPU plan transformed the whole grid. Without shared scratch an
NFFT plan held 2.3–3.1 times the device memory of one on the vendor FFT.

Measurements on the Apple M1 Max GPU, `Float32`, median of 15 samples:

| case | µs |
|---|---|
| 256³ along dim 1, all lines / a quarter (box of 128 in dims 2, 3) / the same quarter as a contiguous array | 755 / 163 / 172 |
| 256³ along dim 2, all lines / half / contiguous | 745 / 383 / 378 |
| 256³ along dim 3 (two passes), all lines / half / contiguous | 1485 / 770 / 757 |
| 3-D pruned (dims 1, 2 on quarter and half, dim 3 full) / full 3-D, 128³ · 256³ · 512³ · 128³×8 | 0.78 · 0.69 · 0.69 · 0.70 |

The map costs nothing measurable. What remains is the full pass along the last dimension, which
takes two passes at this size; transforming that dimension first, on a quarter of the lines,
would bring the sum to about half of the full transform.

Keeping intermediates in the output array changed the full transforms on the M1 Max (interleaved
runs, main against the change, median of three processes): 128³ 0.84, 2^22 0.96, 2^20, 512²,
4096², 64³, 256³ and 128³×8 0.99–1.00, 2048² 1.07. The 2048² case depends on where the buffers
lie: its last pass (power-of-two stride) takes 148 to 282 µs depending on the address of the
array it reads, with the same kernel, so the order of allocation decides it on either version.
The padded intermediates from half the system level cache on (next section) remove that.

**Status of `lines`.** Experimental. Unlike the scratch array, which the vendor FFTs offer too
(a work area set by the caller), no FFT library we know has this form: FFTW and cuFFT express
boxes of lines through batches and strides, one plan per box, and not a periodic wrap. Before it
is stable the CPU plans should take the same keyword, so that one interface serves both, and
its use in the NFFT should show that the form fits. Each selection compiles its own kernels, which
suits fixed selections (one per plan) and not selections that change from call to call.

**Not done.** `lines` works with complex plans along one dimension; real and real-to-real plans
and in-place transforms (`mul!(x, p, x)`) are not covered. The r2r plans keep their own buffers.

## GPU: other floating-point element types

**Decision (2026-12-13).** The KernelAbstractions plans take, besides `Float32` and `Float64`,
the isbits floating-point types of the generic CPU path (`FFTL.generic_float`, so not
`Float16`) that convert from `BigFloat` and have a method of `precision` (which sets the
precision of their tables). For these types:

- **Tables and constants beyond `Float64`.** The codelet generator computes its constants in the
  number type it is given (`codelet(r, σ, BigFloat)`), and the kernel generator converts the
  literals to the element type. The twiddle tables (passes, Bluestein, the real and
  real-to-real hooks, the four-step) of types of at most 106 bits (`precision(T)`) are products
  of two correctly rounded double-`Float64` roots from two tables of about ``\sqrt{2b}`` entries
  per denominator ``b`` (the product form of [Plan tables of long lines from a few exact
  values](@ref)), within a few units of ``2^{-106}``; other types take one `BigFloat` `cispi` per
  entry. `BigFloat` values are computed in one precision scope per table and codelet, of
  `precision(T) + 64` bits, at least 256.
- **Local radices up to 4** for the power-of-two part of the chains (`GENERIC_RMAX`, carried in
  the plan's `Limits` as `rmax`, from which the kernels and their twiddle tables take it), **no
  radix 9** (each factor 3 alone), and **radix 2** for the power-of-two part of 5-smooth lengths
  with a factor 5 and a power-of-two part of at least 8 (`local_radices`).
- **Pass rules within the workgroup memory of the type.** The Apple and generic pass rules take
  a pass of up to 2048 (lengths up to 2²¹) or 1024 points only where that many values fit a
  workgroup; values of more than 16 bytes (`Float32x3`: 24, 1365 per 32 KB) fit fewer.
- **Bluestein where Rader would run.** Rader's kernel reads its permutations as integers stored
  in the element type (`unsafe_trunc`); the other types take Bluestein's algorithm for those
  lengths. Primes up to 31 keep their codelets.
- **No raw CUDA kernels.** Some raw kernels compute twiddles on the device in the element type;
  the other types run through KernelAbstractions' launches, with static workgroup memory only.

`Float32` and `Float64` keep their rules, tables and literals: their kernels and results are
unchanged (bitwise, 36 transforms in both types on the KernelAbstractions CPU backend and 17 in
`Float32` on an Apple M4 Max: complex with Rader and Bluestein lengths, real, DCT/DST kinds).

**Why.** GPUs without `Float64` (Apple) or with slow `Float64` reach more than single precision
with double-word types, the unevaluated sum of two `Float32` values, about 48 bits
(MultiFloats.jl's `Float32x2`; `Float32x3` about 70). The kernels are generic in the element
type, but every table and constant came from `Float64`, which limited `Float32x3` to about
``10^{-16}``.

Accuracy on the Apple M4 Max GPU, relative 2-norm against FFTL's generic `Float64x2` transform
(complex, r2c and DCT-II: 4096, 1000, 101, 32³, 100×30; real-to-real: DCT-I to IV, DST-I,
DCT-II × DST-III in 2-D, 511 to 1024 points) or against `Float64` FFTW (larger sizes):

| type | small sizes | real-to-real | 6673 to 4096², held-out and grids |
|---|---|---|---|
| `Float32x2` | ``4.9`` – ``6.7 \cdot 10^{-15}`` | ``3.6`` – ``6.2 \cdot 10^{-15}`` | ``6.8 \cdot 10^{-15}`` – ``1.2 \cdot 10^{-14}`` |
| `Float32x3`, tables and constants from `Float64` | about ``10^{-16}`` | | |
| `Float32x3` | ``1.4`` – ``2.4 \cdot 10^{-22}`` | ``1.1`` – ``1.9 \cdot 10^{-22}`` | |

The test type of `test/doubleword.jl` (two `Float64`) has errors of ``2 \cdot 10^{-32}`` on the
CPU backend, and ``2`` to ``4 \cdot 10^{-16}`` with `Float64` tables or constants; the tests check
``10^{-29}``. The double-`Float64` roots are within ``2.2 \cdot 10^{-32}`` of 256-bit values
(12 000 random indices, denominators 7 to 2²⁴ + 3).

**The local radix.** Interleaved A/B on the M4 Max GPU, the held-out sizes of
`bench/harness/heldout.txt`, timed as `bench/harness/gpu.jl` does (median of seven samples of
back-to-back transforms with one synchronisation, after 50 ms of the same transform; max-norm
error against `Float64` FFTW as validity): one process per variant and round, four rounds
(order reversed every other round), the median over the rounds. Variants: the largest radix of
the power-of-two part 16 (the rule of `Float32`), 8 and 4, and 16 and 4 run twice (A/A).
`Float32x2`, complex, µs:

| size | radix 16, µs | 8, µs | 4, µs | 8 / 16 | 4 / 16 |
|---|---|---|---|---|---|
| 558 | 131.6 | 131.8 | 131.7 | 1.00 | 1.00 |
| 3040 | 65.4 | 65.4 | 63.4 | 1.00 | 0.97 |
| 21 | 9.6 | 9.7 | 9.7 | 1.00 | 1.01 |
| 104 | 26.0 | 26.0 | 27.3 | 1.00 | 1.05 |
| 27 | 12.5 | 12.6 | 12.6 | 1.00 | 1.01 |
| 1014 | 43.4 | 43.4 | 43.4 | 1.00 | 1.00 |
| 2695 | 39.1 | 39.0 | 39.1 | 1.00 | 1.00 |
| 775 | 135.2 | 135.8 | 135.5 | 1.00 | 1.00 |
| 2376 | 37.7 | 37.7 | 37.7 | 1.00 | 1.00 |
| 57 | 43.3 | 43.3 | 43.3 | 1.00 | 1.00 |
| 578 | 60.7 | 60.7 | 60.7 | 1.00 | 1.00 |
| 225 | 19.5 | 19.5 | 19.5 | 1.00 | 1.00 |
| 92935 | 275.8 | 199.3 | 141.1 | 0.72 | 0.51 |
| 6673 | 147.4 | 82.5 | 56.6 | 0.56 | 0.38 |
| 40440 | 180.6 | 83.3 | 63.0 | 0.46 | 0.35 |
| 20819 | 155.6 | 78.1 | 50.0 | 0.50 | 0.32 |
| 601×323 | 517.9 | 516.9 | 503.2 | 1.00 | 0.97 |
| 1124×314 | 1099.2 | 702.3 | 522.1 | 0.64 | 0.47 |
| 1230×1242 | 3221.7 | 2653.4 | 2546.2 | 0.82 | 0.79 |
| 1412×372 | 1743.1 | 1191.8 | 1093.9 | 0.68 | 0.63 |
| 70×45×80 | 148.2 | 107.7 | 106.4 | 0.73 | 0.72 |
| 139×117×156 | 3134.6 | 3141.5 | 3251.9 | 1.00 | 1.04 |
| 124×38×100 | 1441.5 | 1440.5 | 1441.3 | 1.00 | 1.00 |

Where the chains are the same under all caps (11 of the 23 sizes: odd lengths, or powers of
two below the cap) the times are the same. Summary (geometric mean of the ratio to radix 16,
best case, A/A band of the two controls):

| case | 8 / 16 | 4 / 16 | best 4 / 16 | A/A |
|---|---|---|---|---|
| `Float32x2` c2c | 0.85 | 0.79 | 0.32 (20819) | 0.99–1.01 |
| `Float32x3` c2c | 0.81 | 0.71 | 0.26 (92935) | 0.99–1.24 |
| `Float32x2` r2c | 0.90 | 0.84 | 0.34 (20819) | 0.91–1.06 |

Radix 4 is slower than 16 in two cases, outside their A/A band: 104 (1.05 in `Float32x2`, 1.09
in `Float32x3`) and 139×117×156 (1.04 c2c, 1.03 r2c in `Float32x2`). Radix 8 had neither, and
was slower than radix 4 wherever the chains differ. The errors are the same under all caps.

**Radix 9 and radix 2.** In a pass the largest radix sets the threads (``W = ⌈G R / r_{max}⌉``),
and a stage of a smaller radix runs several rounds of butterflies per thread. Single passes of
every 5-smooth length from 16 to 1024 (one pass along contiguous and along strided lines, about
2²¹ `Float32x2` or 2²⁰ `Float32x3` values, two interleaved rounds, the faster round) under four
chains: the rule above (radix 4, radix 9), radix 2, and each without radix 9; 304 cases.
Without radix 9 the passes take 0.89 (`Float32x2`) and 0.77 (`Float32x3`) of the time,
geometric mean, down to 0.31 (81) and 0.34 (576 strided). Radix 9 was faster beyond the noise
(1.04, for 800, whose chain is the same either way) in two cases: 144 contiguous 1.09 and 324
strided 1.16, both `Float32x2`. Radix 2 is faster where a factor 5 sets the threads and the
power-of-two part is at least 8 (160 strided 0.75, 640 0.75–0.78, 480 0.74–0.80; `Float32x3`
320 strided 0.53) and slower for powers of two and 2ᵏ·3 (768 strided 1.35, 256 1.26). The rule
(no radix 9; radix 2 for such lengths) takes 0.865 and 0.736 of the time, against 0.851 and
0.711 for the faster of the two caps per length.

Held-out A/B as above (one process per variant and round, four rounds in random order, A/A for
both variants), against the plan of the radix-4 rule, on sizes drawn for the purpose: 7-smooth
grids (3-D edges 16 to 256, 2-D 64 to 2048), 7-smooth lines of 2¹⁰ to 2²¹, and general sizes
as `bench/harness/make_heldout.jl` draws them. A first draw (seed 20261213) tested radix 2 for
any odd prime of at least 5; with a factor 7 it was slower (1792×500 1.12 `Float32x2`, 1.38
`Float32x3`; 112×75×28 1.07, 1.05; 1400 1.05; 19×111×56 1.05): a radix-7 pass keeps radix 4,
the rule above. A second draw (seed 20261214) tested the rule as it stands; ratio of times,
geometric mean (range), A/A band of the two controls:

| case | new / radix-4 rule | A/A |
|---|---|---|
| `Float32x2` c2c | 0.935 (0.67–1.02) | 0.99–1.01 |
| `Float32x3` c2c | 0.854 (0.59–1.06) | 0.99–1.03 |
| `Float32x2` r2c | 0.919 (0.65–1.09) | 0.96–1.02 |

Largest gains: 225³ `Float32x3` 25.4 → 15.1 ms, 1080 0.61–0.67, 17010 0.63–0.80, 252×392
`Float32x3` 0.63, 54×27×250 0.69–0.79. The one regression outside the A/A band is 306 = 2·9·17
(1.02 c2c, 1.06 `Float32x3`, 1.09 r2c): its radix 17 sets the threads, and two radix-3 stages
take more rounds than one radix 9. (1323 = 27·49, also with a larger prime, took 0.72 and 0.65
without radix 9 in the first draw.) The errors are the same.

**Plan time**, the second plan of a size (tables only, kernels compiled), `Float32` /
`Float32x2` / `Float32x3`, ms: 128³ 0.1 / 0.2 / 0.2, 4096² 0.4 / 0.2 / 0.3, c2c 2²⁰ 0.2 / 0.4 /
0.4, r2c 2²² 15 / 162 / 185, c2c 1000003 (Bluestein) 11 / 41 / 67. With one `BigFloat` `cispi`
per entry (3 µs each) `Float32x2` took 8.1 s for r2c 2²² and 3.9 s for 1000003.

**Speed** against `Float32` with these rules (M4 Max, back-to-back as above, two processes;
`Float32` / `Float32x2` / `Float32x3`, ms): 64³ 0.018 / 0.063 / 0.18, 120³ 0.108 / 0.59 / 1.84,
128³ 0.130 / 0.54 / 1.71, 160³ 0.36 / 1.46 / 4.11, 180³ 0.82 / 2.42 / 7.9, 256³ 2.43 / 5.04 /
13.6, 2048² 0.38 / 1.40 / 3.91, 4096² 1.82 / 6.07 / 15.7, 2²⁰ 0.061 / 0.281 / 0.87: `Float32x2`
takes 2.1 to 5.4 times as long as `Float32`, `Float32x3` 5.6 to 17 times. On the CPU of the same
machine the `Float64` plans of FFTL on all threads took 0.33, 0.77, 1.02, 2.06, 2.79, 9.1, 2.7,
11.3 and 0.78 ms: `Float32x2` on the GPU was faster for each size.

**Not done.** Other pass rules for these types beyond the local radices (the `Float32` rules,
measured on an M1 Max, decide the passes; per-step timing of 160³ `Float32x2` found nothing
better than the rule above among other splits, workgroup sizes, thread caps and layouts).
Balanced chains for lengths with a larger prime (306). The one-kernel Bluestein kernels keep
the balanced chains of `Float32` (radices up to 16, radix 9) for these types, not measured.
Rader's algorithm for these types (an integer table). CUDA, ROCm and oneAPI, and types whose
arithmetic does not compile for a device, are not tested; on backends that report no device
limits (ROCm, oneAPI, the CPU backend) these types assume 32 KB of workgroup memory.

## GPU: limb arithmetic for double-word types

**Decision (2026-12-14).** A double-word type opts in through a trait: `FFTL.double_word(T)`
returns the limb type `F` (`nothing` by default), and `FFTL.dw_limbs(x)` and
`FFTL.dw_value(T, hi, lo)` take a value apart and put it together. FFTL contains no double-word
type and depends on no package that has one. For MultiFloats.jl's two-limb types (`Float32x2`,
`Float64x2`) FFTL has a package extension, `FFTLMultiFloatsExt`, so that no user defines FFTL's
methods for another package's type; it reads the limbs from MultiFloats' field `_limbs`, which
MultiFloats does not document, and the tests check the round trip. Other double-word types add
the three methods where they are defined; the test type of `test/doubleword.jl` does. For such
types:

- **The butterflies and twiddle products compute on the limbs** (`Kernels.Limbs`, an
  internal pair type of the kernels, not an element type). A sum is the error-free `two_sum` of
  the high limbs, with its error and the sum of the low limbs added to the low limb (8 `F`
  operations); a product is the high product with its FMA error and the two cross terms in the
  low limb (4 operations, the product of the low limbs is dropped). The pair is not normalized
  between operations. The type's own operations (MultiFloats: 20 for a sum) normalize after each.
- **Normalization once per butterfly output**: each value stored to workgroup or global memory
  goes through `fast_two_sum` and `dw_value`.
- **Twiddles and codelet constants as before**: double-word values rounded from the
  double-`Float64` tables (within a few units of ``2^{-106}``), read through `dw_limbs`; the
  codelet constants are pairs of `F` from the `BigFloat` literals.
- **Radices above 19 in a chain of several stages** (23, 29, 31) keep the type's operations for
  that stage (`LIMB_MAX_RADIX`); a chain of one stage computes on the limbs whatever its radix.
- **Everything else unchanged**: the pass, radix and workgroup rules of these types; the hooks
  of real transforms and Bluestein's chirps use the type's operations; types without the trait
  (`Float32x3`) and `Float32`, `Float64` run the same kernels as before. The internal keyword
  `limbs = false` of `KAPlan` (reachable through `plan_ka`, not part of the documented interface)
  turns the limb arithmetic off (for A/B measurements).

**Why.** A `Float32x2` butterfly with the type's operations spends most of its instructions on
normalizations that an FFT does not need: its error is measured against the norm of the input,
and an unnormalized pair whose low limb holds a few units of ``2^{-24}`` of the operands keeps
errors of order ``2^{-48}`` of them. The limb arithmetic lives in FFTL's kernels, and the type
in the package that owns it: FFTL stays free of a dependency on any multi-word package, and any
double-word type, of `Float32` or `Float64` limbs, can opt in.

**Measurements** on the Apple M4 Max GPU (Metal), `Float32x2` (MultiFloats.jl through
`FFTLMultiFloatsExt`), complex forward transforms, the protocol of
[Performance](@ref "Benchmark protocol"): one process per variant, four rounds, the order of the
processes rotated from round to round and reversed every other round, the median over the rounds.
In a process each size runs for one second (sustained load, full GPU clock), then seven samples of
back-to-back transforms with one synchronisation (about 30 ms each, the time per transform), and
the median of the samples. Variants: the limb arithmetic and the type's own operations (the trait
switched off for `Float32x2` in that process), each twice (A/A); `Float32`; and the `Float64`
transforms of FFTL and of FFTW (`MEASURE`) on the CPU with 16 threads. Each size is checked against
the `Float64` transform of FFTW (max-norm). GPU otherwise idle; another process kept one CPU core
busy (load average 2.8 to 3.8 outside the CPU variants).

| size | before, ms | after, ms | after / before | A/A (before, after) |
|---|---|---|---|---|
| 64³ | 0.0612 | 0.0426 | 0.70 | 1.01, 1.00 |
| 96³ | 0.230 | 0.153 | 0.67 | 1.02, 1.01 |
| 128³ | 0.539 | 0.400 | 0.74 | 1.06, 1.02 |
| 160³ | 1.449 | 1.183 | 0.82 | 1.01, 1.01 |
| 180³ | 2.388 | 1.723 | 0.72 | 1.00, 1.00 |
| 256³ | 5.00 | 4.82 | 0.96 | 1.00, 0.98 |
| 270² | 0.0369 | 0.0217 | 0.59 | 1.00, 1.00 |
| 540² | 0.114 | 0.069 | 0.61 | 1.00, 1.00 |
| 1080² | 0.449 | 0.262 | 0.58 | 1.00, 1.00 |
| 1458² | 0.701 | 0.447 | 0.64 | 1.00, 1.00 |
| 1620² | 1.110 | 0.689 | 0.62 | 0.99, 1.00 |
| 2048² | 1.374 | 0.972 | 0.71 | 0.99, 1.00 |
| 2160² | 1.894 | 1.356 | 0.72 | 1.00, 0.99 |
| 3080² | 6.02 | 3.21 | 0.53 | 1.00, 1.01 |
| 3200² | 4.32 | 3.11 | 0.72 | 1.01, 1.02 |
| 4096² | 6.03 | 4.83 | 0.80 | 1.00, 1.00 |
| 2²⁰ | 0.277 | 0.170 | 0.61 | 1.01, 1.02 |

Geometric mean 0.68 (0.53 to 0.96; A/A 0.98 to 1.06). 256³ is bound by memory bandwidth. Against
`Float32` `Float32x2` now takes 2.0 (256³) to 4.0 (1080²) times as long. The `Float64` transforms
on the CPU (FFTL / FFTW, ms): 64³ 0.157 / 0.292, 128³ 1.08 / 1.86, 256³ 9.79 / 15.3, 1620² 1.48 /
2.12, 2048² 2.77 / 3.46, 3200² 6.87 / 8.50, 4096² 11.95 / 15.86, 2²⁰ 0.81 / 1.47; `Float32x2` on the
GPU takes 0.21 (2²⁰) to 0.56 (180³, 3080²) of FFTL's time on the CPU.

Held-out sizes, drawn before this run (seed 20261217, 26 sizes, the rules of
`bench/harness/make_heldout.jl` with the ranges of this decision: 1-D lengths log-uniform from 16
to 2²¹, smooth or with a prime factor above 31; 2-D up to 3000, 3-D up to 200; sizes of the table
above and of the tuning runs below excluded). Ratio after / before, geometric mean (range), A/A of
both variants:

| set | after / before | A/A |
|---|---|---|
| complex, held-out draw 20261217 (26 sizes) | 0.65 (0.36–1.23) | 0.96–1.04 |
| r2c 2048², 1620², 1458², 128³, 2²⁰, 1230×1242, 6673, 139×117×156 | 0.66 (0.52–0.77) | 0.96–1.07 |

25 of the 26 held-out sizes are faster (140: 0.36, 136×126×98: 0.49). One is slower, outside the
A/A band: 23×198×188, 1.23 (1.62 against 1.32 ms; all eight runs of each variant within 3 %). Its
first dimension is one radix-23 stage, which computes on the limbs because it is alone in its
chain (`LIMB_MAX_RADIX` applies to chains of several stages), as 29×58 (1.08) in the tuning runs.

Max-norm error against `Float64` FFTW: table sizes ``6.8 \cdot 10^{-15}`` – ``1.0 \cdot 10^{-14}``
before, ``8.2 \cdot 10^{-15}`` – ``1.4 \cdot 10^{-14}`` after; held-out ``2.0 \cdot 10^{-15}`` –
``1.5 \cdot 10^{-14}`` before, ``3.6 \cdot 10^{-15}`` – ``2.0 \cdot 10^{-14}`` after. Per size the
error grows by 0.99 to 2.8 times, most for short lengths, whose error before is the smallest (20:
``2.5`` to ``6.9 \cdot 10^{-15}``; 140: ``4.3`` to ``9.8 \cdot 10^{-15}``).

**Tuning runs.** `LIMB_MAX_RADIX` and the alternatives below were decided with interleaved rounds
in one process (each round one sample per variant in rotated order, median of 9 rounds, A/A within
3 %), on `bench/harness/heldout.txt` (23 sizes) and a draw by the rules above (seed 20261214, 26
sizes): after / before 0.64 (0.45–0.89) and 0.70 (0.48–0.96). With the limb arithmetic in every
stage, 558, 775, 1412×372 and 124×38×100 (a radix-31 stage next to others) took 1.06 to 1.29 times
as long; with radix up to 23, 966×1298 and 138×96×68 (a radix-23 stage next to radix 2 and 3) took
1.13 and 1.19 times as long, and 46³ 1.24, 1288×700 1.10. With radix up to 19 these take 0.66 to
0.92, and only 1472 = [4, 4, 4, 23] loses part of its gain (0.86 instead of 0.66). Outside the sets,
29×58 (a radix-29 pass alone along dimension 1, 1 682 values) took 1.08. Per pass (2048², 1620²,
1458², 2²⁰, 128³), passes of up to 16 points per lane run at 500–620 GB/s, at the bandwidth
`Float32` reaches; long passes (1024 to 2048 points in one workgroup) at 300–430 GB/s. Counted from
the code (not measured), these do about 30 `Float32` operations per element and bit of length,
about 4.4 · 10¹² per second for 2048²: they are bound by arithmetic and, likely, occupancy (a
2048-point `Float32x2` workgroup fills the 32 KB of workgroup memory).

Accuracy, relative 2-norm against FFTL's generic `Float64x4` transform of the same `Float32x2`
input, forward / backward (the max-norm error is at most 1.4 times larger):

| size | before | after |
|---|---|---|
| 1000, 1620, 4096, 2¹⁶ | ``5.1`` – ``6.2 \cdot 10^{-15}`` | ``6.9`` – ``8.3 \cdot 10^{-15}`` |
| 101 (Bluestein) | ``7.9 \cdot 10^{-15}`` | ``8.8 \cdot 10^{-15}`` |
| 270², 512², 1620² | ``5.9`` – ``8.0 \cdot 10^{-15}`` | ``7.8 \cdot 10^{-15}`` – ``1.12 \cdot 10^{-14}`` |
| 64³, 96³, 60×45×30 | ``5.6`` – ``6.5 \cdot 10^{-15}`` | ``7.4`` – ``8.8 \cdot 10^{-15}`` |

In this measure the error grows by a factor of 1.1 to 1.4 (the max-norm errors of the held-out
sizes above, up to 2.8 for short lengths). The test type (two `Float64`) on the CPU backend has
forward errors of ``1.2`` – ``4.9 \cdot 10^{-32}`` (max-norm), against ``0.6`` – ``4.5 \cdot
10^{-32}`` with its own operations.

**Alternatives measured and not taken** (tuning runs as above, A/A within 1 %):

- *Normalizing only at the global stores* (raw pairs in workgroup memory between the stages of
  a pass): 0.96 to 0.98 of the time, but 1.4 to 1.7 times the error (4096: ``1.06 \cdot 10^{-14}``
  instead of ``7.1 \cdot 10^{-15}``; 512²: ``1.28 \cdot 10^{-14}`` instead of ``7.8 \cdot 10^{-15}``).
  Without normalization the low limbs grow from stage to stage, and so do their rounding errors.
- *Fewer twiddle factor tables* (one or two instead of three, fewer products per twiddle):
  0.97 to 1.08 of the time, mixed; the error 0.9 to 1.0 times.
- *A larger radix* for the power-of-two part (8 or 16 instead of 4): 1.0 to 1.6 times the time;
  *radix 9*: 1.03 to 1.11; *without the radix-2 rule for 5-smooth lengths*: 0.99 to 1.04. The
  rules of the previous section stay.
- *More threads per workgroup* (``W = ⌈G R / r_{min}⌉`` instead of ``r_{max}``): 0.86 and 0.90
  for the chains [4, 3, 3, 3] and [4, 3, 3, 3, 3, 5] (1620²), 1.13 to 1.84 for others (chains
  with radix 2, 2048², 128³, 1458²). No rule separated the two groups.

**Twiddle precision.** The twiddles need the full precision of the type. Rounding every table
entry of a plan to ``p`` bits gave (4096, 512², 1620): as built ``7.1`` – ``7.8 \cdot 10^{-15}``,
48 bits ``7.7`` – ``8.2 \cdot 10^{-15}``, 46 bits ``1.3`` – ``1.5 \cdot 10^{-14}``, 44 bits
``3.8`` – ``5.2 \cdot 10^{-14}``, 40 bits ``5.7`` – ``7.9 \cdot 10^{-13}``, 24 bits (the high limb
alone) ``4`` – ``7 \cdot 10^{-8}``. The product keeps both cross terms of the twiddle's limbs.

**Not done.** Passes beyond 2048 points per workgroup: 3200² and 4096² take two passes per
dimension, where `Float32` takes one for the first. Exchanging the high and the low limbs in
two rounds through workgroup memory would fit 4096 values. Thread counts per chain (above). Limb
arithmetic in the hooks of real transforms and in Bluestein's chirp products. A rule for chains of
one stage of radix 23 to 31 along a short first dimension (23×198×188: 1.23, 29×58: 1.08), which
two sizes do not decide; 31³, 1024×29 and 2048×23 gained (0.54 to 0.59 in the tuning runs). CUDA is
not measured.

## GPU: in-place plans keep their output array

**Decision (2026-12-17).** `InplacePlan` of a GPU plan (KernelAbstractions: `KAPlan`, `KAR2RPlan`
and their scaled inverses) keeps the output array that it makes at its first call and writes it
with `mul!`, then copies it back into `x`. It makes a new one when `x` changes its type or size;
an `x` whose type `similar` does not return (a view, a reshaped array) gets a new one per call,
as before.
The other plans are unchanged: the complex and real-to-real CPU plans of strided arrays run with
`y === x`, and the generic ones make a new array per call (`copyto!(x, p * x)`), so an in-place CPU
plan may still run on several tasks at once.

**Why.** The GPU plans run out of place only, and `copyto!(x, p * x)` allocates a device array per
call, which can cost more than the transform. Interleaved A/B on the Apple M4 Max GPU, `Float32`,
under the protocol of [Performance](@ref "Benchmark protocol") (one process per variant, four
rounds in rotated order, A/A for both variants; timing as `bench/harness/gpu.jl`, after one second
of the same transform), ms:

| size | new array per call | kept array | kept / new | A/A (new, kept) | out of place |
|---|---|---|---|---|---|
| 129×257×257, dim 2 | 1.88 | 0.756 | 0.40 | 1.00, 1.00 | 0.305 |
| 256³ | 5.41 | 3.06 | 0.57 | 1.01, 1.01 | 2.33 |
| 128³ | 1.43 | 0.476 | 0.33 | 1.01, 0.99 | 0.113 |
| 64³ | 0.291 | 0.203 | 0.70 | 1.00, 0.99 | 0.017 |
| 1024² | 0.742 | 0.307 | 0.41 | 1.03, 0.98 | 0.051 |
| 4096² | 4.67 | 2.45 | 0.52 | 1.00, 1.00 | 1.75 |
| 2²⁰ | 0.731 | 0.317 | 0.43 | 0.98, 0.99 | 0.058 |
| 4096 | 0.112 | 0.121 | 1.08 | 1.01, 0.88 | 0.005 |

4096 points are a tie (inside the A/A band of the kept array). The out-of-place column is
`mul!(y, p, x)` into an array the caller keeps.

**Not done.** A small in-place transform takes 0.12 ms against 0.005 ms out of place (4096
points); the difference is presumably the copy back into `x` (not measured separately). Running
the last pass of the plan into `x`, from its own buffers, would remove it. `plan_dct!` and
`plan_idct!` (`OrthoDCTPlan`) and `plan_r2r!` of complex GPU arrays still make a new array per
call. The kept array costs device memory of the array's size per in-place plan, and as much again
for its inverse.

## Scope
## GPU: padded intermediates from half the system level cache (Apple)

**Decision (2026-12-01).** On Apple GPUs the intermediate arrays of a multi-dimensional plan use
the padded layout (64 elements after each run of the first dimension, only where a pass has
large strides on both sides) from half the system level cache on, when a transformed dimension
has a power-of-two stride; beyond 5/6 of the cache as before for all sizes.

**Why.** Between half the cache and its size a pass along a power-of-two stride depends on where
its source and destination lie. On the Apple M1 Max (48 MB cache), the second pass of dimension 2
of 2048² `Float32` reads and writes with a stride of 1 MiB; with the source placed in steps of
32 KB against the destination, it takes 147–152 µs except in a window of about 256 KB per MiB,
where it rises to 471 µs (source 64 KB before the destination modulo 1 MiB). The allocator decides
the placement, so a plan hits the window often enough to show up in A/B runs. Padding moves the
addresses of successive rows apart and removes the dependence.

Measurements on the M1 Max GPU, `Float32`, y placed at 32 offsets 32 KB apart, mean and worst of
the medians, µs:

| case | before | after |
|---|---|---|
| 2048² | 634 / 892 | 595 / 605 |
| 256²×64 | 681 / 996 | 600 / 606 |
| 1024×4096 | 628 / 753 | 596 / 616 |
| 1920² (not padded, control) | 535 / 541 | 540 / 554 |

Up to 16 MB (1024², 128³, 2048×1024) the placement makes no difference and padding is neutral; for
sizes without a power-of-two stride between half the cache and 5/6 of it (1920², 2304×2048, 160³,
192²×128) padding costs its index map, 0–2 %, so they stay unpadded.

The kernels with ragged lanes (Bluestein's and Rader's algorithm in one kernel) address the plain
layout only, so the arrays they read or write stay unpadded, whatever the rule above says.


**Decision (2026-11-01).** Real transforms (r2c, c2r, all real-to-real kinds including halfcomplex), a
KernelAbstractions GPU path (complex; Metal and CUDA tuned), a trimmed C library (`libfftl`, all CPU
transforms) and, from 2026-11-02, generic float types are part of FFTL.

**Why.** Real passes are needed by NFFT.jl, and the GPU path reuses the generator and the plan structure.
The parts that do not depend on the backend (codelet generation, factorisation, twiddles, pass
structure) stay separate from the CPU execution so that the GPU path can share them.
