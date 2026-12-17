# A double-word floating-point type for the tests of GPU plans with other element types: the
# value hi + lo of two Float64 (about 106 bits). An isbits AbstractFloat outside Float16/32/64,
# as the double-word types built from Float32 that give more than single precision on GPUs.
# Provenance: an own implementation of the error-free transformations TwoSum (Knuth) and
# FastTwoSum (Dekker, 1971), with FMA for the error of a product; no code was taken over.
struct DW <: AbstractFloat
  hi::Float64
  lo::Float64
end

@inline dw_two_sum(a, b) = (s = a + b; v = s - a; (s, (a - (s - v)) + (b - v)))
@inline dw_fast_two_sum(a, b) = (s = a + b; (s, b - (s - a)))

@inline function Base.:+(x::DW, y::DW)
  s, e = dw_two_sum(x.hi, y.hi)
  t, f = dw_two_sum(x.lo, y.lo)
  s, e = dw_fast_two_sum(s, e + t)
  DW(dw_fast_two_sum(s, e + f)...)
end
@inline Base.:-(x::DW) = DW(-x.hi, -x.lo)
@inline Base.:-(x::DW, y::DW) = x + (-y)
@inline function Base.:*(x::DW, y::DW)
  p = x.hi * y.hi
  e = fma(x.hi, y.hi, -p)
  DW(dw_fast_two_sum(p, fma(x.hi, y.lo, fma(x.lo, y.hi, e)))...)
end
@inline Base.muladd(x::DW, y::DW, z::DW) = x * y + z
Base.zero(::Type{DW}) = DW(0.0, 0.0)
Base.precision(::Type{DW}) = 106
Base.one(::Type{DW}) = DW(1.0, 0.0)

# host-side conversions and division (normalisations), through BigFloat
DW(x::BigFloat) = (h = Float64(x); DW(h, Float64(x - h)))
DW(x::Float64) = DW(x, 0.0)
DW(x::Union{Integer,Float32}) = DW(Float64(x))
DW(x::DW) = x
Base.BigFloat(x::DW) = BigFloat(x.hi) + BigFloat(x.lo)
Base.Float64(x::DW) = x.hi + x.lo
Base.convert(::Type{DW}, x::Real) = DW(x)
Base.convert(::Type{DW}, x::DW) = x
Base.promote_rule(::Type{DW}, ::Type{<:Union{Integer,Float32,Float64}}) = DW
Base.:/(x::DW, y::DW) = setprecision(() -> DW(BigFloat(x) / BigFloat(y)), BigFloat, 256)
Base.isfinite(x::DW) = isfinite(x.hi)
Base.isnan(x::DW) = isnan(x.hi)
Base.:(==)(x::DW, y::DW) = x.hi == y.hi && x.lo == y.lo
Base.:<(x::DW, y::DW) = x.hi < y.hi || (x.hi == y.hi && x.lo < y.lo)

# the double-word trait: the GPU kernels compute on the limbs (FFTL.double_word)
FFTL.double_word(::Type{DW}) = Float64
FFTL.dw_limbs(x::DW) = (x.hi, x.lo)
FFTL.dw_value(::Type{DW}, hi::Float64, lo::Float64) = DW(hi, lo)

dwbig(z::Complex{DW}) = Complex(BigFloat(real(z)), BigFloat(imag(z)))
dwbig(r::DW) = BigFloat(r)
