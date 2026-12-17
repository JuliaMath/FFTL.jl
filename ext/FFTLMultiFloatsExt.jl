# MultiFloats.jl's two-limb types (Float32x2, Float64x2) as double-word types of the GPU kernels
# (FFTL.double_word): the butterflies of plan_ka compute on their limbs. MultiFloat{F,2} holds its
# limbs in the field `_limbs` (hi first) and constructs from a tuple of limbs without renormalizing;
# this extension reads and writes them there, and the tests check the round trip.
module FFTLMultiFloatsExt

using FFTL, MultiFloats

FFTL.double_word(::Type{MultiFloat{F,2}}) where {F<:Union{Float32,Float64}} = F
FFTL.dw_limbs(x::MultiFloat{F,2}) where {F<:Union{Float32,Float64}} = x._limbs
FFTL.dw_value(::Type{MultiFloat{F,2}}, h::F, l::F) where {F<:Union{Float32,Float64}} = MultiFloat{F,2}((h, l))

end
