# Real transforms on KernelAbstractions backends (part of FFTLKernelAbstractionsExt): r2c, c2r
# and the real-to-real kinds, built on the complex KAPlan plus small elementwise kernels.
#
# Lines along dimension d of an array of size sz: element j of line (i, o) at i + S(j + n o),
# S = prod(sz[1:d-1]), o over the dimensions after d.
# - r2c, n even (M = n/2): z_j = x_(2j) + i x_(2j+1), Z = DFT_M(z) along d, then
#   X_k = (Z_k + conj Z_(M-k))/2 + w^k (Z_k - conj Z_(M-k))/(2i), w = exp(-2πi/n), k = 0…M,
#   one thread per pair k, M - k.
#   n odd: two real lines as one complex line, one complex DFT of n (ka_r2co_pre!).
# - c2r, n even: Z_k = (X_k + conj X_(M-k)) + i w^k (X_k - conj X_(M-k)), w = exp(+2πi/n)
#   (real parts of X_0, X_M only), z = backward DFT_M(Z), x_(2j) = Re z_j, x_(2j+1) = Im z_j.
#   n odd: two Hermitian lines as one complex line, one backward DFT of n (ka_c2ro_pre!).
# - r2r: a complex DFT (sign -1) of length L = 2n (2(n-1) for DCT-I, 2(n+1) for DST-I, n for DHT
#   and the halfcomplex pair) of a pre-twiddled, zero-padded line and a post-twiddle, as in
#   src/generic.jl (formulas there). Up to 2–4× the arithmetic of a dedicated kernel, any kind
#   along any dimension. DCT-II/III and DST-II/III of even length instead use one complex DFT of
#   half the length (ka_dct2_pre! and the kernels after it); the steps before and after it run
#   inside the DFT's first and last pass where the pass layout allows, and so do those of
#   DCT-IV/DST-IV of even length (complex DFT of n/2 between twiddles, see src/r2r.jl) and of
#   DCT-I (r2c of the even extension of length 2(n-1), a complex DFT of n - 1).
# The other dimensions of a real region are complex passes on the half spectrum.
# Along dimension 1 (S = 1, n even, n/2 without Bluestein) the line plan does it all: the real
# array is z itself (reinterpreted as complex), the r2c post-processing runs in its last pass,
# the c2r pre-processing in its first pass (pass_kernel's rhook). Elsewhere the elementwise
# kernels below run before and after the line plan.

@inline lineidx(t, S, n) = (i = t % S; r = t ÷ S; (i, r % n, r ÷ n))   # 0-based (i, j, o), Int32

@kernel function ka_pack!(z, @Const(x), S, M)
  t = (@index(Global, Linear) - 1) % Int32
  i, j, o = lineidx(t, S, M)
  b = i + S * (2j + 2M * o)
  @inbounds z[t+1] = complex(x[b+1], x[b+S+1])
end

# one thread per pair k, M - k (k = 0…M/2); u[k] = -i/2 · exp(-2πik/n): X_k = s/2 + u_k d,
# X_(M-k) = conj(s/2 - u_k d) with s = Z_k + conj Z_(M-k), d = Z_k - conj Z_(M-k)
@kernel function ka_r2c_post!(y, @Const(Z), @Const(u), S, M)
  t = (@index(Global, Linear) - 1) % Int32
  i, k, o = lineidx(t, S, M ÷ Int32(2) + Int32(1))
  zb = i + S * M * o; yb = i + S * (M + Int32(1)) * o
  T = real(eltype(y))
  @inbounds if k == 0
    z0 = Z[zb+1]
    y[yb+1] = complex(real(z0) + imag(z0), zero(T))
    y[yb+S*M+1] = complex(real(z0) - imag(z0), zero(T))
  else
    zk = Z[zb+S*k+1]; zm = conj(Z[zb+S*(M-k)+1])
    h = (zk + zm) * T(0.5); d = u[k+1] * (zk - zm)
    y[yb+S*k+1] = h + d
    y[yb+S*(M-k)+1] = conj(h - d)
  end
end

# one thread per pair k, M - k; u[k] = i · exp(2πik/n): Z_k = s + u_k d, Z_(M-k) = conj(s - u_k d)
# with s = X_k + conj X_(M-k), d = X_k - conj X_(M-k); k = 0 from the real parts of X_0, X_M
@kernel function ka_c2r_pre!(Z, @Const(X), @Const(u), S, M)
  t = (@index(Global, Linear) - 1) % Int32
  i, k, o = lineidx(t, S, M ÷ Int32(2) + Int32(1))
  xb = i + S * (M + Int32(1)) * o; zb = i + S * M * o
  @inbounds if k == 0
    x0 = real(X[xb+1]); xM = real(X[xb+S*M+1])
    Z[zb+1] = complex(x0 + xM, x0 - xM)
  else
    xk = X[xb+S*k+1]; xm = conj(X[xb+S*(M-k)+1])
    sm = xk + xm; d = u[k+1] * (xk - xm)
    Z[zb+S*k+1] = sm + d
    Z[zb+S*(M-k)+1] = conj(sm - d)
  end
end

@kernel function ka_unpack!(y, @Const(z), S, M)
  t = (@index(Global, Linear) - 1) % Int32
  i, j, o = lineidx(t, S, M)
  b = i + S * (2j + 2M * o)
  @inbounds begin
    v = z[t+1]
    y[b+1] = real(v); y[b+S+1] = imag(v)
  end
end


# r2r kinds as integers (FFTL.R2RKind values): REDFT00 0, REDFT10 1, REDFT01 2, REDFT11 3,
# RODFT00 4, RODFT10 5, RODFT01 6, RODFT11 7, DHT 8, R2HC 9, HC2R 10
@kernel function ka_r2r_pre!(z, @Const(x), @Const(pre), S, n, L, kind)
  t = (@index(Global, Linear) - 1) % Int32
  i, m, o = lineidx(t, S, L)
  xb = i + S * n * o
  T = real(eltype(z))
  v = zero(eltype(z))
  @inbounds if kind == 0
    m < n && (v = complex((m == 0 || m == n - 1 ? T(1) : T(2)) * x[xb+S*m+1]))
  elseif kind == 2
    m < n && (v = (m == 0 ? T(1) : T(2)) * x[xb+S*m+1] * pre[m+1])
  elseif kind == 6
    1 <= m <= n && (v = (m == n ? T(1) : T(2)) * x[xb+S*(m-1)+1] * pre[m+1])
  elseif kind == 4
    1 <= m <= n && (v = complex(x[xb+S*(m-1)+1]))
  elseif kind == 10
    # conj of the halfcomplex spectrum: F_m = x_m + i x_(n-m) (0 < 2m < n), F_(n-m) = conj F_m
    v = m == 0 || 2m == n ? complex(x[xb+S*m+1]) :
        2m < n ? complex(x[xb+S*m+1], -x[xb+S*(n-m)+1]) : complex(x[xb+S*(n-m)+1], x[xb+S*m+1])
  elseif kind == 8 || kind == 9
    v = complex(x[xb+S*m+1])
  else  # 1, 3, 5, 7
    m < n && (v = x[xb+S*m+1] * pre[m+1])
  end
  @inbounds z[t+1] = v
end

@kernel function ka_r2r_post!(y, @Const(Z), @Const(post), S, n, L, kind)
  t = (@index(Global, Linear) - 1) % Int32
  i, k, o = lineidx(t, S, n)
  zb = i + S * L * o
  T = real(eltype(Z))
  @inbounds y[t+1] = if kind == 0 || kind == 2 || kind == 10
    real(Z[zb+S*k+1])
  elseif kind == 1 || kind == 3
    real(post[k+1] * Z[zb+S*k+1])
  elseif kind == 4
    -2imag(Z[zb+S*(k+1)+1])
  elseif kind == 5
    -imag(post[k+1] * Z[zb+S*(k+1)+1])
  elseif kind == 6
    -imag(Z[zb+S*k+1])
  elseif kind == 7
    -imag(post[k+1] * Z[zb+S*k+1])
  elseif kind == 8
    real(Z[zb+S*k+1]) - imag(Z[zb+S*k+1])
  else  # 9: R2HC
    2k <= n ? real(Z[zb+S*k+1]) : imag(Z[zb+S*(n-k)+1])
  end
end

# DCT-II / DST-II (dst = 1) of even length n = 2M along a dimension by one complex DFT of length
# M: z_m = r_2m + i r_2m+1 of the permuted line r_j = x_2j (j < M), r_j = ±x_2(n-1-j)+1 (j >= M,
# minus for DST-II, the DCT-II of ((-1)^j x_j)); then with C = DFT_M(z)
#   R_k = (C_k + conj C_(M-k))/2 - i/2 W_n^k (C_k - conj C_(M-k)),  u_k = exp(-iπk/(2n)) R_k,
#   y_k = 2 Re u_k, y_(n-k) = -2 Im u_k (k = 0…M); DST-II writes them to n-1-k and k-1.
# DCT-III / DST-III reverse the steps: R_k = conj(t_k) (y_k - i y_(n-k))/2 (y_n = 0),
#   C_k = 4 [(R_k + conj R_(M-k))/2 + i conj(W_n^k) (R_k - conj R_(M-k))/2], z = backward DFT_M(C),
#   x_2j = r_j, x_2j+1 = r_(n-1-j); DST-III reads the input reversed and signs the output (-1)^j.
# w[k] = W_n^k = exp(-2πik/n), t[k] = exp(-iπk/(2n)), k = 0…M.
@kernel function ka_dct2_pre!(z, @Const(x), S, n, M, dst)
  t = (@index(Global, Linear) - 1) % Int32
  i, m, o = lineidx(t, S, M)
  xb = i + S * n * o
  ja = Int32(2) * m; jb = ja + Int32(1)
  ra = ja < M ? Int32(2) * ja : Int32(2) * (n - Int32(1) - ja) + Int32(1)
  rb = jb < M ? Int32(2) * jb : Int32(2) * (n - Int32(1) - jb) + Int32(1)
  @inbounds va = x[xb+S*ra+1]; @inbounds vb = x[xb+S*rb+1]
  if dst != 0
    ja >= M && (va = -va)
    jb >= M && (vb = -vb)
  end
  @inbounds z[t+1] = complex(va, vb)
end

@kernel function ka_dct2_post!(y, @Const(Z), @Const(w), @Const(tw), S, n, M, dst)
  t = (@index(Global, Linear) - 1) % Int32
  i, k, o = lineidx(t, S, M + Int32(1))
  zb = i + S * M * o; yb = i + S * n * o
  T = real(eltype(y))
  k1 = k == M ? zero(Int32) : k
  k2 = k == zero(Int32) ? zero(Int32) : M - k
  @inbounds c1 = Z[zb+S*k1+1]
  @inbounds c2 = conj(Z[zb+S*k2+1])
  @inbounds u = tw[k+1] * ((c1 + c2) * T(0.5) + complex(zero(T), T(-0.5)) * w[k+1] * (c1 - c2))
  ka = dst != 0 ? n - Int32(1) - k : k
  @inbounds y[yb+S*ka+1] = 2real(u)
  if zero(Int32) < k < M
    kb = dst != 0 ? k - Int32(1) : n - k
    @inbounds y[yb+S*kb+1] = -2imag(u)
  end
end

@kernel function ka_dct3_pre!(Z, @Const(y), @Const(w), @Const(tw), S, n, M, dst)
  t = (@index(Global, Linear) - 1) % Int32
  i, k, o = lineidx(t, S, M)
  yb = i + S * n * o
  T = real(eltype(Z))
  # input element j (reversed for DST-III); y_n = 0
  @inline yv(j) = j >= n ? zero(T) : (@inbounds y[yb+S*(dst != 0 ? n - Int32(1) - j : j)+1])
  ka = k; kb = M - k
  Ra = conj(tw[ka+1]) * complex(yv(ka), -yv(n - ka)) * T(0.5)
  Rb = conj(tw[kb+1]) * complex(yv(kb), -yv(n - kb)) * T(0.5)
  Rb = conj(Rb)
  @inbounds Z[i+S*(k+M*o)+1] = T(2) * ((Ra + Rb) + complex(zero(T), one(T)) * conj(w[k+1]) * (Ra - Rb))
end

@kernel function ka_dct3_post!(x, @Const(z), S, n, M, dst)
  t = (@index(Global, Linear) - 1) % Int32
  i, j, o = lineidx(t, S, n)
  q = iseven(j) ? j ÷ Int32(2) : n - Int32(1) - (j - Int32(1)) ÷ Int32(2)
  @inbounds v = z[i+S*(q÷Int32(2)+M*o)+1]
  r = iseven(q) ? real(v) : imag(v)
  @inbounds x[t+1] = dst != 0 && isodd(j) ? -r : r
end

# DCT-II / DST-II (dst = 1) of odd length n along a dimension: the L = S·outer lines in memory
# order, line l paired with line l + P (P = cld(L, 2); the last line of an odd L with zeros) as
# z = v_l + i v_(l+P) in a (P, n) buffer, v the permuted line v_j = x_2j (2j < n), v_(n-1-j) =
# x_2j+1 (for DST-II the line ((-1)^j x_j)). With Z = DFT_n(z) along dimension 2,
#   V_l = (Z_k + conj Z_(n-k))/2, V_(l+P) = (Z_k - conj Z_(n-k))/(2i),  y_k = 2 Re(t_k V_k),
# t_k = exp(-iπk/(2n)); DST-II writes y_k to n-1-k. Along dimension 1 (S = 1) the buffer is
# (n, P) instead, so that neighbouring threads take neighbouring elements of a line.
@inline dct2o_idx(t, n, P, S) = S == one(Int32) ? (t ÷ n, t % n, t) : (t % P, t ÷ P, t)
@inline dct2o_at(p, k, n, P, S) = S == one(Int32) ? p * n + k : p + P * k
# 1-based index of element j of line l (memory order) of lines of length n along the dimension
@inline lineat(l, S, n, j) = l % S + S * n * (l ÷ S) + S * j + 1

@kernel function ka_dct2o_pre!(z, @Const(x), S, n, L, P, dst)
  t = (@index(Global, Linear) - 1) % Int32
  p, m, _ = dct2o_idx(t, n, P, S)
  j = m < (n + Int32(1)) ÷ Int32(2) ? Int32(2) * m : Int32(2) * (n - Int32(1) - m) + Int32(1)
  T = real(eltype(z))
  sg = dst != 0 && isodd(j) ? -one(T) : one(T)
  la = p; lb = p + P
  a = @inbounds sg * x[lineat(la, S, n, j)]
  b = lb < L ? @inbounds(sg * x[lineat(lb, S, n, j)]) : zero(T)
  @inbounds z[t+1] = complex(a, b)
end

@kernel function ka_dct2o_post!(y, @Const(Z), @Const(tw), S, n, L, P, dst)
  t = (@index(Global, Linear) - 1) % Int32
  p, k, _ = dct2o_idx(t, n, P, S)
  T = real(eltype(Z))
  zk = @inbounds Z[t+1]
  zm = conj(@inbounds Z[dct2o_at(p, k == zero(Int32) ? zero(Int32) : n - k, n, P, S) + 1])
  w = @inbounds tw[k+1]
  kk = dst != 0 ? n - Int32(1) - k : k
  la = p; lb = p + P
  @inbounds y[lineat(la, S, n, kk)] = real(w * (zk + zm))
  # (Z_k - conj Z_(n-k))/(2i) times 2 t_k, real part
  lb < L && @inbounds(y[lineat(lb, S, n, kk)] = imag(w * (zk - zm)))
end

# r2c / c2r of odd length n along a dimension, two real lines per complex line as for the odd
# DCT-II above (line l with line l + P, buffer (n, P) along dimension 1, else (P, n)):
#   r2c: z = x_l + i x_(l+P), Z = DFT_n(z), X_l = (Z_k + conj Z_(n-k))/2,
#        X_(l+P) = (Z_k - conj Z_(n-k))/(2i), k = 0…n÷2;
#   c2r: Z_k = H_l,k + i H_(l+P),k with H the Hermitian line of the half spectrum (Re X_0 at
#        k = 0), z = backward DFT_n(Z), x_l = Re z, x_(l+P) = Im z.
@kernel function ka_r2co_pre!(z, @Const(x), S, n, L, P)
  t = (@index(Global, Linear) - 1) % Int32
  p, m, _ = dct2o_idx(t, n, P, S)
  la = p; lb = p + P
  a = @inbounds x[lineat(la, S, n, m)]
  b = lb < L ? @inbounds(x[lineat(lb, S, n, m)]) : zero(a)
  @inbounds z[t+1] = complex(a, b)
end

@kernel function ka_r2co_post!(y, @Const(Z), S, n, h, L, P)
  t = (@index(Global, Linear) - 1) % Int32
  p, k, _ = dct2o_idx(t, h, P, S)
  T = real(eltype(Z))
  zk = @inbounds Z[dct2o_at(p, k, n, P, S) + 1]
  zm = conj(@inbounds Z[dct2o_at(p, k == zero(Int32) ? zero(Int32) : n - k, n, P, S) + 1])
  la = p; lb = p + P
  @inbounds y[lineat(la, S, h, k)] = (zk + zm) * T(0.5)
  lb < L && @inbounds(y[lineat(lb, S, h, k)] = complex(imag(zk) - imag(zm), real(zm) - real(zk)) * T(0.5))
end

@kernel function ka_c2ro_pre!(Z, @Const(X), S, n, h, L, P)
  t = (@index(Global, Linear) - 1) % Int32
  p, k, _ = dct2o_idx(t, n, P, S)
  la = p; lb = p + P
  kk = k < h ? k : n - k
  a = @inbounds X[lineat(la, S, h, kk)]
  b = lb < L ? @inbounds(X[lineat(lb, S, h, kk)]) : zero(a)
  if k == zero(Int32)
    a = complex(real(a)); b = complex(real(b))
  elseif k >= h
    a = conj(a); b = conj(b)
  end
  @inbounds Z[t+1] = a + complex(-imag(b), real(b))
end

@kernel function ka_c2ro_post!(y, @Const(z), S, n, L, P)
  t = (@index(Global, Linear) - 1) % Int32
  p, m, _ = dct2o_idx(t, n, P, S)
  la = p; lb = p + P
  v = @inbounds z[t+1]
  @inbounds y[lineat(la, S, n, m)] = real(v)
  lb < L && @inbounds(y[lineat(lb, S, n, m)] = imag(v))
end

# DCT-I of lines of length N + 1 as the r2c of their even extension xe (length 2N, xe_i = x_i for
# i ≤ N, x_(2N-i) above) by a complex DFT of length N, for any N (Bluestein included):
# z_K = xe_2K + i xe_2K+1, Z = DFT_N(z), y_K = Re[(Z_K + conj Z_(N-K))/2 + u_K (Z_K - conj Z_(N-K))]
# with u_K = -i/2 exp(-iπK/N), K = 0…N (Z_N = Z_0).
@inline r2c_at(za, zm, u, T) = (za + conj(zm)) * T(0.5) + u * (za - conj(zm))
@kernel function ka_dct1_pre!(z, @Const(x), S, N)
  t = (@index(Global, Linear) - 1) % Int32
  i, K, o = lineidx(t, S, N)
  xb = i + S * (N + Int32(1)) * o
  a = Int32(2) * K; b = a + Int32(1)
  a = a <= N ? a : Int32(2) * N - a; b = b <= N ? b : Int32(2) * N - b
  @inbounds z[t+1] = complex(x[xb+S*a+1], x[xb+S*b+1])
end

# one thread per pair K, N - K (K = 0…N÷2; K = 0 writes y_0 and y_N from Z_0)
@kernel function ka_dct1_post!(y, @Const(Z), @Const(u), S, N)
  t = (@index(Global, Linear) - 1) % Int32
  i, K, o = lineidx(t, S, N ÷ Int32(2) + Int32(1))
  zb = i + S * N * o; yb = i + S * (N + Int32(1)) * o
  T = real(eltype(y))
  @inbounds za = Z[zb+S*K+1]
  @inbounds zm = K == zero(Int32) ? za : Z[zb+S*(N-K)+1]
  @inbounds y[yb+S*K+1] = real(r2c_at(za, zm, u[K+1], T))
  if K == zero(Int32) || Int32(2) * K != N
    @inbounds y[yb+S*(N-K)+1] = real(r2c_at(zm, za, u[N-K+1], T))
  end
end

# DST-I of lines of length N - 1 as the r2c of their odd extension xo (length 2N, xo_0 = xo_N = 0,
# xo_i = x_(i-1) for 0 < i < N, xo_(2N-i) = -xo_i) by a complex DFT of length N, for any N:
# z_K = xo_2K + i xo_2K+1, Z = DFT_N(z), y_(K-1) = -Im[(Z_K + conj Z_(N-K))/2 + u_K (Z_K - conj Z_(N-K))]
# with u_K as for the DCT-I, K = 1…N-1.
@kernel function ka_dst1_pre!(z, @Const(x), S, N)
  t = (@index(Global, Linear) - 1) % Int32
  i, K, o = lineidx(t, S, N)
  xb = i + S * (N - Int32(1)) * o
  T = real(eltype(z))
  a = Int32(2) * K; b = a + Int32(1)
  va = zero(T); vb = zero(T)
  if a != zero(Int32) && a != N
    @inbounds va = a < N ? x[xb+S*(a-Int32(1))+1] : -x[xb+S*(Int32(2)*N-a-Int32(1))+1]
  end
  if b != N
    @inbounds vb = b < N ? x[xb+S*(b-Int32(1))+1] : -x[xb+S*(Int32(2)*N-b-Int32(1))+1]
  end
  @inbounds z[t+1] = complex(va, vb)
end

# one thread per pair K, N - K (K = 1…N÷2)
@kernel function ka_dst1_post!(y, @Const(Z), @Const(u), S, N)
  t = (@index(Global, Linear) - 1) % Int32
  i, K, o = lineidx(t, S, N ÷ Int32(2))
  K += Int32(1)
  zb = i + S * N * o; yb = i + S * (N - Int32(1)) * o
  T = real(eltype(y))
  @inbounds za = Z[zb+S*K+1]
  @inbounds zm = Z[zb+S*(N-K)+1]
  @inbounds y[yb+S*(K-Int32(1))+1] = -imag(r2c_at(za, zm, u[K+1], T))
  if Int32(2) * K != N
    @inbounds y[yb+S*(N-K-Int32(1))+1] = -imag(r2c_at(zm, za, u[N-K+1], T))
  end
end

# u_j = -i/2 exp(-iπj/m), j = 0…m: the r2c split of a line of length 2m
r2c_split_table(backend, ::Type{T}, m) where {T} =
  todevice(backend, table(T) do; [complex(0, -0.5) * cpi(T, -j, m) for j in 0:m]; end)
todevice(backend, v::Vector) =(d = KA.allocate(backend, eltype(v), length(v)); copyto!(d, v); d)
devzeros(backend, T, dims) = KA.zeros(backend, T, dims...)
setdim(sz, d, v) = ntuple(i -> i == d ? v : sz[i], length(sz))
# (S, outer): the products of the sizes before and after dimension d. A loop, not prod(sz[1:d-1]):
# slicing a tuple by a run-time range allocates, about 1 µs per call of a small GPU transform.
function strides_around(sz::NTuple{N,Int}, d) where {N}
  S = 1; outer = 1
  for i in 1:N
    i < d && (S *= sz[i]); i > d && (outer *= sz[i])
  end
  S, outer
end
# Int arguments as Int32: 64-bit division and remainder per element are slow on GPUs (sizes stay
# below 2^31 elements there)
i32(a) = a isa Int ? Int32(a) : a
run!(k, backend, n, args...) = k(backend)(map(i32, args)...; ndrange = n)

"""
    KARealPlan

r2c (`σ = -1`) or unnormalised c2r (`σ = +1`) plan on a KernelAbstractions backend; `sz` is the
size of the real array, the complex array has n ÷ 2 + 1 values along `region[1]`.
"""
mutable struct KARealPlan{T,N,B} <: AbstractFFTs.Plan{T}
  sz::NTuple{N,Int}
  region::Vector{Int}
  σ::Int
  line::KAPlan                       # along region[1]: length n/2 (even n) or n (odd n)
  rest::Union{Nothing,KAPlan}        # the other dimensions, on the half spectrum
  w::Any                             # u_k = -i/2 exp(-2πik/n) (r2c) or i exp(2πik/n) (c2r), k = 0…n/2
  bufs::Vector{Any}                  # z, Z (size of the line plan), hb (half spectrum); empty without own buffers
  backend::B
  buffers::Bool
  pinv::AbstractFFTs.Plan
  KARealPlan{T,N,B}(sz, region, σ, line, rest, w, bufs, backend, buffers = true) where {T,N,B} =
    new{T,N,B}(sz, region, σ, line, rest, w, bufs, backend, buffers)
end

function KARealPlan(backend, ::Type{T}, sz::NTuple{N,Int}, σ::Int; region = 1:N, buffers = true) where {T,N}
  reg = FFTL.realregion(region, N)
  isempty(reg) && throw(ArgumentError("a real transform needs at least one dimension"))
  d1 = reg[1]; n = sz[d1]; h = n ÷ 2 + 1
  hsz = setdim(sz, d1, h)
  even = iseven(n) && n > 2
  # odd n: two real lines per complex line, buffer (n, P) or (P, n) (ka_r2co_pre!)
  L = prod(sz) ÷ n; P = cld(L, 2); S1 = prod(sz[1:d1-1]; init = 1) == 1
  # a single line keeps a 1-D buffer, so that the 1-D pass rules apply (plan_gmax)
  lsz = even ? setdim(sz, d1, n ÷ 2) : L == 1 ? (n,) : S1 ? (n, P) : (P, n)
  w = todevice(backend, table(T) do; [(σ < 0 ? complex(0, -0.5) : complex(0, 1)) * cpi(T, 2σ * k, n) for k in 0:h-1]; end)
  fuse = even && d1 == 1 && FFTL.factorize(n ÷ 2, KA_MAX_PRIME)[2] == 1
  # odd n with a one-step line plan (one pass along dimension 1, Rader, one-pass Bluestein): packing in its loads and stores
  # (rpack, line.rhook == 9), else the kernels ka_r2co_pre!/post! around it
  # even n along dimension 1 whose half has no pass of its own (Rader, one-pass Bluestein): packing
  # and pair separation in that kernel (rpack :r2ce / :c2re), else ka_pack!/ka_r2c_post! around it
  line = fuse ? KAPlan(backend, T, lsz, σ; region = d1:d1, rhook = σ, rtab = w, buffers) :
         even ? KAPlan(backend, T, lsz, σ; region = d1:d1, buffers,
                       rpack = S1 ? (σ < 0 ? :r2ce : :c2re, 1, n, L, N) : nothing) :
         KAPlan(backend, T, lsz, σ; region = S1 ? (1:1) : (2:2), buffers,
                rpack = (σ < 0 ? :r2c : :c2r, prod(sz[1:d1-1]; init = 1), n, L, N))
  rest = length(reg) > 1 ? KAPlan(backend, T, hsz, σ; region = reg[2:end], buffers) : nothing
  bufs = buffers ? Any[devzeros(backend, Complex{T}, lsz), devzeros(backend, Complex{T}, lsz), devzeros(backend, Complex{T}, hsz)] : Any[]
  KARealPlan{T,N,typeof(backend)}(sz, reg, σ, line, rest, w, bufs, backend, buffers)
end

Base.size(p::KARealPlan) = p.σ < 0 ? p.sz : setdim(p.sz, p.region[1], p.sz[p.region[1]] ÷ 2 + 1)
AbstractFFTs.fftdims(p::KARealPlan) = Tuple(p.region)
AbstractFFTs.output_size(p::KARealPlan) = p.σ < 0 ? setdim(p.sz, p.region[1], p.sz[p.region[1]] ÷ 2 + 1) : p.sz
Base.show(io::IO, p::KARealPlan{T}) where {T} =
  print(io, "FFTL KernelAbstractions ", p.σ < 0 ? "r2c" : "c2r", " plan: ", T, " ", join(p.sz, "×"), ", dims ", Tuple(p.region))

# Scratch of a plan without own buffers: hb (live while the line plan and the rest plan run), then
# z, Z and the line plan's scratch, which the rest plan's scratch overlaps (they never run at once).
# The line plan uses z and Z unless it packs real lines itself (rhook ≠ 0).
real_lens(p::KARealPlan) =
  (p.rest === nothing ? 0 : prod(size(p.rest)), p.line.rhook == 0 ? prod(size(p.line)) : 0)
function FFTL.scratch_size(p::KARealPlan)
  p.buffers && return 0
  nh, nz = real_lens(p)
  nh + max(2nz + FFTL.scratch_size(p.line), p.rest === nothing ? 0 : FFTL.scratch_size(p.rest))
end

function real_scratch(p::KARealPlan{T}, scratch) where {T}
  eltype(scratch) === Complex{T} || throw(ArgumentError("scratch must have element type Complex{$T}"))
  ns = FFTL.scratch_size(p)
  length(scratch) >= ns || throw(DimensionMismatch("scratch has $(length(scratch)) elements, the plan needs $ns"))
  v = vec(scratch); nh, nz = real_lens(p)
  part(off, len) = view(v, off+1:off+len)
  hb = p.rest === nothing ? nothing : reshape(part(0, nh), size(p.rest))
  z = nz == 0 ? nothing : reshape(part(nh, nz), size(p.line))
  Z = nz == 0 ? nothing : reshape(part(nh + nz, nz), size(p.line))
  nl = FFTL.scratch_size(p.line)
  sl = scratch_views(p.line, part(nh + 2nz, nl))
  sr = p.rest === nothing ? nothing : scratch_views(p.rest, part(nh, length(v) - nh))
  z, Z, hb, sl, sr
end

function LinearAlgebra.mul!(y::AbstractArray, p::KARealPlan{T}, x::AbstractArray) where {T}
  p.buffers || throw(ArgumentError("the plan has no own buffers: pass a scratch array, mul!(y, p, x, scratch) (FFTL.scratch_size(p) elements)"))
  real_mul!(y, p, x, p.bufs..., nothing, nothing)
end
LinearAlgebra.mul!(y::AbstractArray, p::KARealPlan{T}, x::AbstractArray, scratch::AbstractArray) where {T} =
  p.buffers ? mul!(y, p, x) : real_mul!(y, p, x, real_scratch(p, scratch)...)

function real_mul!(y, p::KARealPlan{T}, x, z, Z, hb, sl, sr) where {T}
  size(x) == size(p) && size(y) == AbstractFFTs.output_size(p) || throw(DimensionMismatch("plan for $(size(p)) → $(AbstractFFTs.output_size(p))"))
  be = p.backend; d1 = p.region[1]; n = p.sz[d1]; h = n ÷ 2 + 1
  S, outer = strides_around(p.sz, d1)
  even = iseven(n) && n > 2; M = n ÷ 2
  # z as the real array itself (line plans with rhook); raw CUDA steps take the real array and
  # reinterpret it themselves (ascomplex)
  asz(a, step) = eltype(a) === T && S == 1 ? (step[1] isa RawLaunch ? a : reinterpret(Complex{T}, a)) : nothing
  if p.σ < 0
    out = p.rest === nothing ? y : hb
    if p.line.rhook == 9
      launch!(out, x, p.line, sl)
    elseif p.line.rhook != 0
      xz = asz(x, first(p.line.steps))
      xz === nothing && (run!(ka_pack!, be, S * M * outer, z, x, S, M); xz = z)
      launch!(out, xz, p.line, sl)
    elseif even
      run!(ka_pack!, be, S * M * outer, z, x, S, M)
      launch!(Z, z, p.line, sl)
      run!(ka_r2c_post!, be, S * (M ÷ 2 + 1) * outer, out, Z, p.w, S, M)
    else
      L = S * outer; P = cld(L, 2)
      run!(ka_r2co_pre!, be, P * n, z, x, S, n, L, P)
      launch!(Z, z, p.line, sl)
      run!(ka_r2co_post!, be, P * h, out, Z, S, n, h, L, P)
    end
    p.rest === nothing || launch!(y, hb, p.rest, sr)
  else
    src = x
    if p.rest !== nothing
      launch!(hb, x, p.rest, sr); src = hb
    end
    if p.line.rhook == 9
      launch!(y, src, p.line, sl)
    elseif p.line.rhook != 0
      yz = asz(y, last(p.line.steps))
      launch!(yz === nothing ? z : yz, src, p.line, sl)
      yz === nothing && run!(ka_unpack!, be, S * M * outer, y, z, S, M)
    elseif even
      run!(ka_c2r_pre!, be, S * (M ÷ 2 + 1) * outer, Z, src, p.w, S, M)
      launch!(z, Z, p.line, sl)
      run!(ka_unpack!, be, S * M * outer, y, z, S, M)
    else
      L = S * outer; P = cld(L, 2)
      run!(ka_c2ro_pre!, be, P * n, Z, src, S, n, h, L, P)
      launch!(z, Z, p.line, sl)
      run!(ka_c2ro_post!, be, P * n, y, z, S, n, L, P)
    end
  end
  y
end

Base.:*(p::KARealPlan{T}, x::AbstractArray) where {T} =
  mul!(similar(x, p.σ < 0 ? Complex{T} : T, AbstractFFTs.output_size(p)), p, x)

AbstractFFTs.plan_inv(p::KARealPlan{T}) where {T} =
  AbstractFFTs.ScaledPlan(KARealPlan(p.backend, T, p.sz, -p.σ; region = p.region, buffers = p.buffers),
                          AbstractFFTs.normalization(T, p.sz, p.region))

"""
    KAR2RPlan

Real-to-real plan on a KernelAbstractions backend, one `FFTL.R2RKind` per dimension of `region`.
"""
mutable struct KAR2RPlan{T,N,B} <: AbstractFFTs.Plan{T}
  sz::NTuple{N,Int}
  region::Vector{Int}
  kinds::Vector{FFTL.R2RKind}
  dims::Vector{Any}                  # per dimension: (kind, L, KAPlan, pre, post, z, Z), or
                                     # (:half, kind, KAPlan, w, t, z, Z) for DCT/DST-II/III of even length,
                                     # (:fused, kind, KAPlan) for DCT-I and DCT/DST-II, -III, -IV in the DFT's passes,
                                     # (:dct1, xreal, KAPlan, u, z, Z) and (:dst1, KAPlan, u, z, Z)
  backend::B
  pinv::AbstractFFTs.Plan
  KAR2RPlan{T,N,B}(sz, region, kinds, dims, backend) where {T,N,B} = new{T,N,B}(sz, region, kinds, dims, backend)
end

function r2r_twiddles(::Type{T}, kind::FFTL.R2RKind, n::Int) where {T}
  e(a, b, d) = table(T) do; [cpi(T, -(a * j + b), d) for j in 0:n]; end     # exp(-iπ(a j + b)/d)
  one_ = ones(Complex{T}, n + 1)
  kind == FFTL.REDFT10 && return one_, 2 .* e(1, 0, 2n)
  kind == FFTL.RODFT10 && return one_, 2 .* e(1, 1, 2n)
  kind in (FFTL.REDFT01, FFTL.RODFT01) && return e(1, 0, 2n), one_
  kind in (FFTL.REDFT11, FFTL.RODFT11) && return e(1, 0, 2n), 2 .* e(2, 1, 4n)
  one_, one_
end

# Four-step DFT of length N = P·S for a one-dimensional line whose largest prime factor P is above
# 31 (no GPU pass has that radix; Bluestein of N would need a convolution of length ≥ 2N). With
# n = S·n1 + n2 and k = k1 + P·k2:
#   Y[n2, k1] = Σ_n1 x[S n1 + n2] W_P^(n1 k1)            (P-point DFTs, Bluestein for P)
#   Y[n2, k1] *= W_N^(n2 k1)                              (twiddles)
#   Z[k2, k1] = Σ_n2 Y[n2, k1] W_S^(n2 k2)                (S-point DFTs, smooth S)
#   X[k1 + P k2] = Z[k2, k1]                              (transposition)
# Y and Z are S×P arrays (column-major, index n2 + S k1 resp. k2 + S k1).
const KA_FOURSTEP_MIN = 2^16   # below this Bluestein is cheaper (measured on the A6000, see the PR)

struct KAFourStep{T,B}
  N::Int; P::Int; S::Int; W::Int
  pP::Any; pS::Any
  tlo::Any; thi::Any
  Y::Any; Z::Any
  backend::B
end

function KAFourStep(backend, ::Type{T}, N::Int, P::Int) where {T}
  S = N ÷ P
  @assert S * P == N && FFTL.factorize(S, KA_MAX_PRIME)[2] == 1
  pP = KAPlan(backend, T, (S, P), -1; region = 2:2)
  pS = KAPlan(backend, T, (S, P), -1; region = 1:1)
  # W_N^m = thi[m ÷ W + 1] · tlo[m % W + 1] with W ≈ √N: two small tables (see cpi)
  W = isqrt(N) + 1
  tlo = todevice(backend, table(T) do; [cpi(T, -2r, N) for r in 0:W-1]; end)
  thi = todevice(backend, table(T) do; [cpi(T, -2q * W, N) for q in 0:N ÷ W + 1]; end)
  KAFourStep{T,typeof(backend)}(N, P, S, W, pP, pS, tlo, thi, devzeros(backend, Complex{T}, (S, P)),
                                devzeros(backend, Complex{T}, (S, P)), backend)
end

# Y[n2, k1] *= W_N^(n2 k1), n2 k1 < N
@kernel function ka_fs_twiddle!(Y, @Const(tlo), @Const(thi), S, W)
  t = (@index(Global, Linear) - 1) % Int32      # t = n2 + S k1
  m = (t % S) * (t ÷ S)
  @inbounds Y[t+1] *= thi[m ÷ W + one(Int32)] * tlo[m % W + one(Int32)]
end

@kernel function ka_fs_transpose!(out, @Const(Z), S, P)
  t = (@index(Global, Linear) - 1) % Int32      # t = k1 + P k2
  k1 = t % P; k2 = t ÷ P
  @inbounds out[t+1] = Z[k2 + S * k1 + 1]
end

# Steps 1–3; the result stays in F.Z in (S, P) layout, X[k1 + P k2] at index k2 + S k1.
function fs_raw!(x, F::KAFourStep)
  be = F.backend
  launch!(F.Y, reshape(x, F.S, F.P), F.pP)
  run!(ka_fs_twiddle!, be, F.N, F.Y, F.tlo, F.thi, F.S, F.W)
  launch!(F.Z, F.Y, F.pS)
  F.Z
end

function launch!(out, x, F::KAFourStep)
  Z = fs_raw!(x, F)
  run!(ka_fs_transpose!, F.backend, F.N, out, Z, F.S, F.P)
  out
end

# ka_dct1_post! for a line of N values in the four-step layout (one line, S = 1): index k of the DFT
# sits at k2 + S k1 with k = k1 + P k2.
@kernel function ka_dct1_post_fs!(y, @Const(Zs), @Const(u), SF, PF, N)
  K = (@index(Global, Linear) - 1) % Int32
  T = real(eltype(y))
  ia = K; ib = K == zero(Int32) ? K : N - K
  @inbounds za = Zs[ia ÷ PF + SF * (ia % PF) + one(Int32)]
  @inbounds zm = K == zero(Int32) ? za : Zs[ib ÷ PF + SF * (ib % PF) + one(Int32)]
  @inbounds y[K+1] = real(r2c_at(za, zm, u[K+1], T))
  if K == zero(Int32) || Int32(2) * K != N
    @inbounds y[N-K+1] = real(r2c_at(zm, za, u[N-K+1], T))
  end
end

function KAR2RPlan(backend, ::Type{T}, sz::NTuple{N,Int}, kinds, region) where {T,N}
  reg = collect(Int, region isa Integer ? (region,) : region)
  allunique(reg) && all(d -> 1 <= d <= N, reg) || throw(ArgumentError("region $region is not within 1:$N"))
  ks = kinds isa FFTL.R2RKind ? fill(kinds, length(reg)) : collect(FFTL.R2RKind, kinds)
  length(ks) == length(reg) || throw(ArgumentError("one kind per transformed dimension"))
  dims = Any[]
  for (k, d) in zip(ks, reg)
    n = sz[d]
    k == FFTL.REDFT00 && n < 2 && throw(ArgumentError("REDFT00 needs length ≥ 2"))
    if k == FFTL.REDFT00 && n >= 3 && FFTL.factorize(n - 1, KA_MAX_PRIME)[2] == 1
      # DCT-I: r2c of the even extension (length 2(n-1)) by one complex DFT of length n - 1, the
      # extension built at the first pass's loads, real parts at the last pass (rhook 8)
      n1 = n - 1
      u = r2c_split_table(backend, T, n1)
      P = KAPlan(backend, T, setdim(sz, d, n1), -1; region = d:d, rhook = 8, rtab = (u, u))
      if P.rhook != 0
        push!(dims, (:fused, Int(k), P))
        continue
      end
    end
    if k == FFTL.REDFT00 && n >= 3
      # the same with the steps before and after the DFT as kernels of their own: n - 1 not
      # smooth (Bluestein), or the pass layout does not take the hooks
      # (with Bluestein the pack step runs in the first pass's chirp loads)
      n1 = n - 1; zsz = setdim(sz, d, n1)
      u = r2c_split_table(backend, T, n1)
      f1, P1 = FFTL.factorize(n1, KA_MAX_PRIME)
      if nameof(typeof(backend)) === :CUDABackend && length(sz) == 1 && P1 > 1 && n1 >= KA_FOURSTEP_MIN
        # one large prime factor: four-step DFT (KAFourStep) instead of Bluestein of length 2n
        push!(dims, (:dct1, false, KAFourStep(backend, T, n1, P1), u,
                     devzeros(backend, Complex{T}, zsz), devzeros(backend, Complex{T}, zsz)))
        continue
      end
      xr = P1 > 1
      push!(dims, (:dct1, xr, KAPlan(backend, T, zsz, -1; region = d:d, xreal = xr), u,
                   devzeros(backend, Complex{T}, zsz), devzeros(backend, Complex{T}, zsz)))
      continue
    end
    if k == FFTL.RODFT00 && n >= 2
      # DST-I: r2c of the odd extension (length 2(n+1)) by one complex DFT of length n + 1
      n1 = n + 1; zsz = setdim(sz, d, n1)
      u = r2c_split_table(backend, T, n1)
      push!(dims, (:dst1, KAPlan(backend, T, zsz, -1; region = d:d), u,
                   devzeros(backend, Complex{T}, zsz), devzeros(backend, Complex{T}, zsz)))
      continue
    end
    if k in (FFTL.REDFT11, FFTL.RODFT11) && iseven(n) && n >= 4 && FFTL.factorize(n ÷ 2, KA_MAX_PRIME)[2] == 1
      # DCT-IV/DST-IV of even length: complex backward DFT of n/2 between element-wise twiddles,
      # all in the DFT's passes (pass_kernel's rhook 6/7)
      M = n ÷ 2
      pre = todevice(backend, table(T) do; [cpi(T, j, n) for j in 0:M-1]; end)
      post = todevice(backend, table(T) do; [cpi(T, 4j + 1, 4n) for j in 0:M-1]; end)
      P = KAPlan(backend, T, setdim(sz, d, M), 1; region = d:d, rhook = k == FFTL.REDFT11 ? 6 : 7, rtab = (pre, post))
      if P.rhook != 0
        push!(dims, (:fused, Int(k), P))
        continue
      end
    end
    if k in (FFTL.REDFT10, FFTL.RODFT10, FFTL.REDFT01, FFTL.RODFT01) && iseven(n) && n >= 4
      M = n ÷ 2; hsz = setdim(sz, d, M)
      σ = k in (FFTL.REDFT10, FFTL.RODFT10) ? -1 : 1
      w = todevice(backend, table(T) do; [cpi(T, -2j, n) for j in 0:M]; end)
      tw = todevice(backend, table(T) do; [cpi(T, -j, 2n) for j in 0:M]; end)
      if σ > 0 && FFTL.factorize(M, KA_MAX_PRIME)[2] == 1
        # the whole DCT-III/DST-III in the line plan's passes (pass_kernel's rhook 4/5):
        # C_K = P_K (y_K - i y_(n-K)) + Q_K (y_(M-K) + i y_(M+K)) with a_k = conj(t_k)/2,
        # P_K = a_K (2 + 2i conj w_K), Q_K = conj(a_(M-K)) (2 - 2i conj w_K)
        tk(j) = cpi(T, -j, 2n); wk(j) = cpi(T, -2j, n)
        Pt = todevice(backend, table(T) do; [conj(tk(j)) / 2 * (2 + 2im * conj(wk(j))) for j in 0:M-1]; end)
        Qt = todevice(backend, table(T) do; [tk(M - j) / 2 * (2 - 2im * conj(wk(j))) for j in 0:M-1]; end)
        P = KAPlan(backend, T, hsz, 1; region = d:d, rhook = k == FFTL.REDFT01 ? 4 : 5, rtab = (Pt, Qt))
        if P.rhook != 0
          push!(dims, (:fused, Int(k), P))
          continue
        end
      end
      if σ < 0 && FFTL.factorize(M, KA_MAX_PRIME)[2] == 1
        # the whole DCT-II/DST-II in the line plan's passes (pass_kernel's rhook 2/3)
        u = r2c_split_table(backend, T, M)
        P = KAPlan(backend, T, hsz, -1; region = d:d, rhook = k == FFTL.REDFT10 ? 2 : 3, rtab = (u, tw))
        if P.rhook != 0
          push!(dims, (:fused, Int(k), P))
          continue
        end
      end
      # DCT-II/DST-II along dimension 1 whose half has no pass of its own (Rader, one-pass
      # Bluestein): the permutation and the post-processing in that kernel (rpack :dct2e / :dst2e)
      rp = σ < 0 && prod(sz[1:d-1]; init = 1) == 1 ? (k == FFTL.REDFT10 ? :dct2e : :dst2e, 1, n, prod(sz) ÷ n, N) : nothing
      P = KAPlan(backend, T, hsz, σ; region = d:d, rpack = rp)
      if P.rhook == 9
        push!(dims, (:fused, Int(k), P))
        continue
      end
      push!(dims, (:half, Int(k), P, w, tw,
                   devzeros(backend, Complex{T}, hsz), devzeros(backend, Complex{T}, hsz)))
      continue
    end
    if k in (FFTL.REDFT10, FFTL.RODFT10) && isodd(n) && n >= 3
      L = prod(sz) ÷ n; P = cld(L, 2); S1 = prod(sz[1:d-1]; init = 1) == 1
      zsz = L == 1 ? (n,) : S1 ? (n, P) : (P, n)   # a single line: 1-D, as in KARealPlan
      tw = todevice(backend, table(T) do; [cpi(T, -j, 2n) for j in 0:n-1]; end)
      rp = (k == FFTL.RODFT10 ? :dst2 : :dct2, prod(sz[1:d-1]; init = 1), n, L, N)
      push!(dims, (:dct2o, Int(k), KAPlan(backend, T, zsz, -1; region = S1 ? 1 : 2, rpack = rp), tw,
                   devzeros(backend, Complex{T}, zsz), devzeros(backend, Complex{T}, zsz)))
      continue
    end
    L = k == FFTL.REDFT00 ? 2(n - 1) : k == FFTL.RODFT00 ? 2(n + 1) : k in (FFTL.DHT, FFTL.R2HC, FFTL.HC2R) ? n : 2n
    lsz = setdim(sz, d, L)
    pre, post = r2r_twiddles(T, k, n)
    push!(dims, (Int(k), L, KAPlan(backend, T, lsz, -1; region = d:d), todevice(backend, pre), todevice(backend, post),
                 devzeros(backend, Complex{T}, lsz), devzeros(backend, Complex{T}, lsz)))
  end
  KAR2RPlan{T,N,typeof(backend)}(sz, reg, ks, dims, backend)
end

Base.size(p::KAR2RPlan) = p.sz
AbstractFFTs.fftdims(p::KAR2RPlan) = Tuple(p.region)
Base.show(io::IO, p::KAR2RPlan{T}) where {T} =
  print(io, "FFTL KernelAbstractions r2r plan: ", T, " ", join(p.sz, "×"), ", ", join(("dim $d: $k" for (d, k) in zip(p.region, p.kinds)), ", "))

function LinearAlgebra.mul!(y::AbstractArray{T}, p::KAR2RPlan{T}, x::AbstractArray{T}) where {T}
  size(x) == p.sz && size(y) == p.sz || throw(DimensionMismatch("r2r plan for size $(p.sz)"))
  isempty(p.region) && return copyto!(y, x)
  src = x
  for i in eachindex(p.region)
    d = p.region[i]; S, outer = strides_around(p.sz, d)
    r2r_dim!(y, src, p.dims[i], p.backend, p.sz[d], S, outer)
    src = y
  end
  y
end

# one dimension of a KAR2RPlan; a function barrier: `dim` is concrete here
function r2r_dim!(y, src, dim::Tuple, be, n, S, outer)
  if dim[1] === :fused
    launch!(y, src, dim[3])
  elseif dim[1] === :dct1 && dim[3] isa KAFourStep
    _, _, P, u, z, _ = dim
    run!(ka_dct1_pre!, be, S * (n - 1) * outer, z, src, S, n - 1)
    run!(ka_dct1_post_fs!, be, (n - 1) ÷ 2 + 1, y, fs_raw!(z, P), u, P.S, P.P, n - 1)
  elseif dim[1] === :dct1
    _, xr, P, u, z, Z = dim
    if xr
      launch!(Z, src, P)
    else
      run!(ka_dct1_pre!, be, S * (n - 1) * outer, z, src, S, n - 1)
      launch!(Z, z, P)
    end
    run!(ka_dct1_post!, be, S * ((n - 1) ÷ 2 + 1) * outer, y, Z, u, S, n - 1)
  elseif dim[1] === :dst1
    _, P, u, z, Z = dim
    run!(ka_dst1_pre!, be, S * (n + 1) * outer, z, src, S, n + 1)
    launch!(Z, z, P)
    run!(ka_dst1_post!, be, S * ((n + 1) ÷ 2) * outer, y, Z, u, S, n + 1)
  elseif dim[1] === :dct2o
    _, kind, P, tw, z, Z = dim
    L = S * outer; Pl = cld(L, 2); dst = Int(kind == Int(FFTL.RODFT10))
    if P.rhook == 9
      launch!(y, src, P)
    else
      run!(ka_dct2o_pre!, be, Pl * n, z, src, S, n, L, Pl, dst)
      launch!(Z, z, P)
      run!(ka_dct2o_post!, be, Pl * n, y, Z, tw, S, n, L, Pl, dst)
    end
  elseif dim[1] === :half
    _, kind, P, w, tw, z, Z = dim
    M = n ÷ 2; dst = Int(kind == Int(FFTL.RODFT10) || kind == Int(FFTL.RODFT01))
    if kind == Int(FFTL.REDFT10) || kind == Int(FFTL.RODFT10)
      run!(ka_dct2_pre!, be, S * M * outer, z, src, S, n, M, dst)
      launch!(Z, z, P)
      run!(ka_dct2_post!, be, S * (M + 1) * outer, y, Z, w, tw, S, n, M, dst)
    else
      run!(ka_dct3_pre!, be, S * M * outer, Z, src, w, tw, S, n, M, dst)
      launch!(z, Z, P)
      run!(ka_dct3_post!, be, S * n * outer, y, z, S, n, M, dst)
    end
  else
    kind, L, P, pre, post, z, Z = dim
    run!(ka_r2r_pre!, be, S * L * outer, z, src, pre, S, n, L, kind)
    launch!(Z, z, P)
    run!(ka_r2r_post!, be, S * n * outer, y, Z, post, S, n, L, kind)
  end
  nothing
end

Base.:*(p::KAR2RPlan{T}, x::AbstractArray{<:Real}) where {T} = mul!(similar(x, T, p.sz), p, x)

function AbstractFFTs.plan_inv(p::KAR2RPlan{T}) where {T}
  s = prod(FFTL.r2r_scale(k, p.sz[d]) for (k, d) in zip(p.kinds, p.region); init = 1)
  AbstractFFTs.ScaledPlan(KAR2RPlan(p.backend, T, p.sz, map(FFTL.inverse_kind, p.kinds), p.region), inv(T(s)))
end

FFTL.plan_ka_rfft(backend, ::Type{T}, dims::Tuple; region = 1:length(dims), buffers = true) where {T<:AbstractFloat} =
  KARealPlan(backend, check_eltype(T), Tuple(Int.(dims)), -1; region, buffers)
FFTL.plan_ka_brfft(backend, ::Type{T}, dims::Tuple; region = 1:length(dims), buffers = true) where {T<:AbstractFloat} =
  KARealPlan(backend, check_eltype(T), Tuple(Int.(dims)), 1; region, buffers)
FFTL.plan_ka_r2r(backend, ::Type{T}, dims::Tuple, kinds; region = 1:length(dims)) where {T<:AbstractFloat} =
  KAR2RPlan(backend, check_eltype(T), Tuple(Int.(dims)), kinds, region)
