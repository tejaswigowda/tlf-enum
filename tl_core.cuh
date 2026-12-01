// tl_core.cuh - device/host code shared by both builds of tlenum (and compile-checkable with NVRTC)
#pragma once
#ifdef __CUDACC__
#ifndef HD
#define HD __host__ __device__
#endif
#else
#ifndef HD
#define HD
#endif
#endif
#ifdef __CUDACC_RTC__
typedef unsigned long long u64; typedef long long i64; typedef unsigned int u32;
#else
#include <cstdint>
typedef uint64_t u64; typedef int64_t i64; typedef uint32_t u32;
#endif
constexpr int MAXV = 10;          // variables of F (level up to 9)
constexpr int MAXFW = 16;         // 64-bit words of F's truth table (1024 points)
constexpr int MAXLW = 8;          // words of a level table
constexpr i64 BIG = (i64)1 << 60;

struct P2 { u32 a, b; };
struct Rec { u32 a, b; i64 T; i64 w[MAXV]; };
struct Cert { u64 t[MAXFW]; u64 z[MAXFW]; };   // true-point set, false-point set

enum { C_PAIRS, C_S2, C_S3, C_S3B, C_S4, C_CERT_GPU, C_CERT_CPU, C_LPYES, C_LPNO, C_HARD,
       C_CANON, C_LAB, C_ALL, C_SD, C_VFAIL, C_RCACHE, C_NC };

// ---------------------------------------------------------------- shared device/host helpers
HD inline int ctz32(u32 x) {
#ifdef __CUDA_ARCH__
  return __ffs(x) - 1;
#else
  return __builtin_ctz(x);
#endif
}
HD inline int tbit(const u64* t, u32 p) { return (int)((t[p >> 6] >> (p & 63)) & 1ULL); }

// max weighted sum over false points (mz), min over true points (mo); Gray-code walk
HD inline void mzmo(const i64* w, int nv, const u64* t, i64& mz, i64& mo) {
  u32 N = 1u << nv; i64 s = 0; u32 g = 0; mz = -BIG; mo = BIG;
  if (tbit(t, 0)) mo = 0; else mz = 0;
  for (u32 i = 1; i < N; i++) {
    int b = ctz32(i); g ^= (1u << b);
    if ((g >> b) & 1u) s += w[b]; else s -= w[b];
    if (tbit(t, g)) { if (s < mo) mo = s; } else { if (s > mz) mz = s; }
  }
}

HD inline void makeF(const u64* A, const u64* B, int m, u64* F) {
  int N = 1 << m;
  if (N >= 64) { int W = N / 64; for (int i = 0; i < W; i++) { F[i] = B[i]; F[W + i] = A[i]; } }
  else { u64 mask = (N == 64) ? ~0ULL : ((1ULL << N) - 1); F[0] = (B[0] & mask) | ((A[0] & mask) << N); }
}

struct PairCtx { const u64* tabs; const i64* wts; const i64* mzs; const i64* mos; int m; int Wl; };

// stage 2/3/3b/4 decision; returns 2,3,4(=3b),5(=Chow) with realization, or 0 (undecided)
HD inline int decide_pair(const PairCtx& c, u32 a, u32 b, const u64* F, i64* W, i64& T) {
  const int m = c.m, nv = m + 1;
  const u64* A = c.tabs + (size_t)a * c.Wl; const u64* B = c.tabs + (size_t)b * c.Wl;
  const i64* WA = c.wts + (size_t)a * m; const i64* WB = c.wts + (size_t)b * m;
  i64 sumA = 0, sumB = 0, wmA = 0, wmB = 0;
  for (int i = 0; i < m; i++) { sumA += WA[i]; sumB += WB[i]; if (WA[i] > wmA) wmA = WA[i]; if (WB[i] > wmB) wmB = WB[i]; }
  i64 mz, mo;
  mzmo(WA, m, B, mz, mo);                                     // stage 2
  if (mz < mo) {
    i64 TA = c.mzs[a] > -BIG ? c.mzs[a] + 1 : 0, TB = mo < BIG ? mo : sumA + 1;
    for (int i = 0; i < m; i++) W[i] = WA[i]; W[m] = TB - TA; T = TB; return 2;
  }
  mzmo(WB, m, A, mz, mo);                                     // stage 3
  if (mz < mo) {
    i64 TA = mz > -BIG ? mz + 1 : 0, TB = c.mos[b] < BIG ? c.mos[b] : sumB + 1;
    for (int i = 0; i < m; i++) W[i] = WB[i]; W[m] = TB - TA; T = TB; return 3;
  }
  i64 sa = sumA ? sumA : 1, sb = sumB ? sumB : 1;              // stage 3b (overflow-guarded)
  if (wmA <= ((i64)1 << 40) / sb && wmB <= ((i64)1 << 40) / sa) {
    const int LA[5] = {1, 1, 2, 1, 3}, LB[5] = {1, 2, 1, 3, 1};
    for (int r = 0; r < 5; r++) {
      i64 Wm[MAXV], sm = 0;
      for (int i = 0; i < m; i++) { Wm[i] = LA[r] * WA[i] * sb + LB[r] * WB[i] * sa; sm += Wm[i]; }
      i64 mzA, moA, mzB, moB;
      mzmo(Wm, m, A, mzA, moA); if (!(mzA < moA)) continue;
      mzmo(Wm, m, B, mzB, moB); if (!(mzB < moB)) continue;
      i64 TA = mzA > -BIG ? mzA + 1 : 0, TB = moB < BIG ? moB : sm + 1;
      for (int i = 0; i < m; i++) W[i] = Wm[i]; W[m] = TB - TA; T = TB; return 4;
    }
  }
  i64 ch[MAXV]; for (int i = 0; i < nv; i++) ch[i] = 0;        // stage 4: Chow weights of F
  u32 NF = 1u << nv;
  for (u32 p = 0; p < NF; p++) if (tbit(F, p)) for (int i = 0; i < nv; i++) ch[i] += ((p >> i) & 1u) ? 1 : -1;
  i64 mn = ch[0]; for (int i = 1; i < nv; i++) if (ch[i] < mn) mn = ch[i];
  for (int i = 0; i < nv; i++) W[i] = ch[i] - mn + 1;
  mzmo(W, nv, F, mz, mo); if (mz < mo) { T = mo; return 5; }
  for (int i = 0; i < nv; i++) { i64 r = 1; for (int j = 0; j < nv; j++) if (ch[j] < ch[i]) r++; W[i] = r; }
  mzmo(W, nv, F, mz, mo); if (mz < mo) { T = mo; return 5; }
  return 0;
}

HD inline i64 gcd64(i64 a, i64 b) { if (a < 0) a = -a; if (b < 0) b = -b; while (b) { i64 t = a % b; a = b; b = t; } return a; }
HD inline void normalise(i64* W, int nv, i64& T) {            // divide a realization by its common factor
  i64 g = T; for (int i = 0; i < nv; i++) g = gcd64(g, W[i]);
  if (g > 1) { for (int i = 0; i < nv; i++) W[i] /= g; T /= g; }
}

HD inline bool verify_real(const u64* F, int nv, const i64* W, i64 T) {
  for (int i = 0; i < nv; i++) if (W[i] < 0) return false;
  i64 mz, mo; mzmo(W, nv, F, mz, mo); return mz < T && T <= mo;
}

// orbit under variable relabelling, relevant variables, self-duality
HD inline void count_F(const u64* F, int nv, u64& lab, u64& all, u64& sd) {
  u32 N = 1u << nv; int rel = 0;
  for (int i = 0; i < nv; i++)
    for (u32 p = 0; p < N; p++) if (!((p >> i) & 1u) && tbit(F, p) != tbit(F, p | (1u << i))) { rel++; break; }
  u64 orbit = 1; for (int i = 2; i <= nv; i++) orbit *= (u64)i;
  u64 run = 1;
  for (int i = 0; i + 1 < nv; i++) {
    bool sym = true;
    for (u32 p = 0; p < N && sym; p++) {
      u32 d = ((p >> i) ^ (p >> (i + 1))) & 1u; u32 q = p ^ (d * ((1u << i) | (1u << (i + 1))));
      if (tbit(F, p) != tbit(F, q)) sym = false;
    }
    if (sym) { run++; orbit /= run; } else run = 1;
  }
  bool selfdual = true;
  for (u32 p = 0; p < N && selfdual; p++) if (tbit(F, p) == tbit(F, (N - 1) ^ p)) selfdual = false;
  lab = orbit; all = orbit << rel; sd = selfdual ? all : 0;
}

HD inline bool cert_applies(const Cert& c, const u64* F, int fw) {
  for (int w = 0; w < fw; w++) { if ((F[w] & c.t[w]) != c.t[w]) return false; if (F[w] & c.z[w]) return false; }
  return true;
}

HD inline void addc(u64* p, u64 v) {
#ifdef __CUDA_ARCH__
  atomicAdd((unsigned long long*)p, (unsigned long long)v);
#else
#pragma omp atomic
  p[0] += v;
#endif
}
HD inline u32 bump(u32* p) {
#ifdef __CUDA_ARCH__
  return atomicAdd(p, 1u);
#else
  u32 r;
#pragma omp atomic capture
  r = (*p)++;
  return r;
#endif
}

// one candidate pair through stages 2-4 (+verification and counting); returns stage or 0
HD inline int process_pair(const PairCtx& c, P2 pr, u64* ctr, Rec* recs, u32* nrec, int write) {
  u64 F[MAXFW]; const u64* A = c.tabs + (size_t)pr.a * c.Wl; const u64* B = c.tabs + (size_t)pr.b * c.Wl;
  makeF(A, B, c.m, F);
  i64 W[MAXV], T; int st = decide_pair(c, pr.a, pr.b, F, W, T);
  if (!st) return 0;
  int nv = c.m + 1;
  normalise(W, nv, T);
  if (!verify_real(F, nv, W, T)) { addc(ctr + C_VFAIL, 1); return 0; }   // never count unverified
  addc(ctr + (st == 2 ? C_S2 : st == 3 ? C_S3 : st == 4 ? C_S3B : C_S4), 1);
  u64 lab, all, sd; count_F(F, nv, lab, all, sd);
  addc(ctr + C_CANON, 1); addc(ctr + C_LAB, lab); addc(ctr + C_ALL, all); if (sd) addc(ctr + C_SD, sd);
  if (write) { u32 k = bump(nrec); Rec& r = recs[k]; r.a = pr.a; r.b = pr.b; r.T = T; for (int i = 0; i < MAXV; i++) r.w[i] = i < nv ? W[i] : 0; }
  return st;
}

// ---------------------------------------------------------------- GPU kernels
#ifdef __CUDACC__
__global__ void k_filter(const u64* tabs, u32 k, int Wl, const u32* alist, const u64* req, u32 nA,
                         const u64* off, u32* cnt, P2* out, int emit) {
  u32 ia = blockIdx.x; if (ia >= nA) return;
  u32 a = alist[ia]; const u64* A = tabs + (size_t)a * Wl; const u64* R = req + (size_t)ia * Wl;
  __shared__ u32 local;
  if (threadIdx.x == 0) local = 0;
  __syncthreads();
  u64 nA_[MAXLW], R_[MAXLW];
  for (int w = 0; w < Wl; w++) { nA_[w] = ~A[w]; R_[w] = R[w]; }
  for (u32 b = threadIdx.x; b < k; b += blockDim.x) {
    const u64* B = tabs + (size_t)b * Wl; u64 bad = 0;
    for (int w = 0; w < Wl; w++) { u64 x = B[w]; bad |= (x & nA_[w]) | ((x & R_[w]) ^ R_[w]); }
    if (!bad) { u32 j = atomicAdd(&local, 1u); if (emit) { P2 p; p.a = a; p.b = b; out[off[ia] + j] = p; } }
  }
  __syncthreads();
  if (threadIdx.x == 0) cnt[ia] = local;
}
__global__ void k_pairs(PairCtx c, const P2* pairs, u32 np, u64* ctr, P2* rem, u32* nrem, Rec* recs, u32* nrec, int write) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= np) return;
  if (!process_pair(c, pairs[i], ctr, recs, nrec, write)) { u32 j = atomicAdd(nrem, 1u); rem[j] = pairs[i]; }
}
__global__ void k_cert(PairCtx c, const P2* rem, u32 nr, const Cert* certs, u32 nc, u64* ctr, P2* rem2, u32* nrem2) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nr) return;
  u64 F[MAXFW]; makeF(c.tabs + (size_t)rem[i].a * c.Wl, c.tabs + (size_t)rem[i].b * c.Wl, c.m, F);
  int fw = ((1 << (c.m + 1)) + 63) / 64;
  for (u32 j = 0; j < nc; j++) if (cert_applies(certs[j], F, fw)) { atomicAdd((unsigned long long*)(ctr + C_CERT_GPU), 1ULL); return; }
  u32 k = atomicAdd(nrem2, 1u); rem2[k] = rem[i];
}
#endif

// ---------------------------------------------------------------- wave filter (cert-first on the GPU)
// pair i belongs to group gid[i] (one group per A); its certificates are certs[coff[g] .. coff[g+1]); gcache is the global cache.
HD inline int wave_keep(const PairCtx& c, P2 pr, u32 g, const u32* coff, const Cert* certs, const Cert* gcache, u32 ng) {
  u64 F[MAXFW]; makeF(c.tabs + (size_t)pr.a * c.Wl, c.tabs + (size_t)pr.b * c.Wl, c.m, F);
  int fw = ((1 << (c.m + 1)) + 63) / 64;
  for (u32 j = coff[g]; j < coff[g + 1]; j++) if (cert_applies(certs[j], F, fw)) return 0;
  for (u32 j = 0; j < ng; j++) if (cert_applies(gcache[j], F, fw)) return 0;
  return 1;
}
#ifdef __CUDACC__
__global__ void k_wave(PairCtx c, const P2* pr, const u32* gid, u32 n, const u32* coff, const Cert* certs, const Cert* gcache, u32 ng, unsigned char* keep) {
  u32 i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
  keep[i] = (unsigned char)wave_keep(c, pr[i], gid[i], coff, certs, gcache, ng);
}
#endif
