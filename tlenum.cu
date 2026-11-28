// tlenum.cu - pair-recursion enumerator for canonical positive threshold functions.
//
// Level m (canonical threshold functions on m variables, each with an integer realization)
// -> level m+1, counted exactly (canonical, labelled positive, A000609, self-dual checksum).
//
// One source, two builds:
//   GPU:  nvcc -O3 -arch=sm_80 -Xcompiler -fopenmp -o tlenum tlenum.cu
//   CPU:  g++ -O3 -march=native -fopenmp -x c++ -o tlenum_cpu tlenum.cu
// The per-pair decision code is shared; the GPU build runs stages 1-4 and the certificate-cache
// check on the device, and the exact LP stage on host threads in both builds.
//
// Stages per candidate pair (A, B), F = x_m * A + B with x_m the weakest variable:
//   1  bit filter: B <= A and R(A) <= B (order conditions)
//   2  A's realization realizes B          3  B's realization realizes A
//   3b weight vectors between W_A and W_B  4  Chow weights of F (raw and rank)
//   5  certificate cache (non-threshold certificates: point sets, reusable across pairs)
//   6  exact LP (dual phase-I simplex): integer weights or an equal-mass domination certificate,
//      both verified exactly; anything that fails verification goes to hard_pairs.tsv
// Every accepted F is re-verified on all 2^(m+1) points with integer arithmetic before counting.
#include <dirent.h>
#include <sys/stat.h>
#include <array>
#include <cerrno>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <set>
#include <map>
#include <fstream>
#include <numeric>
#include <sstream>
#ifdef _OPENMP
#include <omp.h>
#ifndef __CUDACC__
#include <parallel/algorithm>
#define PSORT __gnu_parallel::sort
#else
#define PSORT std::sort
#endif
#endif
#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)
#else
#define HD
#endif

#include "tl_core.cuh"
static const char* CNAMES[C_NC] = {"pairs", "s2", "s3", "s3b", "s4", "cert_gpu", "cert_cpu", "lp_yes", "lp_no", "hard",
                                   "canon", "labelled", "all", "selfdual_all", "verify_fail", "pool"};

// ---------------------------------------------------------------- exact LP (host)
static bool cf_rational(double x, long long maxden, long long& p, long long& q) {   // limit_denominator
  if (!std::isfinite(x)) return false;
  long long p0 = 0, q0 = 1, p1 = 1, q1 = 0; double v = x;
  for (int it = 0; it < 64; it++) {
    double a = std::floor(v); long long ai = (long long)a;
    long long q2 = q0 + ai * q1; if (q2 > maxden) break;
    long long p2 = p0 + ai * p1; p0 = p1; q0 = q1; p1 = p2; q1 = q2;
    double frac = v - a; if (frac < 1e-15) break; v = 1.0 / frac;
  }
  if (q1 == 0) return false; p = p1; q = q1; return true;
}
static long long lcm_ll(long long a, long long b) { long long g = std::gcd(a, b); return a / g * b; }

struct LPOut { int status; i64 w[MAXV]; i64 T; Cert cert; };   // status 1 threshold, 2 not, 0 unresolved

// reg = 1: F is regular (x_0 strongest ... x_{n-1} weakest). Use only shift-extreme points and ordered weights
// w_i = d_i + ... + d_{n-1}, d >= 0. A "yes" is verified on all points as always; a "no" returns 0 (unresolved)
// so that the caller runs the full LP, which produces the certificate.
static int dual_simplex_lp(const u64* F, int nv, LPOut& out, int reg = 0) {
  u32 N = 1u << nv; std::vector<u32> tp, fp;
  for (u32 p = 0; p < N; p++) {
    if (tbit(F, p)) { bool mn = true; for (int i = 0; i < nv; i++) if (((p >> i) & 1u) && tbit(F, p ^ (1u << i))) { mn = false; break; }
      if (reg && mn) for (int i = 0; i + 1 < nv && mn; i++) if (((p >> i) & 1u) && !((p >> (i + 1)) & 1u) && tbit(F, p ^ (3u << i))) mn = false;
      if (mn) tp.push_back(p); }
    else { bool mx = true; for (int i = 0; i < nv; i++) if (!((p >> i) & 1u) && !tbit(F, p | (1u << i))) { mx = false; break; }
      if (reg && mx) for (int i = 0; i + 1 < nv && mx; i++) if (!((p >> i) & 1u) && ((p >> (i + 1)) & 1u) && !tbit(F, p ^ (3u << i))) mx = false;
      if (mx) fp.push_back(p); }
  }
  int nT = tp.size(), nZ = fp.size();
  if (nT == 0 || nZ == 0) { out.status = 1; for (int i = 0; i < nv; i++) out.w[i] = 1; out.T = nT ? 0 : nv + 1; return 1; }
  // dual system: sum lam = 1, sum mu = 1, sum lam p_i - sum mu q_i + s_i = 0, all >= 0
  const int R = nv + 2, C = nT + nZ + nv + 2, ART0 = nT + nZ + nv;
  std::vector<double> tab((size_t)R * (C + 1), 0.0), rc(C, 0.0);
  auto at = [&](int r, int c) -> double& { return tab[(size_t)r * (C + 1) + c]; };
  auto coef = [&](u32 p, int i) -> double { return reg ? (double)__builtin_popcount(p & ((2u << i) - 1)) : (double)((p >> i) & 1u); };  // d-space: w.p = sum_i d_i |p ∩ {0..i}|
  for (int j = 0; j < nT; j++) { at(0, j) = 1; for (int i = 0; i < nv; i++) at(2 + i, j) = coef(tp[j], i); }
  for (int j = 0; j < nZ; j++) { at(1, nT + j) = 1; for (int i = 0; i < nv; i++) at(2 + i, nT + j) = -coef(fp[j], i); }
  for (int i = 0; i < nv; i++) at(2 + i, nT + nZ + i) = 1;
  at(0, ART0) = 1; at(1, ART0 + 1) = 1; at(0, C) = 1; at(1, C) = 1;
  std::vector<int> basis(R); basis[0] = ART0; basis[1] = ART0 + 1; for (int i = 0; i < nv; i++) basis[2 + i] = nT + nZ + i;
  for (int j = 0; j < C; j++) rc[j] = (j >= ART0 ? 1.0 : 0.0) - at(0, j) - at(1, j);
  const double eps = 1e-10;
  for (int it = 0; it < 20000; it++) {
    int e = -1; for (int j = 0; j < C; j++) if (rc[j] < -eps) { e = j; break; }      // Bland
    if (e < 0) break;
    int l = -1; double best = 0;
    for (int r = 0; r < R; r++) if (at(r, e) > eps) {
      double ratio = at(r, C) / at(r, e);
      if (l < 0 || ratio < best - 1e-14 || (std::fabs(ratio - best) <= 1e-14 && basis[r] < basis[l])) { l = r; best = ratio; }
    }
    if (l < 0) return 0;   // unbounded cannot happen in phase I; treat as unresolved
    double pv = at(l, e); for (int j = 0; j <= C; j++) at(l, j) /= pv;
    for (int r = 0; r < R; r++) if (r != l && at(r, e) != 0.0) { double f = at(r, e); for (int j = 0; j <= C; j++) at(r, j) -= f * at(l, j); }
    double f = rc[e]; for (int j = 0; j < C; j++) rc[j] -= f * at(l, j);
    basis[l] = e;
  }
  double obj = 0; for (int r = 0; r < R; r++) if (basis[r] >= ART0) obj += at(r, C);

  if (obj < 1e-9 && reg) return 0;                   // no ordered realization: let the full LP produce the certificate
  if (obj < 1e-9) {                                   // feasible dual: not threshold; certificate
    std::vector<double> x(nT + nZ, 0.0);
    for (int r = 0; r < R; r++) if (basis[r] < nT + nZ) x[basis[r]] = std::max(0.0, at(r, C));
    long long L = 1; std::vector<long long> num(nT + nZ, 0), den(nT + nZ, 1);
    for (int j = 0; j < nT + nZ; j++) if (x[j] > 1e-12) { if (!cf_rational(x[j], 1000000, num[j], den[j])) return 0; L = lcm_ll(L, den[j]); if (L > (1LL << 40)) return 0; }
    std::vector<long long> lam(nT + nZ, 0); long long sl = 0, sm = 0;
    for (int j = 0; j < nT + nZ; j++) { lam[j] = num[j] * (L / den[j]); if (j < nT) sl += lam[j]; else sm += lam[j]; }
    if (sl != sm || sl == 0) return 0;
    for (int i = 0; i < nv; i++) { long long l1 = 0, r1 = 0; for (int j = 0; j < nT; j++) if ((tp[j] >> i) & 1u) l1 += lam[j];
      for (int j = 0; j < nZ; j++) if ((fp[j] >> i) & 1u) r1 += lam[nT + j]; if (l1 > r1) return 0; }
    std::memset(&out.cert, 0, sizeof(Cert));
    for (int j = 0; j < nT; j++) if (lam[j]) out.cert.t[tp[j] >> 6] |= 1ULL << (tp[j] & 63);
    for (int j = 0; j < nZ; j++) if (lam[nT + j]) out.cert.z[fp[j] >> 6] |= 1ULL << (fp[j] & 63);
    out.status = 2; return 2;
  }
  // infeasible dual: Farkas multipliers give weights w = -v
  double wv[MAXV], wmax = 0;
  for (int i = 0; i < nv; i++) { wv[i] = rc[nT + nZ + i]; if (wv[i] < 0) wv[i] = 0; if (wv[i] > wmax) wmax = wv[i]; }   // y_{2+i} = -rc, w = -y = rc
  if (wmax <= 0) return 0;
  if (reg) { double acc = 0; for (int i = nv - 1; i >= 0; i--) { acc += wv[i]; wv[i] = acc; } wmax = wv[0]; if (wmax <= 0) return 0; }
  for (int i = 0; i < nv; i++) wv[i] /= wmax;
  i64 W[MAXV];
  auto try_w = [&](const i64* Wc) -> bool {
    i64 mn = BIG; for (u32 j = 0; j < (u32)nT; j++) { i64 s = 0; for (int i = 0; i < nv; i++) if ((tp[j] >> i) & 1u) s += Wc[i]; if (s < mn) mn = s; }
    // screen on the boundary points first (exact for nonnegative weights, ordered weights in reg mode); full check only on success
    for (u32 j = 0; j < (u32)nZ; j++) { i64 s = 0; for (int i = 0; i < nv; i++) if ((fp[j] >> i) & 1u) s += Wc[i]; if (s >= mn) return false; }
    if (verify_real(F, nv, Wc, mn)) { for (int i = 0; i < nv; i++) out.w[i] = Wc[i]; out.T = mn; normalise(out.w, nv, out.T); out.status = 1; return true; }
    return false;
  };
  for (int sc = 1; sc <= 4096; sc = sc < 64 ? sc + 1 : sc * 2) {          // small integer weights first
    for (int i = 0; i < nv; i++) W[i] = (i64)std::llround(wv[i] * sc); if (try_w(W)) return 1; }
  for (long long md : {1000LL, 100000LL, 10000000LL}) {
    long long L = 1; long long nu[MAXV], de[MAXV]; bool ok = true;
    for (int i = 0; i < nv; i++) { if (!cf_rational(wv[i], md, nu[i], de[i])) { ok = false; break; } L = lcm_ll(L, de[i]); if (L > (1LL << 40)) { ok = false; break; } }
    if (ok) { for (int i = 0; i < nv; i++) W[i] = nu[i] * (L / de[i]); if (try_w(W)) return 1; }
  }
  for (int sc = 1; sc <= (1 << 20); sc <<= 1) { for (int i = 0; i < nv; i++) W[i] = (i64)std::llround(wv[i] * sc); if (try_w(W)) return 1; }
  return 0;
}

// ---------------------------------------------------------------- level I/O
struct Level { int m = 0, Wl = 0; u32 k = 0; std::vector<u64> tabs; std::vector<i64> wts, T, mzs, mos; };
static Level load_level(const char* path) {
  FILE* f = fopen(path, "rb"); if (!f) { perror(path); exit(1); }
  char magic[4]; int32_t hm, hw; int64_t hk;
  if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "TLV1", 4) || fread(&hm, 4, 1, f) != 1 || fread(&hw, 4, 1, f) != 1 || fread(&hk, 8, 1, f) != 1) { fprintf(stderr, "bad level header\n"); exit(1); }
  Level L; L.m = hm; L.Wl = hw; L.k = (u32)hk;
  L.tabs.resize((size_t)L.k * L.Wl); L.wts.resize((size_t)L.k * L.m); L.T.resize(L.k);
  if (fread(L.tabs.data(), 8, L.tabs.size(), f) != L.tabs.size() || fread(L.wts.data(), 8, L.wts.size(), f) != L.wts.size() || fread(L.T.data(), 8, L.k, f) != L.k) { fprintf(stderr, "short level file\n"); exit(1); }
  fclose(f);
  // re-solve oversized realizations to small integer weights (helps the midpoint stage)
  long long renorm = 0, failed = 0;
  #pragma omp parallel for schedule(dynamic, 1024) reduction(+:renorm, failed)
  for (long long i = 0; i < (long long)L.k; i++) {
    i64* w = &L.wts[(size_t)i * L.m]; i64 mx = 0; for (int j = 0; j < L.m; j++) if (w[j] > mx) mx = w[j];
    if (mx <= (1 << 16)) continue;
    LPOut o; u64 tb[MAXFW] = {0}; for (int j = 0; j < L.Wl; j++) tb[j] = L.tabs[(size_t)i * L.Wl + j];
    if (dual_simplex_lp(tb, L.m, o) == 1) { for (int j = 0; j < L.m; j++) w[j] = o.w[j]; L.T[i] = o.T; renorm++; } else failed++;
  }
  if (renorm || failed) printf("re-solved %lld oversized realizations (%lld kept as given)\n", renorm, failed);
  L.mzs.resize(L.k); L.mos.resize(L.k);
  #pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)L.k; i++) mzmo(&L.wts[(size_t)i * L.m], L.m, &L.tabs[(size_t)i * L.Wl], L.mzs[i], L.mos[i]);
  return L;
}

// Level m+1 assembled in memory from tlenum --write records over a parent level m (no level file needed):
// F = B || A, realization (w, T) from the record. Every record was verified when it was written; mzs/mos recomputed.
struct RecW { uint32_t a, b; int64_t T; int64_t w[10]; };
static Level load_level_records(const char* parent, const char* rpath) {
  Level P = load_level(parent);
  std::vector<std::string> files; struct stat st;
  if (stat(rpath, &st) == 0 && S_ISDIR(st.st_mode)) {
    DIR* d = opendir(rpath); dirent* e;
    while ((e = readdir(d))) { std::string n = e->d_name; if (n.rfind("records_", 0) == 0 && n.size() > 4 && n.substr(n.size() - 4) == ".bin") files.push_back(std::string(rpath) + "/" + n); }
    closedir(d); std::sort(files.begin(), files.end());
  } else if (stat(rpath, &st) == 0) files.push_back(rpath);
  if (files.empty()) { fprintf(stderr, "no records found at %s (expected a directory of records_*.bin or one records file)\n", rpath); exit(1); }
  u64 tot = 0; for (auto& f : files) { struct stat s2; if (stat(f.c_str(), &s2)) { perror(f.c_str()); exit(1); } tot += s2.st_size / sizeof(RecW); }
  { int mm = P.m + 1, ww = mm >= 6 ? 1 << (mm - 6) : 1;
    printf("level %d from %zu record files: %llu functions; needs about %.0f GB of memory (+%.0f GB with --index)\n", mm, files.size(), (unsigned long long)tot,
           tot * (8.0 * ww + 8.0 * mm + 24.0) / 1e9, tot * (8.0 * ww + 4.0) / 1e9); fflush(stdout); }
  if (tot >= (1ULL << 32)) { fprintf(stderr, "too many records for 32-bit indices\n"); exit(1); }
  Level L; L.m = P.m + 1; L.Wl = L.m >= 6 ? 1 << (L.m - 6) : 1; L.k = (u32)tot;
  L.tabs.assign((size_t)L.k * L.Wl, 0); L.wts.resize((size_t)L.k * L.m); L.T.resize(L.k);
  u64 at = 0; std::vector<RecW> buf;
  for (auto& fn : files) {
    FILE* f = fopen(fn.c_str(), "rb"); if (!f) { perror(fn.c_str()); exit(1); }
    while (true) {
      buf.resize(1 << 22); size_t got = fread(buf.data(), sizeof(RecW), buf.size(), f); if (!got) break;
      int half = 1 << P.m;
      #pragma omp parallel for schedule(static)
      for (long long r = 0; r < (long long)got; r++) {
        size_t i = at + r; const u64* A = &P.tabs[(size_t)buf[r].a * P.Wl]; const u64* B = &P.tabs[(size_t)buf[r].b * P.Wl]; u64* F = &L.tabs[i * L.Wl];
        if (half >= 64) { int hw = half / 64; for (int w = 0; w < hw; w++) { F[w] = B[w]; F[hw + w] = A[w]; } }
        else { u64 msk = (1ULL << half) - 1; F[0] = (B[0] & msk) | ((A[0] & msk) << half); }
        for (int j2 = 0; j2 < L.m; j2++) L.wts[i * L.m + j2] = buf[r].w[j2];
        L.T[i] = buf[r].T;
      }
      at += got;
    }
    fclose(f);
  }
  printf("level m=%d assembled from %zu record files over %s: %u functions\n", L.m, files.size(), parent, L.k); fflush(stdout);
  long long renorm = 0, failed = 0;
  #pragma omp parallel for schedule(dynamic, 4096) reduction(+:renorm, failed)
  for (long long i = 0; i < (long long)L.k; i++) {
    i64* w = &L.wts[(size_t)i * L.m]; i64 mx = 0; for (int j2 = 0; j2 < L.m; j2++) if (w[j2] > mx) mx = w[j2];
    if (mx <= (1 << 16)) continue;
    LPOut o; u64 tb[MAXFW] = {0}; for (int j2 = 0; j2 < L.Wl; j2++) tb[j2] = L.tabs[(size_t)i * L.Wl + j2];
    if (dual_simplex_lp(tb, L.m, o, 1) == 1 || dual_simplex_lp(tb, L.m, o) == 1) { for (int j2 = 0; j2 < L.m; j2++) w[j2] = o.w[j2]; L.T[i] = o.T; renorm++; } else failed++;
  }
  if (renorm || failed) printf("re-solved %lld oversized realizations (%lld kept as given)\n", renorm, failed);
  L.mzs.resize(L.k); L.mos.resize(L.k);
  #pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)L.k; i++) mzmo(&L.wts[(size_t)i * L.m], L.m, &L.tabs[(size_t)i * L.Wl], L.mzs[i], L.mos[i]);
  return L;
}

static void req_mask(const u64* A, int m, u64* R, int Wl) {
  for (int w = 0; w < Wl; w++) R[w] = 0;
  u32 N = 1u << m;
  for (int i = 0; i < m; i++) for (u32 p = 0; p < N; p++) if (!((p >> i) & 1u) && tbit(A, p)) { u32 q = p | (1u << i); R[q >> 6] |= 1ULL << (q & 63); }
}


// ---------------------------------------------------------------- indexed pair generation (P4): implicit trie over the level
// The tables are sorted under a bit permutation; for each A the B's with R(A) <= B <= A are found by a DFS that
// descends only into the branches the constraints allow. Work grows with the pairs found, not with the level size.
struct PairIndex {
  int Wl = 0; u32 k = 0, N = 0, leaf = 32; std::vector<u32> perm, id; std::vector<u64> P;
  void permute(const u64* t, u64* o) const {
    for (int w = 0; w < Wl; w++) o[w] = 0;
    for (u32 j = 0; j < N; j++) if ((t[perm[j] >> 6] >> (perm[j] & 63)) & 1) o[j >> 6] |= 1ULL << (63 - (j & 63));
  }
  static int pbit(const u64* o, u32 j) { return (o[j >> 6] >> (63 - (j & 63))) & 1; }
  void build(const u64* tabs, u32 k_, int m, int Wl_) {
    Wl = Wl_; k = k_; N = 1u << m;
    std::vector<double> ones(N, 0), forced(N, 0);
    #pragma omp parallel
    { std::vector<double> o1(N, 0), f1(N, 0); std::vector<u64> R(Wl);
      long long stride = std::max<long long>(1, (long long)k / 2000000);   // bit statistics from <= 2M parents
      #pragma omp for schedule(static) nowait
      for (long long a = 0; a < (long long)k; a += stride) { const u64* A = tabs + (size_t)a * Wl; req_mask(A, m, R.data(), Wl);
        for (u32 p = 0; p < N; p++) { int x = (A[p >> 6] >> (p & 63)) & 1, r = (R[p >> 6] >> (p & 63)) & 1; o1[p] += x; f1[p] += (!x) | r; } }
      #pragma omp critical
      for (u32 p = 0; p < N; p++) { ones[p] += o1[p]; forced[p] += f1[p]; } }
    long long st2 = std::max<long long>(1, (long long)k / 2000000); double ksamp = (double)((k + st2 - 1) / st2);
    auto H = [&](u32 p) { double q = ones[p] / ksamp; return (q <= 0 || q >= 1) ? 0.0 : -(q * std::log2(q) + (1 - q) * std::log2(1 - q)); };
    perm.resize(N); for (u32 p = 0; p < N; p++) perm[p] = p;
    std::stable_sort(perm.begin(), perm.end(), [&](u32 x, u32 y) { return H(x) * forced[x] > H(y) * forced[y]; });
    // one permuted copy, kept in original order; the sorted order lives in id[] (rows are read as P[id[r]])
    P.resize((size_t)k * Wl);
    #pragma omp parallel for schedule(static)
    for (long long a = 0; a < (long long)k; a++) permute(tabs + (size_t)a * Wl, &P[(size_t)a * Wl]);
    id.resize(k); for (u32 i = 0; i < k; i++) id[i] = i;
    PSORT(id.begin(), id.end(), [&](u32 x, u32 y) { const u64* X = &P[(size_t)x * Wl]; const u64* Y = &P[(size_t)y * Wl];
      for (int w = 0; w < Wl; w++) if (X[w] != Y[w]) return X[w] < Y[w]; return false; });
  }
  void dfs(u32 lo, u32 hi, u32 j, const u64* A, const u64* R, u32 a, std::vector<P2>& out) const {
    if (hi - lo <= leaf || j == N) {
      for (u32 r = lo; r < hi; r++) { const u64* B = &P[(size_t)id[r] * Wl]; u64 bad = 0;
        for (int w = 0; w < Wl; w++) bad |= (B[w] & ~A[w]) | (R[w] & ~B[w]);
        if (!bad) out.push_back({a, id[r]}); }
      return;
    }
    u32 x = lo, y = hi;
    while (x < y) { u32 mid = x + (y - x) / 2; if (pbit(&P[(size_t)id[mid] * Wl], j)) y = mid; else x = mid + 1; }
    if (pbit(R, j)) { if (x < hi) dfs(x, hi, j + 1, A, R, a, out); }
    else if (!pbit(A, j)) { if (lo < x) dfs(lo, x, j + 1, A, R, a, out); }
    else { if (lo < x) dfs(lo, x, j + 1, A, R, a, out); if (x < hi) dfs(x, hi, j + 1, A, R, a, out); }
  }
  // all candidate pairs for A's alist[0..nA), grouped by A in alist order
  void pairs(const std::vector<u32>& alist, const u64* tabs, const std::vector<u64>& req, std::vector<P2>& out) const {
    u32 nA = alist.size(); std::vector<std::vector<P2>> per(nA);
    #pragma omp parallel for schedule(dynamic, 16)
    for (long long i = 0; i < (long long)nA; i++) {
      u64 Ap[MAXFW], Rp[MAXFW]; permute(tabs + (size_t)alist[i] * Wl, Ap); permute(&req[(size_t)i * Wl], Rp);
      dfs(0, k, 0, Ap, Rp, alist[i], per[i]);
    }
    size_t tot = 0; for (auto& v : per) tot += v.size();
    out.clear(); out.reserve(tot); for (auto& v : per) out.insert(out.end(), v.begin(), v.end());
  }
};

// ---------------------------------------------------------------- driver
int main(int argc, char** argv) {
  std::string levelp, countsp, outdir = "run"; long long batch_pairs = 32LL << 20; u32 a0 = 0, a1 = 0xffffffffu;
  int cache_cap = 4096, write = 0, local_cap = 512, rcap = 0, use_index = 0, reglp = 1;
  std::string parentp, recordsp; long long sample_blocks = 0; u32 block = 256; u64 seed = 1;
  for (int i = 1; i < argc; i++) {
    std::string s = argv[i];
    if (s == "--level") levelp = argv[++i]; else if (s == "--counts") countsp = argv[++i];
    else if (s == "--out") outdir = argv[++i]; else if (s == "--batch-pairs") batch_pairs = atoll(argv[++i]);
    else if (s == "--range") { a0 = (u32)atoll(argv[++i]); a1 = (u32)atoll(argv[++i]); }
    else if (s == "--cache") cache_cap = atoi(argv[++i]); else if (s == "--write") write = 1; else if (s == "--pool") rcap = atoi(argv[++i]); else if (s == "--index") use_index = 1; else if (s == "--no-reglp") reglp = 0;
    else if (s == "--parent") parentp = argv[++i]; else if (s == "--records") recordsp = argv[++i];
    else if (s == "--sample-blocks") sample_blocks = atoll(argv[++i]); else if (s == "--block") block = (u32)atoi(argv[++i]); else if (s == "--seed") seed = strtoull(argv[++i], 0, 10);
    else { fprintf(stderr, "unknown argument %s\n", s.c_str()); return 1; }
  }
  if (levelp.empty() && (parentp.empty() || recordsp.empty())) { fprintf(stderr, "usage: %s (--level levelM.tlv | --parent levelP.tlv --records DIR|FILE) [--counts counts_M.bin] [--out DIR] [--range a0 a1]\n"
    "       [--batch-pairs N] [--cache C] [--write] [--index] [--sample-blocks NB [--block 256] [--seed S]]\n", argv[0]); return 1; }
  auto t_start = std::chrono::steady_clock::now();
  Level L = levelp.empty() ? load_level_records(parentp.c_str(), recordsp.c_str()) : load_level(levelp.c_str());
  if (levelp.empty()) levelp = recordsp + "@" + parentp;
  const int m = L.m, nv = m + 1, Wl = L.Wl, fw = ((1 << nv) + 63) / 64;
  if (nv > MAXV || Wl > MAXLW) { fprintf(stderr, "level too large for this build\n"); return 1; }
  if (a1 > L.k) a1 = L.k;
  std::string mk = "mkdir -p " + outdir; if (system(mk.c_str())) {}
  std::vector<u64> counts;
  if (!countsp.empty()) { FILE* f = fopen(countsp.c_str(), "rb"); if (f) { counts.resize(L.k); if (fread(counts.data(), 8, L.k, f) != L.k) counts.clear(); fclose(f); } }
  // batches of A's with bounded pair totals (needs counts) or fixed size
  std::vector<std::pair<u32, u32>> batches;
  u64 nblocks_all = 0;
  if (sample_blocks > 0) {   // sampling mode: random blocks of `block` consecutive A's, one batch each
    nblocks_all = ((u64)(a1 - a0) + block - 1) / block;
    std::vector<std::pair<u64, u32>> h;
    for (u64 b = 0; b < nblocks_all; b++) { u64 x = b ^ (seed * 0x9e3779b97f4a7c15ULL); x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; h.push_back({x ^ (x >> 31), (u32)b}); }
    std::sort(h.begin(), h.end()); if ((u64)sample_blocks < h.size()) h.resize(sample_blocks);
    std::sort(h.begin(), h.end(), [](auto& x, auto& y) { return x.second < y.second; });
    for (auto& e : h) { u32 lo = a0 + e.second * block; batches.push_back({lo, std::min(a1, lo + block)}); }
  }
  else for (u32 a = a0; a < a1;) {
    u32 b = a; long long tot = 0;
    while (b < a1 && (b == a || (counts.empty() ? (b - a) < 1024 : tot + (long long)counts[b] <= batch_pairs))) { tot += counts.empty() ? 0 : counts[b]; b++; }
    batches.push_back({a, b}); a = b;
  }
  std::set<u32> done; std::string progp = outdir + "/progress.tsv";
  char params[512]; snprintf(params, sizeof params, "#params level=%s k=%u range=%u,%u batch_pairs=%lld counts=%s pool=%d index=%d sample=%s/%u/%llu", levelp.c_str(), L.k, a0, a1, batch_pairs, counts.empty() ? "no" : "yes", rcap, use_index, sample_blocks > 0 ? "blocks" : "no", block, (unsigned long long)seed);
  { std::ifstream in(progp); std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("#params", 0) == 0) { if (line != params) { fprintf(stderr, "progress.tsv in %s was made with different settings:\n  %s\nnow:\n  %s\nuse the same settings or a new --out directory\n", outdir.c_str(), line.c_str(), params); return 1; } continue; }
      if (line.empty() || line[0] == '#') continue; done.insert((u32)std::stoul(line)); } }
  FILE* prog = fopen(progp.c_str(), "a");
  if (ftell(prog) == 0) { fprintf(prog, "%s\n#a0\ta1", params); for (int c = 0; c < C_NC; c++) fprintf(prog, "\t%s", CNAMES[c]); fprintf(prog, "\tseconds\n"); }
  FILE* hard = fopen((outdir + "/hard_pairs.tsv").c_str(), "a");
  printf("level m=%d: %u functions, %d words/table; A range [%u,%u) in %zu batches (%zu already done)\n", m, L.k, Wl, a0, a1, batches.size(), done.size());
  fflush(stdout);
  PairCtx hc{L.tabs.data(), L.wts.data(), L.mzs.data(), L.mos.data(), m, Wl};
  std::vector<Cert> cache; size_t cache_head = 0;      // FIFO ring
#ifdef __CUDACC__
  u64 *d_tabs; i64 *d_wts, *d_mz, *d_mo; u64* d_ctr; Cert* d_cache;
  CK(cudaMalloc(&d_tabs, L.tabs.size() * 8)); CK(cudaMalloc(&d_wts, L.wts.size() * 8)); CK(cudaMalloc(&d_mz, L.k * 8)); CK(cudaMalloc(&d_mo, L.k * 8));
  CK(cudaMemcpy(d_tabs, L.tabs.data(), L.tabs.size() * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_wts, L.wts.data(), L.wts.size() * 8, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(d_mz, L.mzs.data(), L.k * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_mo, L.mos.data(), L.k * 8, cudaMemcpyHostToDevice));
  CK(cudaMalloc(&d_ctr, C_NC * 8)); CK(cudaMalloc(&d_cache, sizeof(Cert) * cache_cap));
  PairCtx dc{d_tabs, d_wts, d_mz, d_mo, m, Wl};
  size_t cap = 0; P2 *d_pairs = nullptr, *d_rem = nullptr, *d_rem2 = nullptr; Rec* d_recs = nullptr; u32* d_n = nullptr;
  CK(cudaMalloc(&d_n, 4 * 4));
#endif
  PairIndex PI;
  if (use_index) { auto ti = std::chrono::steady_clock::now(); PI.build(L.tabs.data(), L.k, m, Wl);
    printf("pair index built in %.1fs (%.1f GB)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - ti).count(), PI.P.size() * 8.0 / 1e9); fflush(stdout); }
  u64 tot[C_NC] = {0};
  for (auto& bt : batches) {
    if (done.count(bt.first)) continue;
    auto t0 = std::chrono::steady_clock::now();
    u32 nA = bt.second - bt.first;
    std::vector<u32> alist(nA); for (u32 i = 0; i < nA; i++) alist[i] = bt.first + i;
    std::vector<u64> req((size_t)nA * Wl);
    for (u32 i = 0; i < nA; i++) req_mask(&L.tabs[(size_t)alist[i] * Wl], m, &req[(size_t)i * Wl], Wl);
    u64 ctr[C_NC] = {0}; std::vector<P2> rem2h; std::vector<Rec> recs;
#ifdef __CUDACC__
    u32 *d_alist = nullptr, *d_cnt = nullptr; u64 *d_req = nullptr, *d_off = nullptr; u64 np = 0; std::vector<P2> hpairs;
    if (use_index) { PI.pairs(alist, L.tabs.data(), req, hpairs); np = hpairs.size(); }
    else {
      CK(cudaMalloc(&d_alist, nA * 4)); CK(cudaMalloc(&d_cnt, nA * 4)); CK(cudaMalloc(&d_req, req.size() * 8)); CK(cudaMalloc(&d_off, nA * 8));
      CK(cudaMemcpy(d_alist, alist.data(), nA * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_req, req.data(), req.size() * 8, cudaMemcpyHostToDevice));
      k_filter<<<nA, 256>>>(d_tabs, L.k, Wl, d_alist, d_req, nA, d_off, d_cnt, nullptr, 0); CK(cudaGetLastError());
      std::vector<u32> cnt(nA); CK(cudaMemcpy(cnt.data(), d_cnt, nA * 4, cudaMemcpyDeviceToHost));
      std::vector<u64> off(nA); for (u32 i = 0; i < nA; i++) { off[i] = np; np += cnt[i]; }
      CK(cudaMemcpy(d_off, off.data(), nA * 8, cudaMemcpyHostToDevice));
    }
    if (np > cap) {
      if (d_pairs) { cudaFree(d_pairs); cudaFree(d_rem); cudaFree(d_rem2); if (d_recs) cudaFree(d_recs); }
      cap = np + np / 8 + 1024;
      CK(cudaMalloc(&d_pairs, cap * sizeof(P2))); CK(cudaMalloc(&d_rem, cap * sizeof(P2))); CK(cudaMalloc(&d_rem2, cap * sizeof(P2)));
      if (write) CK(cudaMalloc(&d_recs, cap * sizeof(Rec))); else d_recs = nullptr;
    }
    if (use_index) { if (np) CK(cudaMemcpy(d_pairs, hpairs.data(), np * sizeof(P2), cudaMemcpyHostToDevice)); }
    else { k_filter<<<nA, 256>>>(d_tabs, L.k, Wl, d_alist, d_req, nA, d_off, d_cnt, d_pairs, 1); CK(cudaGetLastError()); }
    CK(cudaMemset(d_ctr, 0, C_NC * 8)); CK(cudaMemset(d_n, 0, 16));
    u32 thr = 256;
    if (np) k_pairs<<<(u32)((np + thr - 1) / thr), thr>>>(dc, d_pairs, (u32)np, d_ctr, d_rem, d_n, d_recs, d_n + 2, write);
    CK(cudaGetLastError()); u32 hn[4]; CK(cudaMemcpy(hn, d_n, 16, cudaMemcpyDeviceToHost));
    u32 nr = hn[0];
    if (!cache.empty()) CK(cudaMemcpy(d_cache, cache.data(), cache.size() * sizeof(Cert), cudaMemcpyHostToDevice));
    if (nr) k_cert<<<(nr + thr - 1) / thr, thr>>>(dc, d_rem, nr, d_cache, (u32)cache.size(), d_ctr, d_rem2, d_n + 1);
    CK(cudaGetLastError()); CK(cudaMemcpy(hn, d_n, 16, cudaMemcpyDeviceToHost));
    rem2h.resize(hn[1]); if (hn[1]) CK(cudaMemcpy(rem2h.data(), d_rem2, hn[1] * sizeof(P2), cudaMemcpyDeviceToHost));
    if (write && hn[2]) { recs.resize(hn[2]); CK(cudaMemcpy(recs.data(), d_recs, hn[2] * sizeof(Rec), cudaMemcpyDeviceToHost)); }
    CK(cudaMemcpy(ctr, d_ctr, C_NC * 8, cudaMemcpyDeviceToHost)); ctr[C_PAIRS] = np;
    if (d_alist) { cudaFree(d_alist); cudaFree(d_cnt); cudaFree(d_req); cudaFree(d_off); }
#else
    std::vector<P2> pairs;
    if (use_index) PI.pairs(alist, L.tabs.data(), req, pairs);
    else for (u32 i = 0; i < nA; i++) {                 // stage 1 (CPU)
      u32 a = alist[i]; const u64* A = &L.tabs[(size_t)a * Wl]; const u64* R = &req[(size_t)i * Wl];
      std::vector<P2> loc;
      #pragma omp parallel
      { std::vector<P2> mine;
        #pragma omp for schedule(static) nowait
        for (long long b = 0; b < (long long)L.k; b++) { const u64* B = &L.tabs[(size_t)b * Wl]; u64 bad = 0;
          for (int w = 0; w < Wl; w++) bad |= (B[w] & ~A[w]) | ((B[w] & R[w]) ^ R[w]); if (!bad) mine.push_back({a, (u32)b}); }
        #pragma omp critical
        loc.insert(loc.end(), mine.begin(), mine.end()); }
      pairs.insert(pairs.end(), loc.begin(), loc.end());
    }
    ctr[C_PAIRS] = pairs.size();
    std::vector<P2> rem; u32 nrec = 0; if (write) recs.resize(pairs.size());
    #pragma omp parallel
    { std::vector<P2> mine;
      #pragma omp for schedule(dynamic, 256) nowait
      for (long long i = 0; i < (long long)pairs.size(); i++) if (!process_pair(hc, pairs[i], ctr, recs.data(), &nrec, write)) mine.push_back(pairs[i]);
      #pragma omp critical
      rem.insert(rem.end(), mine.begin(), mine.end()); }
    if (write) recs.resize(nrec);
    #pragma omp parallel
    { std::vector<P2> mine;
      #pragma omp for schedule(dynamic, 256) nowait
      for (long long i = 0; i < (long long)rem.size(); i++) {
        u64 F[MAXFW]; makeF(&L.tabs[(size_t)rem[i].a * Wl], &L.tabs[(size_t)rem[i].b * Wl], m, F); bool hit = false;
        for (auto& c : cache) if (cert_applies(c, F, fw)) { hit = true; break; }
        if (hit) addc(ctr + C_CERT_GPU, 1); else mine.push_back(rem[i]); }
      #pragma omp critical
      rem2h.insert(rem2h.end(), mine.begin(), mine.end()); }
#endif
    double t_dev = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double tc_cert = 0, tc_pool = 0, tc_lp = 0; auto t6 = std::chrono::steady_clock::now();
    // stage 6 on host threads: group by A, per-A local certificate cache + batch-start global cache
    std::sort(rem2h.begin(), rem2h.end(), [](const P2& x, const P2& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; });
    std::vector<std::pair<size_t, size_t>> groups;
    for (size_t i = 0; i < rem2h.size();) { size_t j = i; while (j < rem2h.size() && rem2h[j].a == rem2h[i].a) j++; groups.push_back({i, j}); i = j; }
    std::vector<Cert> newcerts; std::vector<P2> hardv;
    #pragma omp parallel
    { std::vector<Cert> mycerts; std::vector<P2> myhard; std::vector<Rec> myrecs; double my_cert = 0, my_pool = 0, my_lp = 0;
      #pragma omp for schedule(dynamic, 1) nowait
      for (long long g = 0; g < (long long)groups.size(); g++) {
        std::vector<Cert> local;
        std::vector<std::array<i64, MAXV>> pool;   // m-variable parts of realizations of x*A + B' found for this A (each realizes A)
        for (size_t i = groups[g].first; i < groups[g].second; i++) {
          P2 pr = rem2h[i]; u64 F[MAXFW]; makeF(&L.tabs[(size_t)pr.a * Wl], &L.tabs[(size_t)pr.b * Wl], m, F);
          auto q0 = std::chrono::steady_clock::now();
          bool hit = false; for (auto& c : local) if (cert_applies(c, F, fw)) { hit = true; break; }
          auto q1 = std::chrono::steady_clock::now(); my_cert += std::chrono::duration<double>(q1 - q0).count();
          if (hit) { addc(ctr + C_CERT_CPU, 1); continue; }
          struct PT { double& acc; std::chrono::steady_clock::time_point t; ~PT() { acc += std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); } };
          {  PT pt{my_pool, std::chrono::steady_clock::now()};  // Theorem 1 with a pooled direction: W realizes A and B with T_A < T_B  =>  [2W, 2 moB - 2 mzA - 1] realizes F
            const u64* Ab = &L.tabs[(size_t)pr.a * Wl]; const u64* Bb = &L.tabs[(size_t)pr.b * Wl]; int ph = -1; i64 W[MAXV], T = 0;
            for (int j = 0; j < (int)pool.size() && ph < 0; j++) {
              i64 mzA, moA, mzB, moB; mzmo(pool[j].data(), m, Ab, mzA, moA); mzmo(pool[j].data(), m, Bb, mzB, moB);
              if (mzA < moA && mzB < moB && mzA < moB) {
                for (int k2 = 0; k2 < MAXV; k2++) W[k2] = k2 < m ? 2 * pool[j][k2] : 0;
                W[m] = 2 * moB - 2 * mzA - 1; T = 2 * moB; ph = j; }
            }
            if (ph >= 0) {
              normalise(W, nv, T);
              if (!verify_real(F, nv, W, T)) { addc(ctr + C_VFAIL, 1); continue; }
              addc(ctr + C_RCACHE, 1); u64 lab, all, sd; count_F(F, nv, lab, all, sd);
              addc(ctr + C_CANON, 1); addc(ctr + C_LAB, lab); addc(ctr + C_ALL, all); if (sd) addc(ctr + C_SD, sd);
              if (write) { Rec r; r.a = pr.a; r.b = pr.b; r.T = T; for (int k2 = 0; k2 < MAXV; k2++) r.w[k2] = W[k2]; myrecs.push_back(r); }
              if (ph > 0) std::swap(pool[ph], pool[0]);
              continue;
            }
          }
          LPOut o; auto l0 = std::chrono::steady_clock::now(); int st = reglp ? dual_simplex_lp(F, nv, o, 1) : 0; if (st != 1) st = dual_simplex_lp(F, nv, o);
          my_lp += std::chrono::duration<double>(std::chrono::steady_clock::now() - l0).count();
          if (st == 1 && rcap > 0) { std::array<i64, MAXV> e{}; for (int k2 = 0; k2 < m; k2++) e[k2] = o.w[k2]; pool.insert(pool.begin(), e); if ((int)pool.size() > rcap) pool.pop_back(); }
          if (st == 1 && getenv("TL_DUMPLP")) {
            #pragma omp critical(dumplp)
            { static FILE* dl = fopen(getenv("TL_DUMPLP"), "ab"); u32 ab[2] = {pr.a, pr.b}; fwrite(ab, 4, 2, dl); fflush(dl); }
          }
          if (st == 1) {
            addc(ctr + C_LPYES, 1); u64 lab, all, sd; count_F(F, nv, lab, all, sd);
            addc(ctr + C_CANON, 1); addc(ctr + C_LAB, lab); addc(ctr + C_ALL, all); if (sd) addc(ctr + C_SD, sd);
            if (write) { Rec r; r.a = pr.a; r.b = pr.b; r.T = o.T; for (int k2 = 0; k2 < MAXV; k2++) r.w[k2] = k2 < nv ? o.w[k2] : 0; myrecs.push_back(r); }
          } else if (st == 2) {
            addc(ctr + C_LPNO, 1); local.push_back(o.cert); if ((int)local.size() > local_cap) local.erase(local.begin()); mycerts.push_back(o.cert);
          } else { addc(ctr + C_HARD, 1); myhard.push_back(pr); }
        }
      }
      #pragma omp critical
      { tc_cert += my_cert; tc_pool += my_pool; tc_lp += my_lp; newcerts.insert(newcerts.end(), mycerts.begin(), mycerts.end()); hardv.insert(hardv.end(), myhard.begin(), myhard.end()); recs.insert(recs.end(), myrecs.begin(), myrecs.end()); }
    }
    for (auto& c : newcerts) { if ((int)cache.size() < cache_cap) cache.push_back(c); else { cache[cache_head] = c; cache_head = (cache_head + 1) % cache_cap; } }
    for (auto& h : hardv) fprintf(hard, "%u\t%u\n", h.a, h.b);
    fflush(hard);
    if (write && !recs.empty()) {
      char fn[512]; snprintf(fn, sizeof fn, "%s/records_%09u.bin", outdir.c_str(), bt.first);
      std::string tmp = std::string(fn) + ".tmp";
      FILE* rf = fopen(tmp.c_str(), "wb");
      if (!rf) { fprintf(stderr, "cannot create %s: %s\n", tmp.c_str(), strerror(errno)); return 2; }
      size_t wr = fwrite(recs.data(), sizeof(Rec), recs.size(), rf);
      if (wr != recs.size() || fflush(rf) || fclose(rf)) { fprintf(stderr, "write to %s failed after %zu of %zu records: %s (disk full or over quota?)\n", tmp.c_str(), wr, recs.size(), strerror(errno)); return 2; }
      if (rename(tmp.c_str(), fn)) { fprintf(stderr, "rename %s failed: %s\n", fn, strerror(errno)); return 2; }
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(prog, "%u\t%u", bt.first, bt.second); for (int c = 0; c < C_NC; c++) fprintf(prog, "\t%llu", (unsigned long long)ctr[c]); fprintf(prog, "\t%.2f\n", secs); fflush(prog);
    for (int c = 0; c < C_NC; c++) tot[c] += ctr[c];
    printf("batch A[%u,%u): pairs %llu  s2 %llu s3 %llu s3b %llu s4 %llu  cert %llu+%llu  lp %llu/%llu  pool %llu  hard %llu  vfail %llu  canon %llu  %.1fs [stages 1-5 %.1fs | stage 6 %.1fs wall; thread-s: cert %.0f pool %.0f lp %.0f]\n",
           bt.first, bt.second, (unsigned long long)ctr[C_PAIRS], (unsigned long long)ctr[C_S2], (unsigned long long)ctr[C_S3], (unsigned long long)ctr[C_S3B],
           (unsigned long long)ctr[C_S4], (unsigned long long)ctr[C_CERT_GPU], (unsigned long long)ctr[C_CERT_CPU], (unsigned long long)ctr[C_LPYES],
           (unsigned long long)ctr[C_LPNO], (unsigned long long)ctr[C_RCACHE], (unsigned long long)ctr[C_HARD], (unsigned long long)ctr[C_VFAIL], (unsigned long long)ctr[C_CANON], secs, t_dev, std::chrono::duration<double>(std::chrono::steady_clock::now() - t6).count(), tc_cert, tc_pool, tc_lp);
    fflush(stdout);
  }
  fclose(prog); fclose(hard);
  // totals over all progress lines (this session and earlier ones)
  u64 all_tot[C_NC] = {0}; size_t nlines = 0;
  { std::ifstream in(progp); std::string line;
    while (std::getline(in, line)) { if (line.empty() || line[0] == '#') continue; std::istringstream ss(line); u64 x; ss >> x >> x; for (int c = 0; c < C_NC; c++) { ss >> x; all_tot[c] += x; } nlines++; } }
  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  printf("\n=== totals for level %d -> %d over %zu batches of %zu (%.0f s this session)\n", m, nv, nlines, batches.size(), el);
  for (int c = 0; c < C_NC; c++) printf("  %-13s %llu\n", CNAMES[c], (unsigned long long)all_tot[c]);
  static const char* A609[] = {"2", "4", "14", "104", "1882", "94572", "15028134", "8378070864", "17561539552946", "144130531453121108"};
  if (sample_blocks > 0) {   // estimates for the whole level from the random blocks (iid batches)
    std::vector<std::vector<double>> v(C_NC + 1); std::ifstream in(progp); std::string line;
    std::set<u32> want; for (auto& b : batches) want.insert(b.first);
    while (std::getline(in, line)) { if (line.empty() || line[0] == '#') continue; std::istringstream ss(line); double x, a; ss >> a >> x;
      if (!want.count((u32)a)) continue;
      for (int c = 0; c < C_NC; c++) { ss >> x; v[c].push_back(x); } ss >> x; v[C_NC].push_back(x); }
    size_t nb = v[0].size(); double scale = (double)nblocks_all;
    printf("\n=== estimates for all of level %d -> %d from %zu random blocks of %u A's (of %llu blocks); 95%% intervals\n", m, nv, nb, block, (unsigned long long)nblocks_all);
    auto est = [&](const char* name, int c) { double s1 = 0, s2 = 0; for (double x : v[c]) { s1 += x; s2 += x * x; }
      double mu = s1 / nb, var = nb > 1 ? (s2 - nb * mu * mu) / (nb - 1) : 0, se = std::sqrt(std::max(0.0, var) / nb) * std::sqrt(1.0 - (double)nb / scale);
      printf("  %-20s %.4e  +- %.2e   (%.2f%%)\n", name, scale * mu, 1.96 * scale * se, mu > 0 ? 100.0 * 1.96 * se / mu : 0.0); };
    est("candidate pairs", C_PAIRS); est("canonical (count)", C_CANON); est("labelled positive", C_LAB); est("A000609 (all)", C_ALL);
    est("self-dual", C_SD); est("LPs: yes", C_LPYES); est("LPs: no", C_LPNO); est("seconds (this host)", C_NC);
    printf("  self-dual estimate should be consistent with A000609(%d) = %s\n", nv - 1, A609[nv - 1]);
  } else if (nlines == batches.size()) {
    char buf[32];
    snprintf(buf, sizeof buf, "%llu", (unsigned long long)all_tot[C_ALL]);
    if (nv <= 9) printf("  A000609(%d) check:   %s vs %s  %s\n", nv, buf, A609[nv], strcmp(buf, A609[nv]) ? "MISMATCH" : "MATCH");
    else printf("  A000609(%d) = %s  (new value)\n", nv, buf);
    snprintf(buf, sizeof buf, "%llu", (unsigned long long)all_tot[C_SD]);
    printf("  self-dual check:     %s vs A000609(%d) = %s  %s\n", buf, nv - 1, A609[nv - 1], strcmp(buf, A609[nv - 1]) ? "MISMATCH" : "MATCH");
    if (all_tot[C_HARD]) printf("  NOTE: %llu hard pairs in hard_pairs.tsv must be resolved (resolve_hard.py) before the counts are final\n", (unsigned long long)all_tot[C_HARD]);
    if (all_tot[C_VFAIL]) printf("  NOTE: %llu heuristic accepts failed verification and were sent on; this indicates a bug\n", (unsigned long long)all_tot[C_VFAIL]);
  } else printf("  (partial: %zu of %zu batches done; rerun the same command to continue)\n", nlines, batches.size());
  return 0;
}
