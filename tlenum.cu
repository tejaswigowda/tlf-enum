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
#include <atomic>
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
#endif
// PSORT: portable parallel sort for host code in both builds (chunks sorted on all threads, then merged in parallel
// rounds). The level-9 index sort is 1e9 rows; std::sort on one thread took 5-10 minutes per session.
#include <iterator>
template <class It, class Cmp> static void psort_impl(It first, It last, Cmp cmp) {
  typedef typename std::iterator_traits<It>::value_type V;
  size_t n = last - first; int T = 1;
#ifdef _OPENMP
  T = omp_get_max_threads();
#endif
  if (n < (1u << 16) || T < 2) { std::sort(first, last, cmp); return; }
  int P = 1; while (P * 2 <= T) P *= 2;                     // power-of-two number of chunks
  std::vector<size_t> b(P + 1); for (int i = 0; i <= P; i++) b[i] = n * i / P;
  #pragma omp parallel for schedule(dynamic, 1)
  for (int i = 0; i < P; i++) std::sort(first + b[i], first + b[i + 1], cmp);
  std::vector<V> tmp(n); bool in_src = true;
  for (int w = 1; w < P; w *= 2) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int i = 0; i < P; i += 2 * w) {
      size_t lo = b[i], mid = b[std::min(P, i + w)], hi = b[std::min(P, i + 2 * w)];
      if (in_src) std::merge(first + lo, first + mid, first + mid, first + hi, tmp.begin() + lo, cmp);
      else std::merge(tmp.begin() + lo, tmp.begin() + mid, tmp.begin() + mid, tmp.begin() + hi, first + lo, cmp);
    }
    in_src = !in_src;
  }
  if (!in_src) std::copy(tmp.begin(), tmp.end(), first);
}
#define PSORT psort_impl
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

// Arr<T>: an array backed either by its own vector or by a read-only mmap of a snapshot file
// (several processes mapping the same snapshot share one copy in memory).
template <class T> struct Arr {
  std::vector<T> v; T* p = nullptr; size_t n = 0;
  void resize(size_t m) { v.resize(m); p = v.data(); n = m; }
  void assign(size_t m, T x) { v.assign(m, x); p = v.data(); n = m; }
  void map(T* q, size_t m) { std::vector<T>().swap(v); p = q; n = m; }
  T* data() { return p; } const T* data() const { return p; }
  size_t size() const { return n; }
  T& operator[](size_t i) { return p[i]; } const T& operator[](size_t i) const { return p[i]; }
  T* begin() { return p; } T* end() { return p + n; }
};
struct Level { int m = 0, Wl = 0; u32 k = 0; Arr<u64> tabs; Arr<i64> wts, T, mzs, mos; };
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
  int Wl = 0; u32 k = 0, N = 0, leaf = 32; Arr<u32> perm, id; Arr<u64> P;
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



  // ---- pruned search v2: certificate store per A, lock-free; boxes kept as permuted bit masks, listed by their last bit
  struct CBox { u64 m1[8], m0[8]; u32 last; int next; };       // must-be-1 / must-be-0 masks over permuted bits (Wl <= 8)
  struct CStore {
    std::vector<CBox> box; std::atomic<int> n{0}; std::vector<std::atomic<int>> head;  // head[p]: boxes whose last bit is p
    std::vector<std::atomic<unsigned char>> rdy;   // a slot is read only after its box is fully written (rdy = 1, release)
    CStore(size_t cap, u32 N) : box(cap), head(N + 1), rdy(cap) { for (auto& h : head) h.store(-1); for (auto& r : rdy) r.store(0); }
    bool ready(int i) const { return rdy[i].load(std::memory_order_acquire) != 0; }
    bool add(const CBox& b0) {
      int i = n.fetch_add(1); if (i >= (int)box.size()) { n.fetch_sub(1); return false; }
      box[i] = b0; rdy[i].store(1, std::memory_order_release); int h = head[b0.last].load(std::memory_order_relaxed);
      do { box[i].next = h; } while (!head[b0.last].compare_exchange_weak(h, i, std::memory_order_release, std::memory_order_relaxed));
      return true; }
  };
  struct Prefix { u64 p1[8], p0[8]; };                            // bits fixed on the path: set to 1 / set to 0
  static bool sat(const CBox& b, const Prefix& x, int W) { for (int w = 0; w < W; w++) if ((b.m1[w] & ~x.p1[w]) | (b.m0[w] & ~x.p0[w])) return false; return true; }
  static bool conflict(const CBox& b, const Prefix& x, int W) { for (int w = 0; w < W; w++) if ((b.m1[w] & x.p0[w]) | (b.m0[w] & x.p1[w])) return true; return false; }
  struct PSt { std::atomic<u64> nodes{0}, rows{0}, cut{0}, leafrej{0}; };
  // boxes newly satisfied when bit j-1 has just been fixed: only those whose last bit is j-1
  bool covered_at(const CStore& cs, u32 jm1, const Prefix& x) const {
    for (int i = cs.head[jm1].load(std::memory_order_acquire); i >= 0; i = cs.box[i].next) if (sat(cs.box[i], x, Wl)) return true;
    return false; }
  bool covered_any(const CStore& cs, int from, const Prefix& x) const {   // boxes added since index `from`, any last bit
    int n = std::min<int>(cs.n.load(std::memory_order_acquire), (int)cs.box.size());
    for (int i = from; i < n; i++) if (cs.ready(i) && sat(cs.box[i], x, Wl)) return true;
    return false; }
  template <class Decide>
  void dfs2(u32 lo, u32 hi, u32 j, const u64* A, const u64* R, CStore& cs, Prefix x, PSt& st, Decide& decide, int task_depth) const {
    st.nodes.fetch_add(1, std::memory_order_relaxed);
    if (j > 0 && covered_at(cs, j - 1, x)) { st.cut.fetch_add(1, std::memory_order_relaxed); return; }
    if (hi - lo <= leaf || j == N) {
      int n0 = std::min<int>(cs.n.load(std::memory_order_acquire), (int)cs.box.size());
      std::vector<int> alive; for (int i = 0; i < n0; i++) if (cs.ready(i) && !conflict(cs.box[i], x, Wl)) alive.push_back(i);
      for (u32 r = lo; r < hi; r++) { const u64* B = &P[(size_t)id[r] * Wl]; u64 bad = 0;
        for (int w = 0; w < Wl; w++) bad |= (B[w] & ~A[w]) | (R[w] & ~B[w]);
        if (bad) continue;
        st.rows.fetch_add(1, std::memory_order_relaxed);
        bool rej = false;
        for (int i : alive) { const CBox& b = cs.box[i]; u64 m = 0; for (int w = 0; w < Wl; w++) m |= (b.m1[w] & ~B[w]) | (b.m0[w] & B[w]); if (!m) { rej = true; break; } }
        if (!rej) { int n1 = std::min<int>(cs.n.load(std::memory_order_acquire), (int)cs.box.size());   // boxes learned meanwhile
          for (int i = n0; i < n1 && !rej; i++) { if (!cs.ready(i)) continue; const CBox& b = cs.box[i]; u64 m = 0; for (int w = 0; w < Wl; w++) m |= (b.m1[w] & ~B[w]) | (b.m0[w] & B[w]); rej = !m; } }
        if (rej) { st.leafrej.fetch_add(1, std::memory_order_relaxed); continue; }
        decide(id[r]);
      }
      return;
    }
    u32 xm = lo, y = hi;
    while (xm < y) { u32 mid = xm + (y - xm) / 2; if (pbit(&P[(size_t)id[mid] * Wl], j)) y = mid; else xm = mid + 1; }
    for (int v = 0; v < 2; v++) {
      u32 l2 = v ? xm : lo, h2 = v ? hi : xm; if (l2 >= h2) continue;
      if (pbit(R, j) && !v) continue; if (!pbit(A, j) && v) continue;
      Prefix c = x; u64 bit = 1ULL << (63 - (j & 63)); if (v) c.p1[j >> 6] |= bit; else c.p0[j >> 6] |= bit;
      if (task_depth > 0 && h2 - l2 > (u32)task_depth) {   // task_depth = split threshold in rows: big branches become tasks
        #pragma omp task firstprivate(l2, h2, c) shared(cs, st, decide)
        dfs2(l2, h2, j + 1, A, R, cs, c, st, decide, task_depth);
      } else {
        int before = cs.n.load(std::memory_order_acquire);
        dfs2(l2, h2, j + 1, A, R, cs, c, st, decide, (task_depth > 0 && h2 - l2 > (u32)task_depth) ? task_depth : 0);
        if (cs.n.load(std::memory_order_acquire) > before && covered_any(cs, before, x)) { st.cut.fetch_add(1, std::memory_order_relaxed); return; }
      }
    }
    // no taskwait here: the caller wraps the whole search in one taskgroup (nested waits stacked deep recursions and overflowed)
  }
  // ---- pruned search (--prune): certificates as conditions on B cut whole branches; survivors are decided at once by
  // `decide`, which may return a new certificate that then prunes the rest of this A's search.
  struct PBox { std::vector<std::pair<u32, uint8_t>> req; };      // (permuted bit, required value), sorted by bit
  struct PruneSt { u64 nodes = 0, rows = 0, cut = 0, leafrej = 0; };
  template <class Decide>
  void dfs_live(u32 lo, u32 hi, u32 j, const u64* A, const u64* R, std::vector<PBox>& bx, std::vector<u32>& ptr,
                std::vector<u32> live, size_t known, std::vector<uint8_t>& path, PruneSt& st, Decide& decide) const {
    st.nodes++;
    // boxes learned since this branch was entered: check them against the bits fixed on the path so far
    if (ptr.size() < bx.size()) ptr.resize(bx.size(), 0);
    for (size_t b = known; b < bx.size(); b++) { u32 q = 0; bool ok = true;
      while (q < bx[b].req.size() && bx[b].req[q].first < j) { if (path[bx[b].req[q].first] != bx[b].req[q].second) { ok = false; break; } q++; }
      if (ok) { ptr[b] = q; live.push_back((u32)b); } }
    for (u32 b : live) if (ptr[b] == bx[b].req.size()) { st.cut++; return; }   // every B below is covered by a certificate
    if (hi - lo <= leaf || j == N) {
      for (u32 r = lo; r < hi; r++) { const u64* B = &P[(size_t)id[r] * Wl]; u64 bad = 0;
        for (int w = 0; w < Wl; w++) bad |= (B[w] & ~A[w]) | (R[w] & ~B[w]);
        if (bad) continue;
        st.rows++;
        bool rej = false;   // only certificates still alive on this branch, from their next unmet condition
        for (u32 b : live) { bool ok = true; for (u32 q = ptr[b]; q < bx[b].req.size(); q++) if (pbit(B, bx[b].req[q].first) != bx[b].req[q].second) { ok = false; break; } if (ok) { rej = true; break; } }
        if (!rej) for (size_t b = known; b < bx.size(); b++) { bool ok = true; for (auto& rq : bx[b].req) if (pbit(B, rq.first) != rq.second) { ok = false; break; } if (ok) { rej = true; break; } }
        if (rej) { st.leafrej++; continue; }
        decide(id[r]);                                      // may append to bx (checked above via `known`)
      }
      return;
    }
    u32 x = lo, y = hi;
    while (x < y) { u32 mid = x + (y - x) / 2; if (pbit(&P[(size_t)id[mid] * Wl], j)) y = mid; else x = mid + 1; }
    for (int v = 0; v < 2; v++) {
      u32 l2 = v ? x : lo, h2 = v ? hi : x; if (l2 >= h2) continue;
      if (pbit(R, j) && !v) continue; if (!pbit(A, j) && v) continue;
      std::vector<u32> nl; std::vector<std::pair<u32, u32>> saved; nl.reserve(live.size());
      for (u32 b : live) { u32 q = ptr[b];
        if (q < bx[b].req.size() && bx[b].req[q].first == j) { if (bx[b].req[q].second != v) continue; saved.push_back({b, q}); ptr[b] = q + 1; }
        nl.push_back(b); }
      path[j] = (uint8_t)v;
      size_t nb0 = bx.size();
      dfs_live(l2, h2, j + 1, A, R, bx, ptr, nl, bx.size(), path, st, decide);
      for (auto& sv : saved) ptr[sv.first] = sv.second;
      // certificates learned inside that branch also apply to the sibling: check them against this node's path
      if (bx.size() > nb0) {
        if (ptr.size() < bx.size()) ptr.resize(bx.size(), 0);
        for (size_t b = nb0; b < bx.size(); b++) { u32 q = 0; bool ok = true;
          while (q < bx[b].req.size() && bx[b].req[q].first < j) { if (path[bx[b].req[q].first] != bx[b].req[q].second) { ok = false; break; } q++; }
          if (ok) { ptr[b] = q; live.push_back((u32)b); } }
        for (u32 b : live) if (ptr[b] == bx[b].req.size()) { st.cut++; return; }
      }
    }
  }
  // ---- pruning simulator (P4c measurement): DFS that cuts a branch once some certificate's B-condition is met
  struct Box { std::vector<std::pair<u32, uint8_t>> req; };   // (permuted bit position, required value), sorted by position
  struct PStat { u64 nodes = 0, rows = 0, emitted = 0, pruned_rows = 0, cuts = 0; double cut_depth = 0; };
  void dfs_prune(u32 lo, u32 hi, u32 j, const u64* A, const u64* R, const std::vector<Box>& bx, std::vector<u32>& ptr,
                 std::vector<u32>& live, PStat& st) const {
    st.nodes++;
    // advance boxes whose next requirement is at a position < j (decided on the path) -- handled by caller; here check satisfied
    for (u32 b : live) if (ptr[b] == bx[b].req.size()) { st.cuts++; st.cut_depth += j; st.pruned_rows += hi - lo; return; }
    if (hi - lo <= leaf || j == N) {
      for (u32 r = lo; r < hi; r++) { const u64* B = &P[(size_t)id[r] * Wl]; u64 bad = 0;
        for (int w = 0; w < Wl; w++) bad |= (B[w] & ~A[w]) | (R[w] & ~B[w]);
        if (bad) continue; st.rows++;
        bool rej = false;   // remaining boxes checked bit by bit on the full B
        for (u32 b : live) { bool ok = true; for (u32 q = ptr[b]; q < bx[b].req.size() && ok; q++) ok = (pbit(B, bx[b].req[q].first) == bx[b].req[q].second); if (ok) { rej = true; break; } }
        if (rej) st.pruned_rows++; else st.emitted++;
      }
      return;
    }
    u32 x = lo, y = hi;
    while (x < y) { u32 mid = x + (y - x) / 2; if (pbit(&P[(size_t)id[mid] * Wl], j)) y = mid; else x = mid + 1; }
    for (int v = 0; v < 2; v++) {
      u32 l2 = v ? x : lo, h2 = v ? hi : x; if (l2 >= h2) continue;
      if (pbit(R, j) && !v) continue; if (!pbit(A, j) && v) continue;
      std::vector<u32> nl; std::vector<std::pair<u32, u32>> saved;
      for (u32 b : live) {
        u32 q = ptr[b];
        if (q < bx[b].req.size() && bx[b].req[q].first == j) { if (bx[b].req[q].second != v) continue; saved.push_back({b, q}); ptr[b] = q + 1; }
        nl.push_back(b);
      }
      dfs_prune(l2, h2, j + 1, A, R, bx, ptr, nl, st);
      for (auto& sv : saved) ptr[sv.first] = sv.second;
    }
  }
  // all candidate pairs for A's alist[0..nA), grouped by A in alist order
  void pairs(const std::vector<u32>& alist, const u64* tabs, const std::vector<u64>& req, std::vector<P2>& out) const {
    u32 nA = alist.size(); std::vector<std::vector<P2>> per(nA);
    #pragma omp parallel for schedule(dynamic, 16)
    for (long long i = 0; i < (long long)nA; i++) {
      u64 Ap[MAXFW], Rp[MAXFW]; permute(tabs + (size_t)alist[i] * Wl, Ap); permute(&req[(size_t)i * Wl], Rp);
      dfs(0, k, 0, Ap, Rp, alist[i], per[i]);
    }
    std::vector<size_t> off(nA + 1, 0); for (u32 i = 0; i < nA; i++) off[i + 1] = off[i] + per[i].size();
    out.resize(off[nA]);
    #pragma omp parallel for schedule(dynamic, 16)
    for (long long i = 0; i < (long long)nA; i++) { if (!per[i].empty()) memcpy(&out[off[i]], per[i].data(), per[i].size() * sizeof(P2)); std::vector<P2>().swap(per[i]); }
  }
};


// ---------------------------------------------------------------- level snapshot (level + re-solved weights + pair index)
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
static const size_t SNAP_ALIGN = 4096;
static size_t snap_round(size_t x) { return (x + SNAP_ALIGN - 1) / SNAP_ALIGN * SNAP_ALIGN; }
struct SnapHdr { char magic[8]; int32_t m, Wl; uint64_t k; uint32_t N, has_index; uint64_t off[11]; };
static void save_snapshot(const char* path, const Level& L, const PairIndex& PI, bool idx) {
  std::string tmp = std::string(path) + ".tmp"; FILE* f = fopen(tmp.c_str(), "wb"); if (!f) { perror(tmp.c_str()); exit(1); }
  SnapHdr h; memset(&h, 0, sizeof h); memcpy(h.magic, "TLSNAP1", 8); h.m = L.m; h.Wl = L.Wl; h.k = L.k; h.N = idx ? PI.N : 0; h.has_index = idx;
  const void* ptr[8] = {L.tabs.data(), L.wts.data(), L.T.data(), L.mzs.data(), L.mos.data(), idx ? PI.perm.data() : nullptr, idx ? PI.id.data() : nullptr, idx ? PI.P.data() : nullptr};
  size_t len[8] = {L.tabs.size() * 8, L.wts.size() * 8, L.T.size() * 8, L.mzs.size() * 8, L.mos.size() * 8, idx ? PI.perm.size() * 4 : 0, idx ? PI.id.size() * 4 : 0, idx ? PI.P.size() * 8 : 0};
  size_t at = SNAP_ALIGN; for (int i = 0; i < 8; i++) { h.off[i] = at; at = snap_round(at + len[i]); } h.off[8] = at;
  fwrite(&h, sizeof h, 1, f);
  for (int i = 0; i < 8; i++) { fseeko(f, (off_t)h.off[i], SEEK_SET); size_t done = 0; const char* c = (const char*)ptr[i];
    while (done < len[i]) { size_t chunk = std::min<size_t>(len[i] - done, 1ULL << 30); if (fwrite(c + done, 1, chunk, f) != chunk) { perror("snapshot write"); exit(1); } done += chunk; } }
  if (fflush(f) || fclose(f) || rename(tmp.c_str(), path)) { perror("snapshot"); exit(1); }
  printf("snapshot written: %s (%.1f GB)\n", path, h.off[8] / 1e9); fflush(stdout);
}
static bool load_snapshot(const char* path, Level& L, PairIndex& PI) {
  int fd = open(path, O_RDONLY); if (fd < 0) { perror(path); exit(1); }
  struct stat st; fstat(fd, &st);
  char* base = (char*)mmap(nullptr, st.st_size, PROT_READ, MAP_SHARED, fd, 0); if (base == MAP_FAILED) { perror("mmap"); exit(1); }
  close(fd);
  SnapHdr h; memcpy(&h, base, sizeof h); if (memcmp(h.magic, "TLSNAP1", 8)) { fprintf(stderr, "%s is not a tlenum snapshot\n", path); exit(1); }
  L.m = h.m; L.Wl = h.Wl; L.k = (u32)h.k;
  L.tabs.map((u64*)(base + h.off[0]), (size_t)L.k * L.Wl); L.wts.map((i64*)(base + h.off[1]), (size_t)L.k * L.m);
  L.T.map((i64*)(base + h.off[2]), L.k); L.mzs.map((i64*)(base + h.off[3]), L.k); L.mos.map((i64*)(base + h.off[4]), L.k);
  if (h.has_index) { PI.Wl = L.Wl; PI.k = L.k; PI.N = h.N; PI.perm.map((u32*)(base + h.off[5]), h.N); PI.id.map((u32*)(base + h.off[6]), L.k); PI.P.map((u64*)(base + h.off[7]), (size_t)L.k * L.Wl); }
  madvise(base, st.st_size, MADV_WILLNEED);
  { auto t0 = std::chrono::steady_clock::now(); volatile unsigned char sink = 0; size_t pg = 1 << 21, npg = (st.st_size + pg - 1) / pg;
    #pragma omp parallel for schedule(dynamic, 8) reduction(^:sink)
    for (long long i = 0; i < (long long)npg; i++) { unsigned char acc = 0; size_t end = std::min<size_t>((i + 1) * pg, st.st_size);
      for (size_t o = i * pg; o < end; o += 4096) acc ^= ((volatile unsigned char*)base)[o]; sink ^= acc; }
    printf("snapshot read into memory in %.0fs\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count()); (void)sink; }
  printf("snapshot mapped: %s: level m=%d, %u functions%s (%.1f GB, shared between processes)\n", path, L.m, L.k, h.has_index ? ", with pair index" : "", st.st_size / 1e9); fflush(stdout);
  return h.has_index;
}


// vectors that do not zero-fill on resize (the wave buffers are overwritten anyway; zeroing 1 GB per wave cost seconds)
template <class T> struct DefInit : std::allocator<T> {
  template <class U> struct rebind { using other = DefInit<U>; };
  DefInit() = default; template <class U> DefInit(const DefInit<U>&) {}
  template <class U> void construct(U* p) { ::new ((void*)p) U; }
  template <class U, class... A> void construct(U* p, A&&... a) { ::new ((void*)p) U(std::forward<A>(a)...); }
};
typedef std::vector<P2, DefInit<P2>> PV; typedef std::vector<u32, DefInit<u32>> UV; typedef std::vector<unsigned char, DefInit<unsigned char>> BV;
// parallel stable compaction of (live, gid) keeping entries where flag == want; sl/sg are reusable scratch buffers
static void compact_pairs(PV& live, UV& gid, const BV& flag, unsigned char want, PV& sl, UV& sg) {
  size_t n = live.size(); int T = 1;
#ifdef _OPENMP
  T = omp_get_max_threads();
#endif
  std::vector<size_t> cnt(T + 1, 0); size_t chunk = (n + T - 1) / std::max(T, 1);
  #pragma omp parallel num_threads(T)
  { int t = 0;
#ifdef _OPENMP
    t = omp_get_thread_num();
#endif
    size_t lo = std::min(n, (size_t)t * chunk), hi = std::min(n, lo + chunk), c = 0;
    for (size_t i = lo; i < hi; i++) c += (flag[i] == want);
    cnt[t + 1] = c; }
  for (int t = 0; t < T; t++) cnt[t + 1] += cnt[t];
  sl.resize(cnt[T]); sg.resize(cnt[T]);
  #pragma omp parallel num_threads(T)
  { int t = 0;
#ifdef _OPENMP
    t = omp_get_thread_num();
#endif
    size_t lo = std::min(n, (size_t)t * chunk), hi = std::min(n, lo + chunk), o = cnt[t];
    for (size_t i = lo; i < hi; i++) if (flag[i] == want) { sl[o] = live[i]; sg[o] = gid[i]; o++; } }
  live.swap(sl); gid.swap(sg);
}
static void pfill(BV& v, size_t n, unsigned char x) { v.resize(n);
  #pragma omp parallel for schedule(static)
  for (long long i = 0; i < (long long)n; i++) v[i] = x; }

// ---------------------------------------------------------------- driver
int main(int argc, char** argv) {
  std::string levelp, countsp, outdir = "run"; long long batch_pairs = 32LL << 20; u32 a0 = 0, a1 = 0xffffffffu;
  int cache_cap = 4096, write = 0, local_cap = 512, rcap = 0, use_index = 0, reglp = 1;
  std::vector<std::string> also_done; std::string parentp, recordsp, snapin, snapout; int cert_first = 0, waves = 0, prune = 0, abatch = 1024, cache_set = 0, shard_i = 0, shard_k = 1; double stop_after = 0; long long sample_blocks = 0; u32 block = 256; u64 seed = 1;
  for (int i = 1; i < argc; i++) {
    std::string s = argv[i];
    if (s == "--level") levelp = argv[++i]; else if (s == "--counts") countsp = argv[++i];
    else if (s == "--also-done") also_done.push_back(argv[++i]);
    else if (s == "--out") outdir = argv[++i]; else if (s == "--batch-pairs") batch_pairs = atoll(argv[++i]);
    else if (s == "--range") { a0 = (u32)atoll(argv[++i]); a1 = (u32)atoll(argv[++i]); }
    else if (s == "--cache") { cache_cap = std::max(1, atoi(argv[++i])); cache_set = 1; } else if (s == "--write") write = 1; else if (s == "--pool") rcap = atoi(argv[++i]); else if (s == "--index") use_index = 1; else if (s == "--no-reglp") reglp = 0;
    else if (s == "--cert-first") cert_first = 1; else if (s == "--abatch") abatch = atoi(argv[++i]); else if (s == "--waves") { waves = 1; cert_first = 1; } else if (s == "--prune") { prune = 1; cert_first = 1; }
    else if (s == "--snapshot") snapin = argv[++i]; else if (s == "--save-snapshot") snapout = argv[++i];
    else if (s == "--shard") { if (sscanf(argv[++i], "%d/%d", &shard_i, &shard_k) != 2 || shard_k < 1 || shard_i < 0 || shard_i >= shard_k) { fprintf(stderr, "--shard wants i/k, e.g. 0/4\n"); return 1; } }
    else if (s == "--stop-after") stop_after = atof(argv[++i]); else if (s == "--parent") parentp = argv[++i]; else if (s == "--records") recordsp = argv[++i];
    else if (s == "--sample-blocks") sample_blocks = atoll(argv[++i]); else if (s == "--block") block = (u32)atoi(argv[++i]); else if (s == "--seed") seed = strtoull(argv[++i], 0, 10);
    else { fprintf(stderr, "unknown argument %s\n", s.c_str()); return 1; }
  }
  if (levelp.empty() && snapin.empty() && (parentp.empty() || recordsp.empty())) { fprintf(stderr, "usage: %s (--level levelM.tlv | --parent levelP.tlv --records DIR|FILE) [--counts counts_M.bin] [--out DIR] [--range a0 a1]\n"
    "       [--batch-pairs N] [--cache C] [--write] [--index] [--sample-blocks NB [--block 256] [--seed S]]\n", argv[0]); return 1; }
  auto t_start = std::chrono::steady_clock::now();
  Level L; PairIndex PI; bool have_index = false;
  if (!snapin.empty()) { have_index = load_snapshot(snapin.c_str(), L, PI); levelp = snapin; }
  else { L = levelp.empty() ? load_level_records(parentp.c_str(), recordsp.c_str()) : load_level(levelp.c_str());
         if (levelp.empty()) levelp = recordsp + "@" + parentp; }
  if (!snapout.empty()) {   // snapshot only: build the index if asked, save, stop (no batches, no progress files)
    if (use_index && !have_index) { auto ti = std::chrono::steady_clock::now(); PI.build(L.tabs.data(), L.k, L.m, L.Wl); have_index = true;
      printf("pair index built in %.1fs (%.1f GB)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - ti).count(), PI.P.size() * 8.0 / 1e9); }
    save_snapshot(snapout.c_str(), L, PI, have_index); return 0;
  }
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
    while (b < a1 && (b == a || (counts.empty() ? (b - a) < (u32)abatch : tot + (long long)counts[b] <= batch_pairs))) { tot += counts.empty() ? 0 : counts[b]; b++; }
    batches.push_back({a, b}); a = b;
  }
  if (shard_k > 1) { std::vector<std::pair<u32, u32>> mine; for (size_t b = 0; b < batches.size(); b++) if ((int)(b % shard_k) == shard_i) mine.push_back(batches[b]); batches.swap(mine);
    printf("shard %d/%d: %zu batches\n", shard_i, shard_k, batches.size()); }
  std::set<u32> done; std::string progp = outdir + "/progress.tsv";
  char params[512]; snprintf(params, sizeof params, "#params level=%s k=%u range=%u,%u batch_pairs=%lld counts=%s pool=%d index=%d cf=%d waves=%d prune=%d abatch=%d shard=%d/%d sample=%s/%u/%llu", levelp.c_str(), L.k, a0, a1, batch_pairs, counts.empty() ? "no" : "yes", rcap, use_index, cert_first, waves, prune, abatch, shard_i, shard_k, sample_blocks > 0 ? "blocks" : "no", block, (unsigned long long)seed);
  { std::ifstream in(progp); std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("#params", 0) == 0) { if (line != params) { fprintf(stderr, "progress.tsv in %s was made with different settings:\n  %s\nnow:\n  %s\nuse the same settings or a new --out directory\n", outdir.c_str(), line.c_str(), params); return 1; } continue; }
      if (line.empty() || line[0] == '#') continue; done.insert((u32)std::stoul(line)); } }
  size_t own_done = done.size();
  for (auto& ap : also_done) { std::ifstream in2(ap); std::string l2; size_t n0 = done.size();
    while (std::getline(in2, l2)) { if (l2.empty() || l2[0] == '#') continue; done.insert((u32)std::stoul(l2)); }
    printf("also-done %s: %zu batches\n", ap.c_str(), done.size() - n0); }
  (void)own_done;
  FILE* prog = fopen(progp.c_str(), "a");
  if (ftell(prog) == 0) { fprintf(prog, "%s\n#a0\ta1", params); for (int c = 0; c < C_NC; c++) fprintf(prog, "\t%s", CNAMES[c]); fprintf(prog, "\tseconds\n"); }
  FILE* hard = fopen((outdir + "/hard_pairs.tsv").c_str(), "a");
  printf("level m=%d: %u functions, %d words/table; A range [%u,%u) in %zu batches (%zu already done)\n", m, L.k, Wl, a0, a1, batches.size(), done.size());
  fflush(stdout);
  PairCtx hc{L.tabs.data(), L.wts.data(), L.mzs.data(), L.mos.data(), m, Wl};
  std::vector<Cert> cache; size_t cache_head = 0;      // FIFO ring
#ifdef __CUDACC__
  u64 *d_tabs; i64 *d_wts, *d_mz, *d_mo; u64* d_ctr; Cert* d_cache;
  CK(cudaMalloc(&d_tabs, L.tabs.size() * 8));
  CK(cudaMemcpy(d_tabs, L.tabs.data(), L.tabs.size() * 8, cudaMemcpyHostToDevice));
  if (!waves) {   // the wave mode keeps weights on the host: only the truth tables go to the GPU (64 GB at level 9)
    CK(cudaMalloc(&d_wts, L.wts.size() * 8)); CK(cudaMalloc(&d_mz, L.k * 8)); CK(cudaMalloc(&d_mo, L.k * 8));
    CK(cudaMemcpy(d_wts, L.wts.data(), L.wts.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_mz, L.mzs.data(), L.k * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_mo, L.mos.data(), L.k * 8, cudaMemcpyHostToDevice));
  } else { d_wts = nullptr; d_mz = d_mo = nullptr; }
  CK(cudaMalloc(&d_ctr, C_NC * 8)); CK(cudaMalloc(&d_cache, sizeof(Cert) * cache_cap));
  PairCtx dc{d_tabs, d_wts, d_mz, d_mo, m, Wl};
  size_t cap = 0; P2 *d_pairs = nullptr, *d_rem = nullptr, *d_rem2 = nullptr; Rec* d_recs = nullptr; u32* d_n = nullptr;
  CK(cudaMalloc(&d_n, 4 * 4));
#endif
  if (waves && !cache_set) cache_cap = 64;   // per-A certificates do the work in wave mode; a small global cache is enough
  if (prune && !use_index) { fprintf(stderr, "--prune needs --index\n"); return 1; }
  if (prune && !cache_set) cache_cap = 64;
  if (waves && !use_index) { fprintf(stderr, "--waves needs --index (pairs are generated on the host)\n"); return 1; }
  if (use_index && !have_index) { auto ti = std::chrono::steady_clock::now(); PI.build(L.tabs.data(), L.k, m, Wl); have_index = true;
    printf("pair index built in %.1fs (%.1f GB)\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - ti).count(), PI.P.size() * 8.0 / 1e9); fflush(stdout); }
  u64 tot[C_NC] = {0}; double batch_secs = 0; int batches_run = 0;
  for (auto& bt : batches) {
    if (done.count(bt.first)) continue;
    if (stop_after > 0) {   // do not start a batch that would run past the booking
      double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count(), avg = batches_run ? batch_secs / batches_run : 0;
      if (el + 1.5 * avg > stop_after * 60) { printf("stopping cleanly: %.0f min elapsed, next batch would pass --stop-after %.0f\n", el / 60, stop_after); break; }
    }
    auto tb0 = std::chrono::steady_clock::now();
    auto t0 = std::chrono::steady_clock::now();
    u32 nA = bt.second - bt.first;
    std::vector<u32> alist(nA); for (u32 i = 0; i < nA; i++) alist[i] = bt.first + i;
    std::vector<u64> req((size_t)nA * Wl);
    for (u32 i = 0; i < nA; i++) req_mask(&L.tabs[(size_t)alist[i] * Wl], m, &req[(size_t)i * Wl], Wl);
    u64 ctr[C_NC] = {0}; std::vector<P2> rem2h; std::vector<Rec> recs;
#ifdef __CUDACC__
    u32 *d_alist = nullptr, *d_cnt = nullptr; u64 *d_req = nullptr, *d_off = nullptr; u64 np = 0; std::vector<P2> hpairs;
    if (use_index && !prune) { PI.pairs(alist, L.tabs.data(), req, hpairs); np = hpairs.size(); }
    if (waves || prune) { ctr[C_PAIRS] = np; rem2h.swap(hpairs); }
    else {
    if (!use_index) {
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
    }
#else
    std::vector<P2> pairs;
    if (prune) {}
    else if (use_index) PI.pairs(alist, L.tabs.data(), req, pairs);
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
    if (cert_first) { rem2h.swap(pairs); }   // every pair goes to the per-A loop: local certificates first, then stages 2-4
    else {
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
    }
#endif
    double t_dev = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double tc_cert = 0, tc_pool = 0, tc_lp = 0; auto t6 = std::chrono::steady_clock::now();
    // stage 6 on host threads: group by A, per-A local certificate cache + batch-start global cache
    { bool grouped = true;   // the index emits pairs grouped by A already; sorting 1e8 pairs serially cost ~10 s per batch
      #pragma omp parallel for reduction(&&:grouped)
      for (long long i2 = 1; i2 < (long long)rem2h.size(); i2++) grouped = grouped && rem2h[i2 - 1].a <= rem2h[i2].a;
      if (!grouped) PSORT(rem2h.begin(), rem2h.end(), [](const P2& x, const P2& y) { return x.a != y.a ? x.a < y.a : x.b < y.b; }); }
    std::vector<std::pair<size_t, size_t>> groups;
    for (size_t i = 0; i < rem2h.size();) { size_t j = i; while (j < rem2h.size() && rem2h[j].a == rem2h[i].a) j++; groups.push_back({i, j}); i = j; }
    std::vector<Cert> newcerts; std::vector<P2> hardv;
    if (prune) {
      // Pruned search v2: one task per A; the top levels of its search split into tasks sharing A's certificate store.
      // Certificates are conditions on B (permuted bit masks) and cut every branch they cover; survivors are decided at
      // once (stages 2-4, then exact LP) and a new certificate joins the store for all of A's branches.
      int half = 1 << m, T = 1;
#ifdef _OPENMP
      T = omp_get_max_threads();
#endif
      int TD = getenv("TL_SPLIT") ? atoi(getenv("TL_SPLIT")) : 4096;   // branches with more rows than this become parallel tasks
      std::vector<u32> inv(PI.N); for (u32 j2 = 0; j2 < PI.N; j2++) inv[PI.perm[j2]] = j2;
      auto tobox = [&](const Cert& c, const u64* At, PairIndex::CBox& b) -> bool {
        for (int p = 0; p < half; p++) { int q = half + p; int tb = (c.t[q >> 6] >> (q & 63)) & 1, zb = (c.z[q >> 6] >> (q & 63)) & 1, ab = (At[p >> 6] >> (p & 63)) & 1;
          if ((tb && !ab) || (zb && ab)) return false; }
        memset(b.m1, 0, sizeof b.m1); memset(b.m0, 0, sizeof b.m0); b.last = 0; b.next = -1;
        for (int p = 0; p < half; p++) { int tb = (c.t[p >> 6] >> (p & 63)) & 1, zb = (c.z[p >> 6] >> (p & 63)) & 1;
          if (!(tb || zb)) continue; u32 jj = inv[p]; u64 bit = 1ULL << (63 - (jj & 63));
          if (tb) b.m1[jj >> 6] |= bit; else b.m0[jj >> 6] |= bit; if (jj > b.last) b.last = jj; }
        return true; };
      std::vector<std::vector<Cert>> tcerts(T); std::vector<std::vector<P2>> thard(T); std::vector<std::vector<Rec>> trecs(T); std::vector<double> tlp(T, 0);
      PairIndex::PSt pst;
      #pragma omp parallel
      #pragma omp single
      for (long long i2 = 0; i2 < (long long)nA; i2++) {
        #pragma omp task firstprivate(i2)
        {
          u32 a = alist[i2]; const u64* At = &L.tabs[(size_t)a * Wl]; const u64* Rr = &req[(size_t)i2 * Wl];
          PairIndex::CStore cs(8192, PI.N);
          for (auto& c : cache) { PairIndex::CBox b; if (tobox(c, At, b)) cs.add(b); }
          u64 Ap[MAXFW], Rp[MAXFW]; PI.permute(At, Ap); PI.permute(Rr, Rp);
          PairIndex::Prefix x; memset(&x, 0, sizeof x);
          auto decide = [&](u32 b) {
            int t = 0;
#ifdef _OPENMP
            t = omp_get_thread_num();
#endif
            P2 pr{a, b}; u64 F[MAXFW]; makeF(At, &L.tabs[(size_t)b * Wl], m, F);
            Rec r1[1]; u32 n1 = 0;
            if (process_pair(hc, pr, ctr, r1, &n1, write)) { if (write && n1) trecs[t].push_back(r1[0]); return; }
            LPOut o; auto l0 = std::chrono::steady_clock::now(); int stt = reglp ? dual_simplex_lp(F, nv, o, 1) : 0; if (stt != 1) stt = dual_simplex_lp(F, nv, o);
            tlp[t] += std::chrono::duration<double>(std::chrono::steady_clock::now() - l0).count();
            if (stt == 1) {
              addc(ctr + C_LPYES, 1); u64 lab, all, sd; count_F(F, nv, lab, all, sd);
              addc(ctr + C_CANON, 1); addc(ctr + C_LAB, lab); addc(ctr + C_ALL, all); if (sd) addc(ctr + C_SD, sd);
              if (write) { Rec r; r.a = pr.a; r.b = pr.b; r.T = o.T; for (int k2 = 0; k2 < MAXV; k2++) r.w[k2] = k2 < nv ? o.w[k2] : 0; trecs[t].push_back(r); }
            } else if (stt == 2) {
              addc(ctr + C_LPNO, 1); tcerts[t].push_back(o.cert);
              PairIndex::CBox b2; if (tobox(o.cert, At, b2)) cs.add(b2);
            } else { addc(ctr + C_HARD, 1); thard[t].push_back(pr); }
          };
          #pragma omp taskgroup
          { PI.dfs2(0, PI.k, 0, Ap, Rp, cs, x, pst, decide, TD); }   // waits for every task spawned inside A's search
        }
      }
      for (int t = 0; t < T; t++) { tc_lp += tlp[t]; newcerts.insert(newcerts.end(), tcerts[t].begin(), tcerts[t].end()); hardv.insert(hardv.end(), thard[t].begin(), thard[t].end()); recs.insert(recs.end(), trecs[t].begin(), trecs[t].end()); }
      ctr[C_PAIRS] = pst.rows.load(); ctr[C_CERT_CPU] += pst.leafrej.load(); ctr[C_CERT_GPU] += pst.cut.load();   // --prune: pairs reaching a leaf; cert_gpu = branch cuts
      if (getenv("TL_WAVESTATS")) printf("  prune: %llu trie nodes, %llu branch cuts, %llu pairs reached leaves, %llu rejected there\n",
        (unsigned long long)pst.nodes.load(), (unsigned long long)pst.cut.load(), (unsigned long long)pst.rows.load(), (unsigned long long)pst.leafrej.load());
    } else if (waves) {
      // Wave mode: bulk certificate filtering (GPU in the CUDA build), then the exact host path on a few survivors per A,
      // learning certificates as it goes; repeat until every pair is decided. Decisions stay exact; only their order changes.
      size_t G = groups.size(); std::vector<std::vector<Cert>> gc(G); std::vector<size_t> gpos(G);
      for (size_t g = 0; g < G; g++) gpos[g] = groups[g].first;
      PV live(rem2h.size()); UV gid(live.size()); PV sl; UV sg; BV keep, done2;
      #pragma omp parallel for schedule(dynamic, 1)
      for (long long g = 0; g < (long long)G; g++) for (size_t i2 = groups[g].first; i2 < groups[g].second; i2++) { live[i2] = rem2h[i2]; gid[i2] = (u32)g; }
      std::vector<P2>().swap(rem2h);
      std::vector<u32> nnew(G, 0); bool gchecked = cache.empty();   // certificates added per group since the last filter; global cache tested once
      double tw_f = 0, tw_c = 0, tw_h = 0; u64 tw_checks = 0; int nwaves = 0; double tw_setup = std::chrono::duration<double>(std::chrono::steady_clock::now() - t6).count();
      for (int wave = 0; !live.empty(); wave++) { nwaves++; auto w0 = std::chrono::steady_clock::now();
        // 1. filter every live pair against its group's certificates and the global cache
        // only certificates the live pairs have not been tested against yet: each group's new ones, and the global cache once
        std::vector<u32> coff(G + 1, 0); for (size_t g = 0; g < G; g++) coff[g + 1] = coff[g] + std::min<u32>(nnew[g], (u32)gc[g].size());
        std::vector<Cert> flat(coff[G]);
        for (size_t g = 0; g < G; g++) { u32 nn = coff[g + 1] - coff[g]; std::copy(gc[g].end() - nn, gc[g].end(), flat.begin() + coff[g]); nnew[g] = 0; }
        u32 ngc = gchecked ? 0 : (u32)cache.size(); gchecked = true;
        pfill(keep, live.size(), 1);
        if (coff[G] > 0 || ngc > 0) {
#ifdef __CUDACC__
          P2* d_lp; u32 *d_gid, *d_coff; Cert *d_fl; unsigned char* d_keep;
          CK(cudaMalloc(&d_lp, live.size() * sizeof(P2))); CK(cudaMalloc(&d_gid, live.size() * 4)); CK(cudaMalloc(&d_coff, (G + 1) * 4));
          CK(cudaMalloc(&d_fl, std::max<size_t>(1, flat.size()) * sizeof(Cert))); CK(cudaMalloc(&d_keep, live.size()));
          CK(cudaMemcpy(d_lp, live.data(), live.size() * sizeof(P2), cudaMemcpyHostToDevice)); CK(cudaMemcpy(d_gid, gid.data(), live.size() * 4, cudaMemcpyHostToDevice));
          CK(cudaMemcpy(d_coff, coff.data(), (G + 1) * 4, cudaMemcpyHostToDevice));
          if (!flat.empty()) CK(cudaMemcpy(d_fl, flat.data(), flat.size() * sizeof(Cert), cudaMemcpyHostToDevice));
          if (ngc) CK(cudaMemcpy(d_cache, cache.data(), ngc * sizeof(Cert), cudaMemcpyHostToDevice));
          k_wave<<<(u32)((live.size() + 255) / 256), 256>>>(dc, d_lp, d_gid, (u32)live.size(), d_coff, d_fl, d_cache, ngc, d_keep);
          CK(cudaGetLastError()); CK(cudaMemcpy(keep.data(), d_keep, live.size(), cudaMemcpyDeviceToHost));
          cudaFree(d_lp); cudaFree(d_gid); cudaFree(d_coff); cudaFree(d_fl); cudaFree(d_keep);
#else
          #pragma omp parallel for schedule(dynamic, 4096)
          for (long long i2 = 0; i2 < (long long)live.size(); i2++) keep[i2] = (unsigned char)wave_keep(hc, live[i2], gid[i2], coff.data(), flat.data(), cache.data(), ngc);
#endif
        }
        auto w1 = std::chrono::steady_clock::now(); tw_f += std::chrono::duration<double>(w1 - w0).count(); tw_checks += live.size();
        { size_t before = live.size(); compact_pairs(live, gid, keep, 1, sl, sg); addc(ctr + C_CERT_GPU, before - live.size()); }
        if (live.empty()) break;
        // 2. host: the first Q live pairs of each group go through the exact path
        auto w2 = std::chrono::steady_clock::now(); tw_c += std::chrono::duration<double>(w2 - w1).count();
        size_t Q = std::min<size_t>((size_t)64 << std::min(wave, 14), 1u << 20);
        std::vector<size_t> gs(G + 1, live.size());   // gid is sorted (compaction is stable): group starts by binary search
        for (size_t g = 0; g < G; g++) gs[g] = std::lower_bound(gid.begin(), gid.end(), (u32)g) - gid.begin();
        pfill(done2, live.size(), 0);
        #pragma omp parallel
        { std::vector<Cert> mycerts; std::vector<P2> myhard; std::vector<Rec> myrecs; double my_lp = 0;
          #pragma omp for schedule(dynamic, 1) nowait
          for (long long g = 0; g < (long long)G; g++) {
            size_t lo = gs[g], hi = (g + 1 < (long long)G) ? gs[g + 1] : live.size(); if (lo >= hi) continue;
            std::vector<Cert>& local = gc[g];
            for (size_t i2 = lo; i2 < hi && i2 < lo + Q; i2++) {
              P2 pr = live[i2]; done2[i2] = 1; u64 F[MAXFW]; makeF(&L.tabs[(size_t)pr.a * Wl], &L.tabs[(size_t)pr.b * Wl], m, F);
              bool hit = false; for (auto& c : local) if (cert_applies(c, F, fw)) { hit = true; break; }
              if (hit) { addc(ctr + C_CERT_CPU, 1); continue; }
              Rec r1[1]; u32 n1 = 0;
              if (process_pair(hc, pr, ctr, r1, &n1, write)) { if (write && n1) myrecs.push_back(r1[0]); continue; }
              LPOut o; auto l0 = std::chrono::steady_clock::now(); int st = reglp ? dual_simplex_lp(F, nv, o, 1) : 0; if (st != 1) st = dual_simplex_lp(F, nv, o);
              my_lp += std::chrono::duration<double>(std::chrono::steady_clock::now() - l0).count();
              if (st == 1) {
                addc(ctr + C_LPYES, 1); u64 lab, all, sd; count_F(F, nv, lab, all, sd);
                addc(ctr + C_CANON, 1); addc(ctr + C_LAB, lab); addc(ctr + C_ALL, all); if (sd) addc(ctr + C_SD, sd);
                if (write) { Rec r; r.a = pr.a; r.b = pr.b; r.T = o.T; for (int k2 = 0; k2 < MAXV; k2++) r.w[k2] = k2 < nv ? o.w[k2] : 0; myrecs.push_back(r); }
              } else if (st == 2) {
                addc(ctr + C_LPNO, 1); local.push_back(o.cert); nnew[g]++; if ((int)local.size() > local_cap) local.erase(local.begin()); mycerts.push_back(o.cert);
              } else { addc(ctr + C_HARD, 1); myhard.push_back(pr); }
            }
          }
          #pragma omp critical
          { tc_lp += my_lp; newcerts.insert(newcerts.end(), mycerts.begin(), mycerts.end()); hardv.insert(hardv.end(), myhard.begin(), myhard.end()); recs.insert(recs.end(), myrecs.begin(), myrecs.end()); }
        }
        auto w3 = std::chrono::steady_clock::now(); tw_h += std::chrono::duration<double>(w3 - w2).count();
        compact_pairs(live, gid, done2, 0, sl, sg);
        tw_c += std::chrono::duration<double>(std::chrono::steady_clock::now() - w3).count();
      }

      if (getenv("TL_PRUNESIM") && use_index) {
        int half = 1 << m; PairIndex::PStat tot; u64 base_pairs = 0;
        std::vector<u32> PI_inv(PI.N); for (u32 j2 = 0; j2 < PI.N; j2++) PI_inv[PI.perm[j2]] = j2;
        std::vector<PairIndex::PStat> stv(G);
        #pragma omp parallel for schedule(dynamic, 1)
        for (long long g = 0; g < (long long)G; g++) {
          u32 a = groups[g].first < groups[g].second ? 0 : 0; (void)a;
          u32 Aidx = alist[g]; const u64* At = &L.tabs[(size_t)Aidx * Wl];
          std::vector<u64> Rr(Wl); req_mask(At, m, Rr.data(), Wl);
          std::vector<PairIndex::Box> bx;
          auto addc2 = [&](const Cert& c) {
            // A-half: points with x = 1 are bits [half, 2*half) of F
            for (int p = 0; p < half; p++) { int q = half + p; int tb = (c.t[q >> 6] >> (q & 63)) & 1, zb = (c.z[q >> 6] >> (q & 63)) & 1, ab = (At[p >> 6] >> (p & 63)) & 1;
              if ((tb && !ab) || (zb && ab)) return; }
            PairIndex::Box b;
            for (int p = 0; p < half; p++) { int tb = (c.t[p >> 6] >> (p & 63)) & 1, zb = (c.z[p >> 6] >> (p & 63)) & 1; if (tb || zb) b.req.push_back({PI_inv[p], (uint8_t)tb}); }
            std::sort(b.req.begin(), b.req.end()); bx.push_back(b); };
          for (auto& c : gc[g]) addc2(c);
          for (auto& c : cache) addc2(c);
          u64 Ap[MAXFW], Rp[MAXFW]; PI.permute(At, Ap); PI.permute(Rr.data(), Rp);
          std::vector<u32> ptr(bx.size(), 0), live(bx.size()); for (u32 i2 = 0; i2 < bx.size(); i2++) live[i2] = i2;
          PI.dfs_prune(0, PI.k, 0, Ap, Rp, bx, ptr, live, stv[g]);
        }
        for (auto& st : stv) { tot.nodes += st.nodes; tot.rows += st.rows; tot.emitted += st.emitted; tot.pruned_rows += st.pruned_rows; tot.cuts += st.cuts; tot.cut_depth += st.cut_depth; }
        base_pairs = ctr[C_PAIRS];
        printf("  prune-sim: candidate pairs %llu; with all learned certificates known up front: pairs emitted %llu (%.2f%%), rows touched at leaves %llu, branch cuts %llu (mean depth %.0f of %u), trie nodes %llu\n",
               (unsigned long long)base_pairs, (unsigned long long)tot.emitted, 100.0 * tot.emitted / std::max<u64>(1, base_pairs), (unsigned long long)tot.rows,
               (unsigned long long)tot.cuts, tot.cuts ? tot.cut_depth / tot.cuts : 0.0, 1u << m, (unsigned long long)tot.nodes);
      }
      if (getenv("TL_WAVESTATS")) printf("  waves %d: setup %.2fs  filter %.2fs (%llu pair-tests)  compaction %.2fs  host %.2fs\n", nwaves, tw_setup, tw_f, (unsigned long long)tw_checks, tw_c, tw_h);
    } else {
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
          if (cert_first) {
            Rec r1[1]; u32 n1 = 0;
            if (process_pair(hc, pr, ctr, r1, &n1, write)) { if (write && n1) myrecs.push_back(r1[0]); continue; }
            bool gh = false; for (auto& c : cache) if (cert_applies(c, F, fw)) { gh = true; break; }
            if (gh) { addc(ctr + C_CERT_GPU, 1); continue; }
          }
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
    batch_secs += std::chrono::duration<double>(std::chrono::steady_clock::now() - tb0).count(); batches_run++;
    printf("batch A[%u,%u): pairs %llu  s2 %llu s3 %llu s3b %llu s4 %llu  cert %llu+%llu  lp %llu/%llu  pool %llu  hard %llu  vfail %llu  canon %llu  %.1fs [stages 1-5 %.1fs | stage 6 %.1fs wall; thread-s: cert %.0f pool %.0f lp %.0f]\n",
           bt.first, bt.second, (unsigned long long)ctr[C_PAIRS], (unsigned long long)ctr[C_S2], (unsigned long long)ctr[C_S3], (unsigned long long)ctr[C_S3B],
           (unsigned long long)ctr[C_S4], (unsigned long long)ctr[C_CERT_GPU], (unsigned long long)ctr[C_CERT_CPU], (unsigned long long)ctr[C_LPYES],
           (unsigned long long)ctr[C_LPNO], (unsigned long long)ctr[C_RCACHE], (unsigned long long)ctr[C_HARD], (unsigned long long)ctr[C_VFAIL], (unsigned long long)ctr[C_CANON], secs, t_dev, std::chrono::duration<double>(std::chrono::steady_clock::now() - t6).count(), tc_cert, tc_pool, tc_lp);
    fflush(stdout);
  }
  fclose(prog); fclose(hard);
  // totals over all progress lines (this session and earlier ones)
  unsigned __int128 all_tot[C_NC] = {0}; size_t nlines = 0;   // 128-bit: A000609(10) is about 5e21
  std::set<u32> inshard; for (auto& b : batches) inshard.insert(b.first);
  { std::ifstream in(progp); std::string line;
    while (std::getline(in, line)) { if (line.empty() || line[0] == '#') continue; std::istringstream ss(line); u64 x, a0b; ss >> a0b >> x;
      if (!inshard.count((u32)a0b)) continue;
      for (int c = 0; c < C_NC; c++) { ss >> x; all_tot[c] += x; } nlines++; } }
  auto u128s = [](unsigned __int128 v) { char b[48]; int i = 47; b[i] = 0; if (!v) b[--i] = '0'; while (v) { b[--i] = '0' + (int)(v % 10); v /= 10; } return std::string(b + i); };
  double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  printf("\n=== totals for level %d -> %d over %zu batches of %zu (%.0f s this session)\n", m, nv, nlines, batches.size(), el);
  for (int c = 0; c < C_NC; c++) printf("  %-13s %s\n", CNAMES[c], u128s(all_tot[c]).c_str());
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
  } else if (shard_k > 1 && nlines == batches.size()) printf("  shard %d/%d complete; combine all shards with merge_shards.py\n", shard_i, shard_k);
  else if (nlines == batches.size()) {
    char buf[48];
    snprintf(buf, sizeof buf, "%s", u128s(all_tot[C_ALL]).c_str());
    if (nv <= 9) printf("  A000609(%d) check:   %s vs %s  %s\n", nv, buf, A609[nv], strcmp(buf, A609[nv]) ? "MISMATCH" : "MATCH");
    else printf("  A000609(%d) = %s  (new value)\n", nv, buf);
    snprintf(buf, sizeof buf, "%s", u128s(all_tot[C_SD]).c_str());
    printf("  self-dual check:     %s vs A000609(%d) = %s  %s\n", buf, nv - 1, A609[nv - 1], strcmp(buf, A609[nv - 1]) ? "MISMATCH" : "MATCH");
    if (all_tot[C_HARD]) printf("  NOTE: %llu hard pairs in hard_pairs.tsv must be resolved (resolve_hard.py) before the counts are final\n", (unsigned long long)(u64)all_tot[C_HARD]);
    if (all_tot[C_VFAIL]) printf("  NOTE: %llu heuristic accepts failed verification and were sent on; this indicates a bug\n", (unsigned long long)(u64)all_tot[C_VFAIL]);
  } else printf("  (partial: %zu of %zu batches done; rerun the same command to continue)\n", nlines, batches.size());
  return 0;
}
