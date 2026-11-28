// pairidx.cpp - indexed candidate-pair generation (P4 enabler 1).
// For each A, find every B in the level with R(A) <= B <= A bitwise, by walking an implicit binary
// trie (the level's tables sorted under a bit permutation) instead of scanning all k tables.
// build: g++ -O3 -march=native -fopenmp -std=c++17 -o pairidx pairidx.cpp
// usage: ./pairidx level8.tlv [--order entropy|forced|natural] [--leaf 32] [--range a0 a1] [--scan] [--counts out.bin]
//        --scan also runs the brute-force filter on the same A's and checks that the counts agree.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>
#include <omp.h>
typedef uint64_t u64; typedef uint32_t u32;

static int m, Wl; static u32 k, N;
static std::vector<u64> tabs;
static inline int bit(const u64* t, u32 p) { return (t[p >> 6] >> (p & 63)) & 1; }
static void req_mask(const u64* A, u64* R) {
  for (int w = 0; w < Wl; w++) R[w] = 0;
  for (int i = 0; i < m; i++) for (u32 p = 0; p < N; p++) if (!((p >> i) & 1u) && bit(A, p)) { u32 q = p | (1u << i); R[q >> 6] |= 1ULL << (q & 63); }
}

// permuted, MSB-first copies so that comparing words as unsigned integers is lexicographic in the permuted order
static std::vector<u32> perm;
static void permute(const u64* t, u64* o) {
  for (int w = 0; w < Wl; w++) o[w] = 0;
  for (u32 j = 0; j < N; j++) if (bit(t, perm[j])) o[j >> 6] |= 1ULL << (63 - (j & 63));
}
static inline int pbit(const u64* o, u32 j) { return (o[j >> 6] >> (63 - (j & 63))) & 1; }
static std::vector<u64> P;      // sorted permuted tables, k x Wl
static std::vector<u32> id;     // original index of each sorted row
static int LEAF = 32;

struct Q { const u64* A; const u64* R; u64 hits; u64 nodes; u32* out; };
static void dfs(u32 lo, u32 hi, u32 j, Q& q) {
  q.nodes++;
  if (hi - lo <= (u32)LEAF || j == N) {
    for (u32 r = lo; r < hi; r++) {
      const u64* B = &P[(size_t)r * Wl]; u64 bad = 0;
      for (int w = 0; w < Wl; w++) bad |= (B[w] & ~q.A[w]) | (q.R[w] & ~B[w]);
      if (!bad) { if (q.out) q.out[q.hits] = id[r]; q.hits++; }
    }
    return;
  }
  // rows in [lo,hi) agree on bits < j; find the first row with bit j set
  u32 a = lo, b = hi;
  while (a < b) { u32 mid = a + (b - a) / 2; if (pbit(&P[(size_t)mid * Wl], j)) b = mid; else a = mid + 1; }
  int ra = pbit(q.R, j), aa = pbit(q.A, j);
  if (ra) { if (a < hi) dfs(a, hi, j + 1, q); }
  else if (!aa) { if (lo < a) dfs(lo, a, j + 1, q); }
  else { if (lo < a) dfs(lo, a, j + 1, q); if (a < hi) dfs(a, hi, j + 1, q); }
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: %s levelM.tlv [--order entropy|forced|natural] [--leaf L] [--range a0 a1] [--scan] [--counts f]\n", argv[0]); return 1; }
  std::string order = "forced", countsp; u32 a0 = 0, a1 = ~0u; bool scan = false;
  for (int i = 2; i < argc; i++) {
    std::string s = argv[i];
    if (s == "--order") order = argv[++i]; else if (s == "--leaf") LEAF = atoi(argv[++i]);
    else if (s == "--range") { a0 = atoi(argv[++i]); a1 = atoi(argv[++i]); } else if (s == "--scan") scan = true;
    else if (s == "--counts") countsp = argv[++i];
  }
  FILE* f = fopen(argv[1], "rb"); char mg[4]; int32_t h[2]; int64_t kk;
  if (!f || fread(mg, 1, 4, f) != 4 || fread(h, 4, 2, f) != 2 || fread(&kk, 8, 1, f) != 1) { fprintf(stderr, "bad level file\n"); return 1; }
  m = h[0]; Wl = h[1]; k = (u32)kk; N = 1u << m; tabs.resize((size_t)k * Wl);
  if (fread(tabs.data(), 8, tabs.size(), f) != tabs.size()) { fprintf(stderr, "short read\n"); return 1; } fclose(f);
  if (a1 > k) a1 = k;
  auto t0 = std::chrono::steady_clock::now();
  std::vector<u64> R((size_t)k * Wl);
  #pragma omp parallel for schedule(static)
  for (long long a = 0; a < (long long)k; a++) req_mask(&tabs[(size_t)a * Wl], &R[(size_t)a * Wl]);
  // bit order
  std::vector<double> ones(N, 0), forced(N, 0);
  for (u32 a = 0; a < k; a++) for (u32 p = 0; p < N; p++) { int x = bit(&tabs[(size_t)a * Wl], p), r = bit(&R[(size_t)a * Wl], p); ones[p] += x; forced[p] += (!x) | r; }
  perm.resize(N); std::iota(perm.begin(), perm.end(), 0);
  auto H = [&](u32 p) { double q = ones[p] / k; return (q <= 0 || q >= 1) ? 0.0 : -(q * log2(q) + (1 - q) * log2(1 - q)); };
  if (order == "entropy") std::stable_sort(perm.begin(), perm.end(), [&](u32 x, u32 y) { return H(x) > H(y); });
  else if (order == "forced") std::stable_sort(perm.begin(), perm.end(), [&](u32 x, u32 y) { return H(x) * forced[x] > H(y) * forced[y]; });
  // sort the permuted tables
  std::vector<u64> T((size_t)k * Wl);
  #pragma omp parallel for schedule(static)
  for (long long a = 0; a < (long long)k; a++) permute(&tabs[(size_t)a * Wl], &T[(size_t)a * Wl]);
  id.resize(k); std::iota(id.begin(), id.end(), 0);
  std::sort(id.begin(), id.end(), [&](u32 x, u32 y) { const u64* X = &T[(size_t)x * Wl]; const u64* Y = &T[(size_t)y * Wl];
    for (int w = 0; w < Wl; w++) if (X[w] != Y[w]) return X[w] < Y[w]; return false; });
  P.resize((size_t)k * Wl);
  for (u32 r = 0; r < k; r++) memcpy(&P[(size_t)r * Wl], &T[(size_t)id[r] * Wl], Wl * 8);
  double tb = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("level m=%d: %u tables; index built in %.1fs (order %s, leaf %d)\n", m, k, tb, order.c_str(), LEAF);
  // queries
  std::vector<u64> cnt(a1 - a0); u64 nodes = 0;
  auto t1 = std::chrono::steady_clock::now();
  #pragma omp parallel for schedule(dynamic, 64) reduction(+:nodes)
  for (long long a = a0; a < (long long)a1; a++) {
    u64 Ap[16], Rp[16]; permute(&tabs[(size_t)a * Wl], Ap); permute(&R[(size_t)a * Wl], Rp);
    Q q{Ap, Rp, 0, 0, nullptr}; dfs(0, k, 0, q); cnt[a - a0] = q.hits; nodes += q.nodes;
  }
  double ti = std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count();
  u64 tot = 0; for (auto c : cnt) tot += c;
  printf("indexed: %u A's, %llu pairs, %.2fs (%.1f us per A, %.1f trie nodes per pair)\n", a1 - a0, (unsigned long long)tot, ti,
         1e6 * ti * omp_get_max_threads() / (a1 - a0), (double)nodes / std::max<u64>(tot, 1));
  if (scan) {
    auto t2 = std::chrono::steady_clock::now(); u64 bad = 0, st = 0;
    #pragma omp parallel for schedule(dynamic, 16) reduction(+:bad, st)
    for (long long a = a0; a < (long long)a1; a++) {
      const u64* A = &tabs[(size_t)a * Wl]; const u64* Rr = &R[(size_t)a * Wl]; u64 c = 0;
      for (u32 b = 0; b < k; b++) { const u64* B = &tabs[(size_t)b * Wl]; u64 x = 0; for (int w = 0; w < Wl; w++) x |= (B[w] & ~A[w]) | (Rr[w] & ~B[w]); c += !x; }
      st += c; bad += c != cnt[a - a0];
    }
    double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - t2).count();
    printf("scan:    %llu pairs, %.2fs (%.1f us per A); A's with differing counts: %llu  -> %s, speedup %.0fx\n", (unsigned long long)st, ts,
           1e6 * ts * omp_get_max_threads() / (a1 - a0), (unsigned long long)bad, bad ? "MISMATCH" : "MATCH", ts / ti);
  }
  if (!countsp.empty()) { FILE* o = fopen(countsp.c_str(), "wb"); fwrite(cnt.data(), 8, cnt.size(), o); fclose(o); }
  return 0;
}
