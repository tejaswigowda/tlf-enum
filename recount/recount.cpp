// recount.cpp - independent recount of canonical positive threshold functions, level m -> m+1,
// by splitting on the STRONGEST variable.  Written from scratch; shares no code with tlenum.
//
// Level m (input) holds every positive threshold function on m variables that is ordered
// x0 >= x1 >= ... >= x_{m-1} (x0 strongest), one per permutation class, with an integer realization.
// A new strongest variable z is put in front:  F(z, y) = z ? A(y) : B(y),  point index 2*y + z.
// F is an ordered threshold function on m+1 variables  <=>
//     A, B are ordered threshold functions on m variables (so both are in level m),
//     B|y0=1 <= A|y0=0                        (z >= y0; with positivity this gives B <= A), and
//     A and B have a common weight vector     (then w_z = T_B - T_A).
// Every F arises from exactly one pair (A, B) = (F|z=1, F|z=0).
//
// Independent pieces: the pair index (halves of A and B on y0, down-sets of level m-1),
// the accept stages, the exact LP (GLPK glp_exact) with verified Farkas certificates,
// the certificate cache, the verification of every accepted F on its critical points, and
// the aggregation (orbit sizes from Chow parameters: for a threshold function two variables are
// symmetric iff their Chow parameters are equal, and a variable is inessential iff its Chow
// parameter is zero).
//
// usage:
//   recount verify --lm L_m.tlv                       (check the input level, print its totals)
//   recount run --lm L_m.tlv --lm1 L_{m-1}.tlv [--lm2 L_{m-2}.tlv] --out DIR
//               [--shard s --shards S] [--items lo hi] [--threads T]
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <algorithm>
#include <numeric>
#include <set>
#include <chrono>
#include <cmath>
#include <omp.h>
#include <immintrin.h>
#include <glpk.h>
#include <parallel/algorithm>

typedef uint64_t u64; typedef int64_t i64; typedef unsigned __int128 u128; typedef uint32_t u32;
static const int MAXN = 1024, MAXW = 16;

static void die(const char* s) { fprintf(stderr, "error: %s\n", s); exit(2); }

// ------------------------------------------------------------------ levels
struct Lvl {
  int m = 0, wl = 0; u64 k = 0;
  std::vector<u64> tab; std::vector<i64> W; std::vector<i64> T;
  const u64* t(u64 i) const { return &tab[i * wl]; }
  const i64* w(u64 i) const { return &W[i * m]; }
};
static int words_for(int nbits) { return nbits <= 64 ? 1 : nbits / 64; }

// tlenum snapshot header (input format only): tables at off[0], weights at off[1], thresholds at off[2]
struct SnapHdr { char magic[8]; int32_t m, Wl; uint64_t k; uint32_t N, has_index; uint64_t off[11]; };
static Lvl load(const char* path) {
  FILE* f = fopen(path, "rb"); if (!f) die(path);
  char mg[8] = {0}; int32_t hd[2]; i64 k;
  if (fread(mg, 1, 8, f) != 8) die("short file");
  bool snap = !memcmp(mg, "TLSNAP1", 8);
  SnapHdr sh;
  if (snap) {
    if (fseeko(f, 0, SEEK_SET) || fread(&sh, sizeof sh, 1, f) != 1) die("short snapshot header");
    hd[0] = sh.m; hd[1] = sh.Wl; k = (i64)sh.k;
    if (fseeko(f, (off_t)sh.off[0], SEEK_SET)) die("snapshot seek");
  } else {
    if (memcmp(mg, "TLV1", 4)) die("not a TLV1 file or tlenum snapshot");
    memcpy(hd, mg + 4, 4); if (fread(hd + 1, 4, 1, f) != 1 || fread(&k, 8, 1, f) != 1) die("short header");
  }
  Lvl L; L.m = hd[0]; L.wl = hd[1]; L.k = (u64)k;
  if (L.wl != words_for(1 << L.m)) die("unexpected words per table");
  L.tab.resize(L.k * L.wl);
  for (u64 i = 0; i < L.tab.size(); i += (1ULL << 27)) { u64 n = std::min<u64>(1ULL << 27, L.tab.size() - i); if (fread(&L.tab[i], 8, n, f) != n) die("short tables"); }
  const u64 CH = 1 << 20; std::vector<i64> buf(CH * std::max(L.m, 1));
  if (snap && fseeko(f, (off_t)sh.off[1], SEEK_SET)) die("snapshot seek");
  L.W.resize(L.k * L.m);
  for (u64 i = 0; i < L.k * L.m; i += CH * L.m) {
    u64 n = std::min<u64>(CH * L.m, L.k * L.m - i);
    if (fread(buf.data(), 8, n, f) != n) die("short weights");
    for (u64 j = 0; j < n; j++) { if (buf[j] < 0 || buf[j] > ((i64)1 << 50)) die("weight out of range"); L.W[i + j] = buf[j]; }
  }
  L.T.resize(L.k);
  if (snap && fseeko(f, (off_t)sh.off[2], SEEK_SET)) die("snapshot seek");
  if (fread(L.T.data(), 8, L.k, f) != L.k) die("short thresholds");
  fclose(f);
  return L;
}

// ------------------------------------------------------------------ bit helpers (N <= 1024)
static inline int getb(const u64* t, int p) { return (t[p >> 6] >> (p & 63)) & 1; }
static inline void setb(u64* t, int p) { t[p >> 6] |= 1ULL << (p & 63); }
static inline u64 lowmask(int nbits) { return nbits >= 64 ? ~0ULL : ((1ULL << nbits) - 1); }

// masks of points with bit i = 1, for N = 2^n points
struct Masks { int n, N, wl; u64 one[11][MAXW]; u64 full[MAXW]; };
static void make_masks(Masks& M, int n) {
  M.n = n; M.N = 1 << n; M.wl = words_for(M.N);
  memset(M.one, 0, sizeof M.one); memset(M.full, 0, sizeof M.full);
  for (int p = 0; p < M.N; p++) { setb(M.full, p); for (int i = 0; i < n; i++) if (p >> i & 1) setb(M.one[i], p); }
}
// out = shift of (in restricted to bit-i-0 points) up by 2^i, i.e. out[p + 2^i] = in[p] for p_i = 0
static inline void shift_up(const Masks& M, const u64* in, int i, u64* out) {
  int wl = M.wl;
  if (i < 6) { int s = 1 << i; for (int w = 0; w < wl; w++) out[w] = (in[w] & ~M.one[i][w] & M.full[w]) << s; }
  else { int sw = 1 << (i - 6); for (int w = 0; w < wl; w++) out[w] = ((w >> (i - 6)) & 1) ? in[w - sw] : 0; }
}
static inline void shift_down(const Masks& M, const u64* in, int i, u64* out) {   // out[p] = in[p + 2^i] for p_i = 0
  int wl = M.wl;
  if (i < 6) { int s = 1 << i; for (int w = 0; w < wl; w++) out[w] = ((in[w] & M.one[i][w]) >> s); }
  else { int sw = 1 << (i - 6); for (int w = 0; w < wl; w++) out[w] = (!((w >> (i - 6)) & 1) && w + sw < wl) ? in[w + sw] : 0; }
}
// minimal true points and maximal false points of a positive function
static inline void crit(const Masks& M, const u64* f, u64* mt, u64* mf) {
  u64 tmp[MAXW], nf[MAXW];
  for (int w = 0; w < M.wl; w++) { mt[w] = f[w]; nf[w] = ~f[w] & M.full[w]; mf[w] = nf[w]; }
  for (int i = 0; i < M.n; i++) {
    shift_up(M, f, i, tmp); for (int w = 0; w < M.wl; w++) mt[w] &= ~tmp[w];
    shift_down(M, nf, i, tmp); for (int w = 0; w < M.wl; w++) mf[w] &= ~tmp[w];
  }
}
static inline int list_bits(const u64* t, int wl, uint16_t* out) {
  int c = 0; for (int w = 0; w < wl; w++) { u64 x = t[w]; while (x) { out[c++] = (uint16_t)(w * 64 + __builtin_ctzll(x)); x &= x - 1; } } return c;
}
static inline int popc(const u64* t, int wl) { int c = 0; for (int w = 0; w < wl; w++) c += __builtin_popcountll(t[w]); return c; }

// halves on variable y0 (bit 0): h0 = points with y0 = 0, h1 = points with y0 = 1 (N/2 bits each)
static void halves(const u64* f, int N, u64* h0, u64* h1) {
  int hn = N / 2, hw = words_for(hn); memset(h0, 0, 8 * hw); memset(h1, 0, 8 * hw);
  if (N <= 64) { u64 x = f[0] & lowmask(N); h0[0] = _pext_u64(x, 0x5555555555555555ULL & lowmask(N)); h1[0] = _pext_u64(x, 0xAAAAAAAAAAAAAAAAULL & lowmask(N)); return; }
  for (int w = 0; w < N / 64; w++) {
    u64 a = _pext_u64(f[w], 0x5555555555555555ULL), b = _pext_u64(f[w], 0xAAAAAAAAAAAAAAAAULL);
    int off = 32 * w; h0[off >> 6] |= a << (off & 63); h1[off >> 6] |= b << (off & 63);
  }
}
// F(z, y): F[2y] = B[y], F[2y+1] = A[y]; A, B have N bits, F has 2N bits
static void interleave(const u64* A, const u64* B, int N, u64* F) {
  int fw = words_for(2 * N); memset(F, 0, 8 * fw);
  if (N <= 32) { F[0] = _pdep_u64(B[0], 0x5555555555555555ULL) | _pdep_u64(A[0], 0xAAAAAAAAAAAAAAAAULL); return; }
  for (int h = 0; h < 2 * N / 64; h++) {          // output word h takes 32 bits of A and B starting at 32h
    int off = 32 * h; u64 a = (A[off >> 6] >> (off & 63)) & 0xFFFFFFFFULL, b = (B[off >> 6] >> (off & 63)) & 0xFFFFFFFFULL;
    F[h] = _pdep_u64(b, 0x5555555555555555ULL) | _pdep_u64(a, 0xAAAAAAAAAAAAAAAAULL);
  }
}
static int cmp_tab(const u64* a, const u64* b, int wl) { for (int w = wl - 1; w >= 0; w--) if (a[w] != b[w]) return a[w] < b[w] ? -1 : 1; return 0; }

// ------------------------------------------------------------------ aggregation (Chow parameters)
static const u64 FACT[12] = {1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800};
struct Tot { u64 canon = 0; u128 lab = 0, all = 0; u64 sd_canon = 0; u128 sd_all = 0; u128 perm = 0; };
// c[i] = number of true points with x_i = 1, tot = number of true points, n variables, F ordered
static inline void add_class(Tot& S, const int* c, int tot, int n, bool selfdual) {
  u64 orbit = FACT[n]; int ess = 0, run = 1;
  for (int i = 0; i < n; i++) {
    if (2 * c[i] != tot) ess++;
    if (i > 0 && c[i] == c[i - 1]) { run++; orbit /= run; } else run = 1;
  }
  // classes under permutations alone inside this NP-class: prod over essential symmetry blocks of (size + 1)
  u128 perm = 1;
  for (int i = 0; i < n;) { int j = i; while (j + 1 < n && c[j + 1] == c[i]) j++; if (2 * c[i] != tot) perm *= (u128)(j - i + 2); i = j + 1; }
  S.perm += perm;
  S.canon++; S.lab += orbit; S.all += (u128)orbit << ess;
  if (selfdual) { S.sd_canon++; S.sd_all += (u128)orbit << ess; }
}
static std::string u128s(u128 x) { if (!x) return "0"; std::string s; while (x) { s += char('0' + (int)(x % 10)); x /= 10; } std::reverse(s.begin(), s.end()); return s; }

// ------------------------------------------------------------------ verify the input level
static void verify_level(const Lvl& L, Tot& S, u64& bad_real, u64& bad_order, u64& dup) {
  int m = L.m, N = 1 << m, wl = L.wl; Masks M; make_masks(M, m);
  bad_real = bad_order = dup = 0;
  std::vector<Tot> per(omp_get_max_threads());
#pragma omp parallel for schedule(dynamic, 4096) reduction(+ : bad_real, bad_order)
  for (u64 r = 0; r < L.k; r++) {
    const u64* t = L.t(r); const i64* w = L.w(r); i64 s[MAXN]; s[0] = 0;
    bool ok = true;
    for (int p = 1; p < N; p++) s[p] = s[p & (p - 1)] + w[__builtin_ctz(p)];
    for (int p = 0; p < N; p++) if ((s[p] >= L.T[r]) != (bool)getb(t, p)) { ok = false; break; }
    if (!ok) { bad_real++; continue; }
    for (int i = 0; i + 1 < m && ok; i++)           // F(.. x_i=1, x_{i+1}=0 ..) >= F(.. x_i=0, x_{i+1}=1 ..)
      for (int p = 0; p < N; p++) if ((p >> i & 1) && !(p >> (i + 1) & 1)) { int q = p ^ (3 << i); if (getb(t, q) && !getb(t, p)) { ok = false; break; } }
    if (!ok) { bad_order++; continue; }
    int c[16], tot = popc(t, wl);
    for (int i = 0; i < m; i++) { c[i] = 0; for (int x = 0; x < wl; x++) c[i] += __builtin_popcountll(t[x] & M.one[i][x]); }
    bool sd = true;
    for (int p = 0; p < N && sd; p++) if (getb(t, p) == getb(t, N - 1 - p)) sd = false;
    add_class(per[omp_get_thread_num()], c, tot, m, sd);
  }
  for (auto& x : per) { S.canon += x.canon; S.lab += x.lab; S.all += x.all; S.sd_canon += x.sd_canon; S.sd_all += x.sd_all; S.perm += x.perm; }
  std::vector<u64> idx(L.k); std::iota(idx.begin(), idx.end(), 0);
  __gnu_parallel::sort(idx.begin(), idx.end(), [&](u64 a, u64 b) { return cmp_tab(L.t(a), L.t(b), wl) < 0; });
  for (u64 i = 1; i < L.k; i++) if (!cmp_tab(L.t(idx[i - 1]), L.t(idx[i]), wl)) dup++;
}

// ------------------------------------------------------------------ dictionary of a level by table
struct Dict {
  const Lvl* L; std::vector<u32> ord;
  void build(const Lvl& l) {
    L = &l; ord.resize(l.k); std::iota(ord.begin(), ord.end(), 0);
    __gnu_parallel::sort(ord.begin(), ord.end(), [&](u32 a, u32 b) { return cmp_tab(l.t(a), l.t(b), l.wl) < 0; });
  }
  i64 find(const u64* t) const {
    u64 lo = 0, hi = ord.size();
    while (lo < hi) { u64 mid = (lo + hi) / 2; int c = cmp_tab(L->t(ord[mid]), t, L->wl); if (!c) return ord[mid]; if (c < 0) lo = mid + 1; else hi = mid; }
    return -1;
  }
};
// ids of the two halves of every function of level L in level H (= level L.m - 1)
static void half_ids(const Lvl& L, const Dict& D, std::vector<u32>& id0, std::vector<u32>& id1) {
  id0.resize(L.k); id1.resize(L.k); int N = 1 << L.m; u64 bad = 0;
#pragma omp parallel for schedule(static) reduction(+ : bad)
  for (u64 r = 0; r < L.k; r++) {
    u64 h0[MAXW], h1[MAXW]; halves(L.t(r), N, h0, h1);
    i64 a = D.find(h0), b = D.find(h1); if (a < 0 || b < 0) { bad++; continue; }
    id0[r] = (u32)a; id1[r] = (u32)b;
  }
  if (bad) die("a half of a level function is not in the level below");
}
struct CSR { std::vector<u64> off; std::vector<u32> val; };
static void bucket(const std::vector<u32>& key, u64 nkeys, CSR& C) {
  C.off.assign(nkeys + 1, 0); for (u32 x : key) C.off[x + 1]++;
  for (u64 i = 0; i < nkeys; i++) C.off[i + 1] += C.off[i];
  C.val.resize(key.size()); std::vector<u64> pos(C.off.begin(), C.off.end() - 1);
  for (u64 r = 0; r < key.size(); r++) C.val[pos[key[r]]++] = (u32)r;
}
static inline bool subset(const u64* a, const u64* b, int wl) { for (int w = 0; w < wl; w++) if (a[w] & ~b[w]) return false; return true; }

// down-sets in level H (= m-1): all h with h <= g
struct Down {
  const Lvl* H; bool brute = true;
  std::vector<std::vector<u32>> d2;       // for each x in level H-1: y <= x
  CSR byh1; std::vector<u32> h0id, h1id;  // level H bucketed by its y0=1 half (ids in level H-1)
  void build(const Lvl& h, const Lvl* h2) {
    H = &h; brute = (h2 == nullptr);
    if (brute) return;
    Dict D2; D2.build(*h2); half_ids(h, D2, h0id, h1id); bucket(h1id, h2->k, byh1);
    d2.assign(h2->k, {});
#pragma omp parallel for schedule(dynamic, 64)
    for (u64 x = 0; x < h2->k; x++) for (u64 y = 0; y < h2->k; y++) if (subset(h2->t(y), h2->t(x), h2->wl)) d2[x].push_back((u32)y);
  }
  void get(u32 g, std::vector<u32>& out) const {
    out.clear(); const u64* gt = H->t(g);
    if (brute) { for (u64 h = 0; h < H->k; h++) if (subset(H->t(h), gt, H->wl)) out.push_back((u32)h); return; }
    for (u32 y : d2[h1id[g]]) for (u64 j = byh1.off[y]; j < byh1.off[y + 1]; j++) { u32 h = byh1.val[j]; if (subset(H->t(h), gt, H->wl)) out.push_back(h); }
  }
};

// ------------------------------------------------------------------ exact LP (GLPK, rational simplex)
static bool rat(double x, i64 maxden, i64& p, i64& q) {         // continued fractions, |x - p/q| tiny
  if (!std::isfinite(x)) return false;
  i64 h0 = 0, h1 = 1, k0 = 1, k1 = 0; double y = x;
  for (int it = 0; it < 64; it++) {
    double a = std::floor(y); if (std::fabs(a) > 4e15) break;
    i64 ai = (i64)a, h2 = ai * h1 + h0, k2 = ai * k1 + k0;
    if (k2 > maxden) break;
    h0 = h1; h1 = h2; k0 = k1; k1 = k2;
    if (std::fabs(x - (double)h1 / k1) < 1e-12 * std::max(1.0, std::fabs(x))) { p = h1; q = k1; return true; }
    double fr = y - a; if (fr < 1e-15) break; y = 1.0 / fr;
  }
  if (k1 == 0) return false; p = h1; q = k1; return std::fabs(x - (double)p / q) < 1e-9 * std::max(1.0, std::fabs(x));
}
static i64 gcdl(i64 a, i64 b) { while (b) { i64 t = a % b; a = b; b = t; } return a < 0 ? -a : a; }
// rationalize a double vector to a common-denominator integer vector
static bool to_ints(const double* x, int n, i64* out) {
  std::vector<i64> P(n), Q(n); i64 L = 1;
  for (int i = 0; i < n; i++) {
    if (std::fabs(x[i]) < 1e-11) { P[i] = 0; Q[i] = 1; continue; }
    if (!rat(x[i], 1000000, P[i], Q[i])) return false;
    i64 g = gcdl(L, Q[i]); if (L / g > ((i64)1 << 40) / Q[i]) return false; L = L / g * Q[i];
  }
  i64 g = 0;
  for (int i = 0; i < n; i++) { __int128 v = (__int128)P[i] * (L / Q[i]); if (v > ((__int128)1 << 60) || v < -((__int128)1 << 60)) return false; out[i] = (i64)v; g = gcdl(g, out[i]); }
  if (g > 1) for (int i = 0; i < n; i++) out[i] /= g;
  return true;
}
// F with n variables; mt, mf = point lists of minimal true / maximal false points.
// returns 1 with integer (w, T) realizing F (verified), 2 with a verified certificate (lam on mt, mu on mf), 0 if undecided
struct LPRes { int st; i64 w[12]; i64 T; std::vector<std::pair<uint16_t, i64>> lam, mu; };
static bool check_real(const uint16_t* mt, int nt, const uint16_t* mf, int nf, int n, const i64* w, i64 T) {
  for (int i = 0; i < n; i++) if (w[i] < 0) return false;
  for (int j = 0; j < nt; j++) { i64 s = 0; for (int i = 0; i < n; i++) if (mt[j] >> i & 1) s += w[i]; if (s < T) return false; }
  for (int j = 0; j < nf; j++) { i64 s = 0; for (int i = 0; i < n; i++) if (mf[j] >> i & 1) s += w[i]; if (s >= T) return false; }
  return true;
}
static glp_prob* build_primal(const uint16_t* mt, int nt, const uint16_t* mf, int nf, int n) {
  // w >= 0, T free; w.p - T >= 0 (p in mt), w.q - T <= -1 (q in mf); minimize sum w
  std::vector<int> ia(1), ja(1); std::vector<double> ar(1);
  glp_prob* P = glp_create_prob(); glp_set_obj_dir(P, GLP_MIN);
  glp_add_rows(P, nt + nf); glp_add_cols(P, n + 1);
  for (int i = 1; i <= n; i++) { glp_set_col_bnds(P, i, GLP_LO, 0, 0); glp_set_obj_coef(P, i, 1); }
  glp_set_col_bnds(P, n + 1, GLP_FR, 0, 0);
  for (int j = 0; j < nt + nf; j++) {
    int pt = j < nt ? mt[j] : mf[j - nt];
    if (j < nt) glp_set_row_bnds(P, j + 1, GLP_LO, 0, 0); else glp_set_row_bnds(P, j + 1, GLP_UP, 0, -1);
    for (int i = 0; i < n; i++) if (pt >> i & 1) { ia.push_back(j + 1); ja.push_back(i + 1); ar.push_back(1); }
    ia.push_back(j + 1); ja.push_back(n + 1); ar.push_back(-1);
  }
  glp_load_matrix(P, (int)ia.size() - 1, ia.data(), ja.data(), ar.data());
  return P;
}
static glp_prob* build_cert(const uint16_t* mt, int nt, const uint16_t* mf, int nf, int n) {
  // lam, mu >= 0; sum lam p - sum mu q <= 0 componentwise; sum lam = sum mu = 1
  std::vector<int> ia(1), ja(1); std::vector<double> ar(1);
  glp_prob* P = glp_create_prob(); glp_set_obj_dir(P, GLP_MIN);
  glp_add_rows(P, n + 2); glp_add_cols(P, nt + nf);
  for (int i = 0; i < n; i++) glp_set_row_bnds(P, i + 1, GLP_UP, 0, 0);
  glp_set_row_bnds(P, n + 1, GLP_FX, 1, 1); glp_set_row_bnds(P, n + 2, GLP_FX, 1, 1);
  for (int j = 0; j < nt + nf; j++) {
    glp_set_col_bnds(P, j + 1, GLP_LO, 0, 0);
    int pt = j < nt ? mt[j] : mf[j - nt]; double sgn = j < nt ? 1 : -1;
    for (int i = 0; i < n; i++) if (pt >> i & 1) { ia.push_back(i + 1); ja.push_back(j + 1); ar.push_back(sgn); }
    ia.push_back(j < nt ? n + 1 : n + 2); ja.push_back(j + 1); ar.push_back(1);
  }
  glp_load_matrix(P, (int)ia.size() - 1, ia.data(), ja.data(), ar.data());
  return P;
}
static bool read_primal(glp_prob* P, const uint16_t* mt, int nt, const uint16_t* mf, int nf, int n, LPRes& R) {
  double x[13]; for (int i = 0; i <= n; i++) x[i] = glp_get_col_prim(P, i + 1);
  i64 v[13];
  if (to_ints(x, n + 1, v)) { for (int i = 0; i < n; i++) R.w[i] = v[i]; R.T = v[n]; if (check_real(mt, nt, mf, nf, n, R.w, R.T)) return true; }
  for (double sc : {1.0, 64.0, 4096.0, 262144.0}) {
    i64 w[12], T; for (int i = 0; i < n; i++) w[i] = (i64)std::llround(x[i] * sc); T = (i64)std::llround(x[n] * sc);
    if (check_real(mt, nt, mf, nf, n, w, T)) { memcpy(R.w, w, sizeof w); R.T = T; return true; }
  }
  return false;
}
static bool read_cert(glp_prob* P, const uint16_t* mt, int nt, const uint16_t* mf, int nf, int n, LPRes& R) {
  R.lam.clear(); R.mu.clear();
  std::vector<double> x(nt + nf); for (int j = 0; j < nt + nf; j++) x[j] = glp_get_col_prim(P, j + 1);
  std::vector<i64> v(nt + nf);
  if (!to_ints(x.data(), nt + nf, v.data())) return false;
  bool ok = true; i64 sl = 0, sm = 0; i64 acc[12] = {0};
  for (int j = 0; j < nt + nf; j++) {
    if (v[j] < 0) ok = false; if (!v[j]) continue;
    int pt = j < nt ? mt[j] : mf[j - nt];
    if (j < nt) { sl += v[j]; R.lam.push_back({(uint16_t)pt, v[j]}); for (int i = 0; i < n; i++) if (pt >> i & 1) acc[i] += v[j]; }
    else { sm += v[j]; R.mu.push_back({(uint16_t)pt, v[j]}); for (int i = 0; i < n; i++) if (pt >> i & 1) acc[i] -= v[j]; }
  }
  for (int i = 0; i < n; i++) if (acc[i] > 0) ok = false;
  return ok && sl == sm && sl > 0;
}
// Fast path: one dense simplex on the certificate system
//   lam >= 0 on P (min true), mu >= 0 on Q (max false), s >= 0:
//   sum lam p - sum mu q + s = 0 (n rows),  sum lam - sum mu = 0,  sum mu = 1,
// phase 1 with artificials on the last two rows.  Optimum 0: (lam, mu) is a certificate (F not threshold).
// Optimum > 0: the phase-1 duals y give w = -y[0..n-1] >= 0, T = y[n] with w.p >= T > w.q (F threshold).
// Every answer is rationalized and verified exactly by the caller; nothing here is trusted.
static bool int_real_from(const double* wr, int n, const uint16_t* mt, int nt, const uint16_t* mf, int nf, LPRes& R) {
  double mx = 0; for (int i = 0; i < n; i++) mx = std::max(mx, std::fabs(wr[i])); if (!(mx > 0)) return false;
  i64 v[12];
  if (to_ints(wr, n, v)) {
    bool ok = true; for (int i = 0; i < n; i++) if (v[i] < 0) ok = false;
    if (ok) { i64 T = INT64_MAX; for (int j = 0; j < nt; j++) { i64 s = 0; for (int i = 0; i < n; i++) if (mt[j] >> i & 1) s += v[i]; T = std::min(T, s); }
      if (check_real(mt, nt, mf, nf, n, v, T)) { memcpy(R.w, v, sizeof v); R.T = T; return true; } }
  }
  for (double sc : {64.0, 4096.0, 262144.0, 16777216.0}) {
    for (int i = 0; i < n; i++) { double x = wr[i] / mx * sc; v[i] = x < 0.5 ? 0 : (i64)std::llround(x); }
    i64 T = INT64_MAX; for (int j = 0; j < nt; j++) { i64 s = 0; for (int i = 0; i < n; i++) if (mt[j] >> i & 1) s += v[i]; T = std::min(T, s); }
    if (check_real(mt, nt, mf, nf, n, v, T)) { i64 g = 0; for (int i = 0; i < n; i++) g = gcdl(g, v[i]); g = gcdl(g, T); if (g > 1) { for (int i = 0; i < n; i++) v[i] /= g; T /= g; }
      memcpy(R.w, v, sizeof v); R.T = T; return true; }
  }
  return false;
}
static void fast_lp(const uint16_t* mt, int nt, const uint16_t* mf, int nf, int n, LPRes& R) {
  R.st = 0; R.lam.clear(); R.mu.clear();
  const int rows = n + 2, nv = nt + nf, cols = nv + n + 2;     // lam, mu | s (n) | a1, a2
  const int W = cols + 1;                                       // + rhs
  static thread_local std::vector<double> tab; tab.assign((size_t)(rows + 1) * W, 0.0);
  auto at = [&](int r, int c) -> double& { return tab[(size_t)r * W + c]; };
  for (int j = 0; j < nv; j++) {
    int pt = j < nt ? mt[j] : mf[j - nt]; double sg = j < nt ? 1 : -1;
    for (int i = 0; i < n; i++) if (pt >> i & 1) at(i, j) = sg;
    at(n, j) = sg; if (j >= nt) at(n + 1, j) = 1;
  }
  for (int i = 0; i < n; i++) at(i, nv + i) = 1;
  at(n, nv + n) = 1; at(n + 1, nv + n + 1) = 1; at(n + 1, cols) = 1;
  std::vector<int> basis(rows); for (int i = 0; i < n; i++) basis[i] = nv + i; basis[n] = nv + n; basis[n + 1] = nv + n + 1;
  // objective row (reduced costs of phase 1: minimize a1 + a2): d_j = c_j - sum over artificial rows
  for (int c = 0; c <= cols; c++) at(rows, c) = -(at(n, c) + at(n + 1, c));
  at(rows, nv + n) = 0; at(rows, nv + n + 1) = 0;
  const double eps = 1e-10;
  for (int it = 0; it < 2000; it++) {
    int pc = -1; double best = -1e-9;
    for (int c = 0; c < cols; c++) if (at(rows, c) < best) { best = at(rows, c); pc = c; }
    if (pc < 0) break;
    int pr = -1; double ratio = 1e300;
    for (int r = 0; r < rows; r++) { double a = at(r, pc); if (a > eps) { double q = at(r, cols) / a; if (q < ratio - 1e-12 || (q < ratio + 1e-12 && pr >= 0 && basis[r] < basis[pr])) { ratio = q; pr = r; } } }
    if (pr < 0) return;                                        // unbounded: cannot happen in phase 1
    double piv = at(pr, pc); for (int c = 0; c <= cols; c++) at(pr, c) /= piv;
    for (int r = 0; r <= rows; r++) if (r != pr) { double f = at(r, pc); if (f != 0) for (int c = 0; c <= cols; c++) at(r, c) -= f * at(pr, c); }
    basis[pr] = pc;
    if (it == 1999) return;
  }
  double obj = -at(rows, cols);                                 // phase-1 optimum (sum of artificials)
  if (obj < 1e-9) {                                             // certificate
    std::vector<double> x(nv, 0.0); for (int r = 0; r < rows; r++) if (basis[r] < nv) x[basis[r]] = at(r, cols);
    std::vector<i64> v(nv);
    if (!to_ints(x.data(), nv, v.data())) return;
    bool ok = true; i64 sl = 0, sm = 0; i64 acc[12] = {0};
    for (int j = 0; j < nv; j++) {
      if (v[j] < 0) ok = false; if (!v[j]) continue;
      int pt = j < nt ? mt[j] : mf[j - nt];
      if (j < nt) { sl += v[j]; R.lam.push_back({(uint16_t)pt, v[j]}); for (int i = 0; i < n; i++) if (pt >> i & 1) acc[i] += v[j]; }
      else { sm += v[j]; R.mu.push_back({(uint16_t)pt, v[j]}); for (int i = 0; i < n; i++) if (pt >> i & 1) acc[i] -= v[j]; }
    }
    for (int i = 0; i < n; i++) if (acc[i] > 0) ok = false;
    if (ok && sl == sm && sl > 0) R.st = 2; else { R.lam.clear(); R.mu.clear(); }
    return;
  }
  // realization from the duals: y_k = c(initial column of row k) - d(that column)
  double y[13]; for (int i = 0; i < n; i++) y[i] = -at(rows, nv + i); y[n] = 1 - at(rows, nv + n); y[n + 1] = 1 - at(rows, nv + n + 1);
  double wr[12]; for (int i = 0; i < n; i++) wr[i] = std::max(0.0, -y[i]);
  if (int_real_from(wr, n, mt, nt, mf, nf, R)) R.st = 1;
}

// returns R.st = 1 with verified integer (w, T), 2 with a verified certificate, 0 if undecided.
// The floating-point simplex is tried first; its answer is only used after exact verification.
// If that does not verify, GLPK's exact rational simplex (glp_exact) decides.
static void exact_lp(const uint16_t* mt, int nt, const uint16_t* mf, int nf, int n, LPRes& R) {
  R.st = 0; R.lam.clear(); R.mu.clear();
  if (nt == 0 || nf == 0) { for (int i = 0; i < n; i++) R.w[i] = 0; R.T = nt == 0 ? 1 : 0; R.st = 1; return; }
  fast_lp(mt, nt, mf, nf, n, R); if (R.st) return;
  glp_smcp prm; glp_init_smcp(&prm); prm.msg_lev = GLP_MSG_OFF;
  for (int pass = 0; pass < 2 && !R.st; pass++) {
    glp_prob* P = build_primal(mt, nt, mf, nf, n);
    int r = glp_simplex(P, &prm); if (pass == 1) r = glp_exact(P, &prm);
    int ps = r == 0 ? glp_get_prim_stat(P) : -1;
    if (ps == GLP_FEAS && read_primal(P, mt, nt, mf, nf, n, R)) R.st = 1;
    glp_delete_prob(P);
    if (R.st || ps != GLP_NOFEAS) continue;
    glp_prob* Q = build_cert(mt, nt, mf, nf, n);
    r = glp_simplex(Q, &prm); if (pass == 1) r = glp_exact(Q, &prm);
    if (r == 0 && glp_get_prim_stat(Q) == GLP_FEAS && read_cert(Q, mt, nt, mf, nf, n, R)) R.st = 2;
    glp_delete_prob(Q);
  }
}

// ------------------------------------------------------------------ the run
enum { K_PAIRS, K_S2, K_S3, K_GV, K_BV, K_MIX, K_CHOW, K_CERT, K_LPYES, K_LPNO, K_HARD, K_VFAIL, K_GLP, K_GPRUNE, K_BLP, K_BPRUNE, K_NC };
static const char* KN[K_NC] = {"pairs", "s2", "s3", "gv", "bv", "mix", "chow", "cert", "lp_yes", "lp_no", "hard", "vfail", "group_lp", "group_pruned", "bucket_lp", "bucket_pruned"};

struct Cert { std::vector<uint16_t> pt, pf; };        // B must be true on pt and false on pf

struct Ctx {
  const Lvl* L; const Lvl* H; int m, N, wl, fw; Masks MA, MF; int gmin = 32, bmin = 4;
  std::vector<u32> aid0, bid1;      // h0 id of each function (A side), h1 id (B side)
  CSR Ag, Bg; Down D;
};

static inline void sums(const i64* w, int m, int N, i64* s) { s[0] = 0; for (int p = 1; p < N; p++) s[p] = s[p & (p - 1)] + w[__builtin_ctz(p)]; }

// verify F = (w, T) on F's critical points; F positive
static inline bool verify_F(const uint16_t* mt, int nt, const uint16_t* mf, int nf, int n, const i64* w, i64 T) { return check_real(mt, nt, mf, nf, n, w, T); }

static void run_chunk(const Ctx& C, u32 g, u64 a0, u64 na, std::vector<Cert>& gcerts, std::vector<u64>& K, Tot& S, std::vector<std::pair<u32, u32>>& hard) {
  const Lvl& L = *C.L; const int m = C.m, N = C.N, wl = C.wl, fw = C.fw, n = m + 1;
  std::vector<u32> dn; C.D.get(g, dn);
  // per-A data
  std::vector<i64> SA(na * N); std::vector<std::vector<uint16_t>> amt(na), amf(na);
  std::vector<int> cA(na * 16), totA(na); std::vector<i64> TAlo(na), TAhi(na), sumA(na);
  std::vector<std::vector<Cert>> certs(na);
  std::vector<std::vector<std::vector<i64>>> gv(na);   // vectors known to realize A (from accepted pairs)
  for (u64 j = 0; j < na; j++) {
    u32 a = C.Ag.val[a0 + j]; const u64* at = L.t(a);
    sums(L.w(a), m, N, &SA[j * N]);
    u64 mt[MAXW], mf[MAXW]; crit(C.MA, at, mt, mf); uint16_t buf[MAXN];
    int c = list_bits(mt, wl, buf); amt[j].assign(buf, buf + c);
    c = list_bits(mf, wl, buf); amf[j].assign(buf, buf + c);
    totA[j] = popc(at, wl); for (int i = 0; i < m; i++) { int x = 0; for (int w = 0; w < wl; w++) x += __builtin_popcountll(at[w] & C.MA.one[i][w]); cA[j * 16 + i] = x; }
    i64 lo = INT64_MIN, hi = INT64_MAX; for (auto p : amf[j]) lo = std::max<i64>(lo, SA[j * N + p]); for (auto p : amt[j]) hi = std::min<i64>(hi, SA[j * N + p]);
    TAlo[j] = lo; TAhi[j] = hi; i64 sw = 0; for (int i = 0; i < m; i++) sw += L.w(a)[i]; sumA[j] = sw;
  }
  std::vector<i64> SB(N); uint16_t bmt[MAXN], bmf[MAXN], fmt[MAXN], fmf[MAXN];
  // ---- pruning: a certificate on a partially known F rejects a whole set of pairs at once.
  // Bucket h = all B with B|y0=1 = h; every such B has B|y0=0 <= h.  Group g = all A with A|y0=0 = g; A|y0=1 >= g.
  // Flo = a lower bound on every completion's truth table, Fhi = an upper bound.  A certificate whose true points are
  // true in Flo and whose false points are false in Fhi applies to every completion.
  const int hN = N / 2; const u64* gt = C.H->t(g);
  u64 ones[MAXW], zero[MAXW] = {0}; for (int w = 0; w < MAXW; w++) ones[w] = 0; for (int p = 0; p < hN; p++) setb(ones, p);
  u64 Alo_g[MAXW], Ahi_g[MAXW]; interleave(gt, gt, hN, Alo_g); interleave(ones, gt, hN, Ahi_g);
  std::vector<unsigned char> okA(na);
  auto lp_partial = [&](const u64* Flo, const u64* Fhi, LPRes& R) {
    u64 t1[MAXW], t2[MAXW], mt[MAXW], mf[MAXW]; uint16_t pt[MAXN], pf[MAXN];
    crit(C.MF, Flo, mt, t1); crit(C.MF, Fhi, t2, mf);
    int a = list_bits(mt, fw, pt), b = list_bits(mf, fw, pf);
    exact_lp(pt, a, pf, b, n, R);
  };
  for (u32 h : dn) {
    u64 bb0 = C.Bg.off[h], bb1 = C.Bg.off[h + 1], nb = bb1 - bb0; if (!nb) continue;
    const u64* ht = C.H->t(h);
    u64 Blo[MAXW], Bhi[MAXW]; interleave(ht, zero, hN, Blo); interleave(ht, ht, hN, Bhi);
    // group level: the whole A group against the whole bucket
    {
      u64 Flo[MAXW], Fhi[MAXW]; interleave(Alo_g, Blo, N, Flo); interleave(Ahi_g, Bhi, N, Fhi);
      bool dead = false;
      for (auto& c : gcerts) {
        bool ap = true;
        for (auto p : c.pt) if (!getb(Flo, p)) { ap = false; break; }
        if (ap) for (auto p : c.pf) if (getb(Fhi, p)) { ap = false; break; }
        if (ap) { dead = true; break; }
      }
      if (!dead && na * nb >= (u64)C.gmin) {
        LPRes R; lp_partial(Flo, Fhi, R); K[K_GLP]++;
        if (R.st == 2) { Cert c; for (auto& x : R.lam) c.pt.push_back(x.first); for (auto& x : R.mu) c.pf.push_back(x.first); gcerts.push_back(std::move(c)); dead = true; }
      }
      if (dead) { K[K_GPRUNE] += na * nb; K[K_PAIRS] += na * nb; continue; }
    }
    // bucket level: each A against the whole bucket
    for (u64 j = 0; j < na; j++) {
      bool ok = true;
      for (auto& c : certs[j]) {
        bool ap = true;
        for (auto p : c.pt) if (!(p & 1) || !getb(ht, p >> 1)) { ap = false; break; }
        if (ap) for (auto p : c.pf) if (getb(ht, p >> 1)) { ap = false; break; }
        if (ap) { ok = false; break; }
      }
      if (ok && nb >= (u64)C.bmin) {
        const u64* at = L.t(C.Ag.val[a0 + j]);
        u64 Flo[MAXW], Fhi[MAXW]; interleave(at, Blo, N, Flo); interleave(at, Bhi, N, Fhi);
        LPRes R; lp_partial(Flo, Fhi, R); K[K_BLP]++;
        if (R.st == 2) {
          Cert c; for (auto& x : R.lam) if (!(x.first & 1)) c.pt.push_back(x.first >> 1);
          for (auto& x : R.mu) if (!(x.first & 1)) c.pf.push_back(x.first >> 1);
          certs[j].push_back(std::move(c)); ok = false;
        }
      }
      okA[j] = ok;
      if (!ok) { K[K_BPRUNE] += nb; K[K_PAIRS] += nb; }
    }
  for (u64 jb = bb0; jb < bb1; jb++) {
    u32 b = C.Bg.val[jb]; const u64* bt = L.t(b); const i64* wb = L.w(b);
    sums(wb, m, N, SB.data());
    u64 mt[MAXW], mf[MAXW]; crit(C.MA, bt, mt, mf);
    int nbt = list_bits(mt, wl, bmt), nbf = list_bits(mf, wl, bmf);
    int totB = popc(bt, wl), cB[16]; for (int i = 0; i < m; i++) { int x = 0; for (int w = 0; w < wl; w++) x += __builtin_popcountll(bt[w] & C.MA.one[i][w]); cB[i] = x; }
    i64 bTlo = INT64_MIN, bThi = INT64_MAX; for (int q = 0; q < nbf; q++) bTlo = std::max<i64>(bTlo, SB[bmf[q]]); for (int q = 0; q < nbt; q++) bThi = std::min<i64>(bThi, SB[bmt[q]]);
    i64 sumB = 0; for (int i = 0; i < m; i++) sumB += wb[i];
    std::vector<std::vector<i64>> bvv; std::vector<i64> bvlo, bvhi;   // vectors known to realize this B (from accepted pairs), with B's threshold window
    for (u64 j = 0; j < na; j++) {
      if (!okA[j]) continue;
      u32 a = C.Ag.val[a0 + j]; const u64* at = L.t(a); K[K_PAIRS]++;
      const i64* sa = &SA[j * N];
      i64 w[12], T; int how = -1;
      // a common vector v realizing A and B gives F: w = (tB - tA, v), T = tB, with tA <= tB
      auto try_common = [&](const i64* v, i64 loA, i64 hiA, i64 loB, i64 hiB, i64 sv) -> bool {
        if (!(loA < hiA) || !(loB < hiB)) return false;
        i64 tA = loA != INT64_MIN ? loA + 1 : hiA;               // A constant 1: hiA = 0
        if (tA == INT64_MAX) tA = sv + 1;                         // A constant 0 (then B too)
        i64 tB = hiB != INT64_MAX ? hiB : std::max<i64>(loB == INT64_MIN ? 0 : loB + 1, tA);
        if (tB < tA) return false;
        w[0] = tB - tA; for (int i = 0; i < m; i++) w[i + 1] = v[i]; T = tB; return true;
      };
      // stage s2: A's weights realize B
      {
        i64 v[12], sv = sumA[j]; for (int i = 0; i < m; i++) v[i] = L.w(a)[i];
        i64 mx = INT64_MIN, mn = INT64_MAX; for (int q = 0; q < nbf; q++) mx = std::max<i64>(mx, sa[bmf[q]]); for (int q = 0; q < nbt; q++) mn = std::min<i64>(mn, sa[bmt[q]]);
        if (try_common(v, TAlo[j], TAhi[j], mx, mn, sv)) how = K_S2;
      }
      // stage s3: B's weights realize A
      if (how < 0) {
        i64 v[12]; for (int i = 0; i < m; i++) v[i] = wb[i];
        i64 mx = INT64_MIN, mn = INT64_MAX; for (auto q : amf[j]) mx = std::max<i64>(mx, SB[q]); for (auto q : amt[j]) mn = std::min<i64>(mn, SB[q]);
        if (try_common(v, mx, mn, bTlo, bThi, sumB)) how = K_S3;
      }
      // certificate cache of this A
      if (how < 0) {
        bool rej = false;
        for (auto& c : certs[j]) {
          bool ap = true;
          for (auto p : c.pt) if (!getb(bt, p)) { ap = false; break; }
          if (ap) for (auto p : c.pf) if (getb(bt, p)) { ap = false; break; }
          if (ap) { rej = true; break; }
        }
        if (rej) { K[K_CERT]++; continue; }
      }
      // stage gv: other vectors already known to realize A
      if (how < 0) {
        for (size_t t = 0; t < gv[j].size() && how < 0; t++) {
          const i64* v = gv[j][t].data();
          auto dot = [&](int p) { i64 s_ = 0; for (int i = 0; i < m; i++) if (p >> i & 1) s_ += v[i]; return s_; };
          i64 loA = INT64_MIN, hiA = INT64_MAX, loB = INT64_MIN, hiB = INT64_MAX, sv = 0;
          for (int i = 0; i < m; i++) sv += v[i];
          for (int q = 0; q < nbf; q++) loB = std::max(loB, dot(bmf[q]));
          for (int q = 0; q < nbt && hiB > loB; q++) hiB = std::min(hiB, dot(bmt[q]));
          if (!(loB < hiB)) continue;
          for (auto q : amf[j]) loA = std::max(loA, dot(q)); for (auto q : amt[j]) hiA = std::min(hiA, dot(q));
          if (try_common(v, loA, hiA, loB, hiB, sv)) how = K_GV;
        }
      }
      // stage bv: vectors already known to realize B
      if (how < 0) {
        for (size_t t = 0; t < bvv.size() && how < 0; t++) {
          const i64* v = bvv[t].data(); i64 sv = 0; for (int i = 0; i < m; i++) sv += v[i];
          auto dot = [&](int p) { i64 s = 0; for (int i = 0; i < m; i++) if (p >> i & 1) s += v[i]; return s; };
          i64 loA = INT64_MIN, hiA = INT64_MAX;
          for (auto q : amf[j]) loA = std::max(loA, dot(q)); if (loA == INT64_MAX) continue;
          for (auto q : amt[j]) { hiA = std::min(hiA, dot(q)); if (hiA <= loA) break; }
          if (try_common(v, loA, hiA, bvlo[t], bvhi[t], sv)) how = K_BV;
        }
      }
      u64 F[MAXW]; int nft = 0, nff = 0;
      interleave(at, bt, N, F);
      { u64 mt2[MAXW], mf2[MAXW]; crit(C.MF, F, mt2, mf2); nft = list_bits(mt2, fw, fmt); nff = list_bits(mf2, fw, fmf); }
      // stage mix: positive combinations of the two weight vectors
      if (how < 0) {
        i64 sa_ = std::max<i64>(sumA[j], 1), sb_ = std::max<i64>(sumB, 1);
        static const int CO[5][2] = {{1, 1}, {1, 2}, {2, 1}, {1, 3}, {3, 1}};
        for (int c = 0; c < 5 && how < 0; c++) {
          i64 v[12], gg = 0, sv = 0;
          bool big = false;
          for (int i = 0; i < m; i++) { __int128 x = (__int128)CO[c][0] * L.w(a)[i] * sb_ + (__int128)CO[c][1] * wb[i] * sa_; if (x > ((__int128)1 << 52)) { big = true; break; } v[i] = (i64)x; gg = gcdl(gg, v[i]); }
          if (big) break;
          if (gg > 1) for (int i = 0; i < m; i++) v[i] /= gg;
          for (int i = 0; i < m; i++) sv += v[i];
          auto dot = [&](int p) { i64 s = 0; for (int i = 0; i < m; i++) if (p >> i & 1) s += v[i]; return s; };
          i64 loA = INT64_MIN, hiA = INT64_MAX, loB = INT64_MIN, hiB = INT64_MAX;
          for (auto q : amf[j]) loA = std::max(loA, dot(q)); for (auto q : amt[j]) hiA = std::min(hiA, dot(q));
          for (int q = 0; q < nbf; q++) loB = std::max(loB, dot(bmf[q])); for (int q = 0; q < nbt; q++) hiB = std::min(hiB, dot(bmt[q]));
          if (try_common(v, loA, hiA, loB, hiB, sv)) how = K_MIX;
        }
      }
      // stage chow: Chow parameters of F as weights
      if (how < 0) {
        int c[12]; c[0] = totA[j]; int tot = totA[j] + totB;
        for (int i = 0; i < m; i++) c[i + 1] = cA[j * 16 + i] + cB[i];
        i64 v[12]; int mn = INT32_MAX; for (int i = 0; i < n; i++) mn = std::min(mn, 2 * c[i] - tot);
        for (int i = 0; i < n; i++) v[i] = 2 * c[i] - tot - mn + 1;
        i64 lo = INT64_MIN, hi = INT64_MAX;
        for (int q = 0; q < nff; q++) { i64 s = 0; for (int i = 0; i < n; i++) if (fmf[q] >> i & 1) s += v[i]; lo = std::max(lo, s); }
        for (int q = 0; q < nft; q++) { i64 s = 0; for (int i = 0; i < n; i++) if (fmt[q] >> i & 1) s += v[i]; hi = std::min(hi, s); }
        if (lo < hi) { for (int i = 0; i < n; i++) w[i] = v[i]; T = hi; how = K_CHOW; }
      }
      // exact LP
      if (how < 0) {
        LPRes R; exact_lp(fmt, nft, fmf, nff, n, R);
        if (R.st == 1) { for (int i = 0; i < n; i++) w[i] = R.w[i]; T = R.T; how = K_LPYES; }
        else if (R.st == 2) {
          K[K_LPNO]++; Cert c;
          for (auto& x : R.lam) if (!(x.first & 1)) c.pt.push_back(x.first >> 1);
          for (auto& x : R.mu) if (!(x.first & 1)) c.pf.push_back(x.first >> 1);
          certs[j].push_back(std::move(c));
          continue;
        } else { K[K_HARD]++; hard.push_back({a, b}); continue; }
      }
      if (!verify_F(fmt, nft, fmf, nff, n, w, T)) {
        // the quick realizations are constructed so this should not happen; settle it exactly
        LPRes R; exact_lp(fmt, nft, fmf, nff, n, R);
        if (R.st == 1) { for (int i = 0; i < n; i++) w[i] = R.w[i]; T = R.T; how = K_LPYES; K[K_VFAIL]++; }
        else if (R.st == 2) { K[K_LPNO]++; K[K_VFAIL]++; continue; }
        else { K[K_HARD]++; hard.push_back({a, b}); continue; }
      }
      K[how]++;
      if (how != K_S3 && how != K_BV && bvv.size() < 16) {
        std::vector<i64> v(w + 1, w + 1 + m); bool seen = false;
        for (auto& u : bvv) if (u == v) { seen = true; break; }
        if (!seen) {
          i64 lo = INT64_MIN, hi = INT64_MAX;
          for (int q = 0; q < nbf; q++) { i64 s_ = 0; for (int i = 0; i < m; i++) if (bmf[q] >> i & 1) s_ += v[i]; lo = std::max(lo, s_); }
          for (int q = 0; q < nbt; q++) { i64 s_ = 0; for (int i = 0; i < m; i++) if (bmt[q] >> i & 1) s_ += v[i]; hi = std::min(hi, s_); }
          bvv.push_back(std::move(v)); bvlo.push_back(lo); bvhi.push_back(hi);
        }
      }
      if (how != K_S2 && how != K_GV && gv[j].size() < 32) {
        std::vector<i64> v(w + 1, w + 1 + m); bool seen = false;
        for (auto& u : gv[j]) if (u == v) { seen = true; break; }
        if (!seen) gv[j].push_back(std::move(v));
      }
      int c[12]; c[0] = totA[j]; int tot = totA[j] + totB;
      for (int i = 0; i < m; i++) c[i + 1] = cA[j * 16 + i] + cB[i];
      bool sd = false;
      if (tot == N) { sd = true; for (int p = 0; p < N && sd; p++) if (getb(at, p) == getb(bt, N - 1 - p)) sd = false; }
      add_class(S, c, tot, n, sd);
    }
  }
  }
}

static u64 ACHUNK = 4096;     // A functions processed together; bounds memory for very large groups
static void run_item(const Ctx& C, u32 g, std::vector<u64>& K, Tot& S, std::vector<std::pair<u32, u32>>& hard) {
  u64 a0 = C.Ag.off[g], na = C.Ag.off[g + 1] - a0; std::vector<Cert> gcerts;
  for (u64 c = 0; c < na; c += ACHUNK) run_chunk(C, g, a0 + c, std::min(ACHUNK, na - c), gcerts, K, S, hard);
}

static const char* A609[] = {"2", "4", "14", "104", "1882", "94572", "15028134", "8378070864", "17561539552946", "144130531453121108", "4728660917276019846718"};
static const char* A455[] = {"2", "4", "10", "34", "178", "1720", "38456", "2490634", "550112272", "448764716674", "?"};
static const char* A617[] = {"2", "3", "5", "10", "27", "119", "1113", "29375", "2730166", "993061484", "1435237331612"};

static int GMIN = 32, BMIN = 4;
int main(int argc, char** argv) {
  glp_term_out(GLP_OFF);
  if (argc < 2) die("usage: recount verify|run ...");
  std::string mode = argv[1]; const char *lm = 0, *lm1 = 0, *lm2 = 0, *out = "rc_out"; int shard = 0, shards = 1, th = 0; i64 ilo = 0, ihi = -1;
  for (int i = 2; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--lm") lm = argv[++i]; else if (a == "--lm1") lm1 = argv[++i]; else if (a == "--lm2") lm2 = argv[++i];
    else if (a == "--out") out = argv[++i]; else if (a == "--shard") shard = atoi(argv[++i]); else if (a == "--shards") shards = atoi(argv[++i]);
    else if (a == "--threads") th = atoi(argv[++i]); else if (a == "--gmin") GMIN = atoi(argv[++i]); else if (a == "--achunk") ACHUNK = atoll(argv[++i]); else if (a == "--bmin") BMIN = atoi(argv[++i]); else if (a == "--items") { ilo = atoll(argv[++i]); ihi = atoll(argv[++i]); }
    else die(("unknown option " + a).c_str());
  }
  if (th) omp_set_num_threads(th);
  if (!lm) die("--lm required");
  auto t0 = std::chrono::steady_clock::now();
  auto el = [&]() { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  Lvl L = load(lm);
  fprintf(stderr, "loaded level %d: %lu functions (%.0f s)\n", L.m, (unsigned long)L.k, el());
  if (mode == "verify") {
    Tot S; u64 br, bo, du; verify_level(L, S, br, bo, du);
    printf("level %d: functions %lu  bad_realization %lu  bad_order %lu  duplicates %lu\n", L.m, (unsigned long)L.k, (unsigned long)br, (unsigned long)bo, (unsigned long)du);
    printf("canonical %lu (A000617(%d) = %s)\n", (unsigned long)S.canon, L.m, A617[L.m]);
    printf("all threshold %s (A000609(%d) = %s)\n", u128s(S.all).c_str(), L.m, A609[L.m]);
    printf("self-dual all %s (A000609(%d) = %s)\n", u128s(S.sd_all).c_str(), L.m - 1, L.m ? A609[L.m - 1] : "-");
    printf("permutation classes %s (A109455(%d) = %s)\n", u128s(S.perm).c_str(), L.m, A455[L.m]);
    bool ok = !br && !bo && !du && std::to_string(S.canon) == A617[L.m] && u128s(S.all) == A609[L.m] && (L.m == 0 || u128s(S.sd_all) == A609[L.m - 1]);
    printf("%s (%.0f s)\n", ok ? "INPUT OK" : "INPUT FAILED", el());
    return ok ? 0 : 1;
  }
  if (mode != "run") die("mode must be verify or run");
  if (!lm1) die("--lm1 required");
  Lvl H = load(lm1); if (H.m != L.m - 1) die("--lm1 must be level m-1");
  Lvl H2; bool two = false; if (lm2) { H2 = load(lm2); if (H2.m != L.m - 2) die("--lm2 must be level m-2"); two = true; }
  Ctx C; C.L = &L; C.H = &H; C.gmin = GMIN; C.bmin = BMIN; C.m = L.m; C.N = 1 << L.m; C.wl = L.wl; C.fw = words_for(2 * C.N);
  make_masks(C.MA, C.m); make_masks(C.MF, C.m + 1);
  { Dict D; D.build(H); std::vector<u32> i0, i1; half_ids(L, D, i0, i1); C.aid0 = i0; C.bid1 = i1; }
  bucket(C.aid0, H.k, C.Ag); bucket(C.bid1, H.k, C.Bg);
  C.D.build(H, two ? &H2 : nullptr);
  fprintf(stderr, "index built (%.0f s), items = %lu\n", el(), (unsigned long)H.k);
  // items = ids g of level m-1 (groups of A with A|y0=0 = g)
  std::vector<u32> items;
  for (u64 g = 0; g < H.k; g++) if ((i64)g >= ilo && (ihi < 0 || (i64)g < ihi) && (int)(g % shards) == shard && C.Ag.off[g + 1] > C.Ag.off[g]) items.push_back((u32)g);
  std::string dir = out; std::string cmd = "mkdir -p " + dir; if (system(cmd.c_str())) die("mkdir");
  std::string prog = dir + "/progress_" + std::to_string(shard) + ".tsv";
  std::set<u32> done;
  { FILE* f = fopen(prog.c_str(), "r"); char line[4096]; if (f) { while (fgets(line, sizeof line, f)) if (line[0] != '#') done.insert((u32)strtoul(line, 0, 10)); fclose(f); } }
  FILE* pf = fopen(prog.c_str(), "a"); if (!pf) die("progress file");
  if (done.empty()) { fprintf(pf, "#item"); for (int k = 0; k < K_NC; k++) fprintf(pf, "\t%s", KN[k]); fprintf(pf, "\tcanon\tlabelled\tall\tsd_canon\tsd_all\tperm\tsec\n"); fflush(pf); }
  FILE* hf = fopen((dir + "/hard_" + std::to_string(shard) + ".tsv").c_str(), "a");
  std::vector<u32> todo; for (u32 g : items) if (!done.count(g)) todo.push_back(g);
  fprintf(stderr, "shard %d/%d: %lu items, %lu to do\n", shard, shards, (unsigned long)items.size(), (unsigned long)todo.size());
  u64 ndone = 0;
#pragma omp parallel for schedule(dynamic, 1)
  for (size_t ii = 0; ii < todo.size(); ii++) {
    u32 g = todo[ii]; std::vector<u64> K(K_NC, 0); Tot S; std::vector<std::pair<u32, u32>> hard;
    auto s0 = std::chrono::steady_clock::now();
    run_item(C, g, K, S, hard);
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - s0).count();
#pragma omp critical
    {
      fprintf(pf, "%u", g); for (int k = 0; k < K_NC; k++) fprintf(pf, "\t%lu", (unsigned long)K[k]);
      fprintf(pf, "\t%lu\t%s\t%s\t%lu\t%s\t%s\t%.3f\n", (unsigned long)S.canon, u128s(S.lab).c_str(), u128s(S.all).c_str(), (unsigned long)S.sd_canon, u128s(S.sd_all).c_str(), u128s(S.perm).c_str(), sec);
      fflush(pf);
      for (auto& x : hard) fprintf(hf, "%u\t%u\n", x.first, x.second); fflush(hf);
      ndone++;
      if (ndone % 1000 == 0) fprintf(stderr, "  %lu / %lu items (%.0f s)\n", (unsigned long)ndone, (unsigned long)todo.size(), el());
    }
  }
  fclose(pf); fclose(hf);
  fprintf(stderr, "shard %d done (%.0f s)\n", shard, el());
  return 0;
}
