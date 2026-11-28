// heur.cpp - the heuristic rows of Table 4.1 (2007 unate cascades, chain-shaped trees, 2008 MMLFT rules,
// all four LP-free extensions) for every function of a level, in C++/OpenMP.
// A line-by-line port of kit/column8.py + mmlft3.py; checked function-by-function against them.
//
// input: --level levelN.tlv              (truth tables of the canonical functions on N variables)
//    or: --parent levelM.tlv --records F  (tlenum --write records: F = B || A, N = M + 1; F may be a
//                                          records_*.bin file, a directory of them, or n9_records.bin)
// build: g++ -O3 -march=native -fopenmp -std=c++17 -o heur heur.cpp
// run:   ./heur --parent level8.tlv --records run9w --out heur9 [--ext-frac 1] [--rows base,ext] [--range i0 i1]
// output: OUT/progress.tsv (one line per chunk; rerunning resumes), OUT/column.json (totals)
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <vector>
#include <omp.h>

typedef uint64_t u64; typedef uint16_t M; typedef __int128 I;
struct Fail {}; struct Overflow {};
static thread_local bool g_segD = false;   // a midpoint candidate touched a don't-care variable (Python uses floats there)
static int NV, NW;                       // variables, 64-bit words per truth table

static inline I add(I a, I b) { I r; if (__builtin_add_overflow(a, b, &r)) throw Overflow(); return r; }
static inline I mul(I a, I b) { I r; if (__builtin_mul_overflow(a, b, &r)) throw Overflow(); return r; }
static inline int pc(unsigned x) { return __builtin_popcount(x); }
static I gcdI(I a, I b) { if (a < 0) a = -a; if (b < 0) b = -b; while (b) { I t = a % b; a = b; b = t; } return a; }

// ---------------------------------------------------------------- functions as sets of minimal cubes
struct Fn { std::vector<M> c; M s = 0; u64 tt[16]; };
static const u64 LM[6] = {0x5555555555555555ULL, 0x3333333333333333ULL, 0x0f0f0f0f0f0f0f0fULL,
                          0x00ff00ff00ff00ffULL, 0x0000ffff0000ffffULL, 0x00000000ffffffffULL};
static void build(Fn& f) {
  f.s = 0; for (M x : f.c) f.s |= x;
  memset(f.tt, 0, sizeof f.tt);
  for (M x : f.c) f.tt[x >> 6] |= 1ULL << (x & 63);
  for (int i = 0; i < NV; i++) {
    if (i < 6) { for (int w = 0; w < NW; w++) f.tt[w] |= (f.tt[w] & LM[i]) << (1 << i); }
    else { int b = 1 << (i - 6); for (int w = 0; w < NW; w++) if (w & b) f.tt[w] |= f.tt[w ^ b]; }
  }
}
static inline bool at(const Fn& f, unsigned s) { return (f.tt[s >> 6] >> (s & 63)) & 1; }
static void from_table(const u64* t, Fn& f) {
  f.c.clear(); unsigned N = 1u << NV;
  auto bit = [&](unsigned s) { return (t[s >> 6] >> (s & 63)) & 1; };
  for (unsigned s = 0; s < N; s++) if (bit(s)) {
    bool mn = true; for (unsigned r = s; r; r &= r - 1) if (bit(s ^ (r & -r))) { mn = false; break; }
    if (mn) f.c.push_back((M)s);
  }
  build(f);
}
static int leaf(const std::vector<M>& c) {     // 0 none, 1 const0, 2 const1, 3 and, 4 or
  if (c.empty()) return 1;
  if (c.size() == 1 && c[0] == 0) return 2;
  if (c.size() == 1) return 3;
  for (M x : c) if (pc(x) != 1) return 0;
  return 4;
}
static int mml_all(const Fn& f, int* xs) {    // variables with the lexicographically largest size profile
  int cnt[16][17] = {{0}};
  for (M x : f.c) { int k = pc(x); for (unsigned r = x; r; r &= r - 1) cnt[__builtin_ctz(r)][k]++; }
  int best = -1, n = 0;
  for (int v = 0; v < NV; v++) if (f.s >> v & 1) {
    int cmp = best < 0 ? 1 : 0;
    if (best >= 0) for (int k = 0; k <= NV; k++) if (cnt[v][k] != cnt[best][k]) { cmp = cnt[v][k] > cnt[best][k] ? 1 : -1; break; }
    if (cmp > 0) { best = v; n = 0; xs[n++] = v; } else if (cmp == 0) xs[n++] = v;
  }
  return n;
}
static void split(const Fn& F, int x, Fn& A, Fn& B) {
  A.c.clear(); B.c.clear(); M xb = (M)(1u << x);
  for (M c : F.c) { if (c & xb) A.c.push_back((M)(c & ~xb)); else B.c.push_back(c); }
  build(A); build(B);
}

// ---------------------------------------------------------------- weights
struct WV { M k = 0; I w[16]; };
struct R { bool hf, ht; I mz, mo; };
static R evalr(const Fn& f, M V, const I* w) {   // max false sum / min true sum over the points of V
  int vs[16], k = 0; for (unsigned r = V; r; r &= r - 1) vs[k++] = __builtin_ctz(r);
  R o{false, false, 0, 0}; unsigned s = 0; I sum = 0;
  for (unsigned g = 0;; ) {
    if (at(f, s)) { if (!o.ht || sum < o.mo) o.mo = sum; o.ht = true; }
    else { if (!o.hf || sum > o.mz) o.mz = sum; o.hf = true; }
    if (++g >> k) break;
    int b = vs[__builtin_ctz(g)];
    if (s >> b & 1) { s ^= 1u << b; sum -= w[b]; } else { s ^= 1u << b; sum = add(sum, w[b]); }
  }
  return o;
}
static inline bool ok(const R& r) { return !r.hf || !r.ht || r.mz < r.mo; }
typedef std::vector<std::pair<uint8_t, uint8_t>> Cons;
static bool leaf_weights(M vs, const Cons& C, WV& W) {
  W.k = vs; for (int v = 0; v < 16; v++) W.w[v] = 1;
  Cons Cf; for (auto& p : C) if ((vs >> p.first & 1) && (vs >> p.second & 1)) Cf.push_back(p);
  for (int it = 0; it <= pc(vs); it++) {
    bool ch = false;
    for (auto& p : Cf) if (W.w[p.second] <= W.w[p.first]) { W.w[p.second] = W.w[p.first] + 1; ch = true; }
    if (!ch) return true;
  }
  return false;
}
struct Opt { bool pyfloat = false, generous = false, ties = false, chow = false, segment = false, scale = false; int beam = 1; };

static bool combine(const Fn& F, int x, const Fn& A, const Fn& B, const WV& Win, const Cons& C, WV& out) {
  M U = A.s | B.s; I w[16];
  for (int v = 0; v < 16; v++) w[v] = (U >> v & 1) ? ((Win.k >> v & 1) ? Win.w[v] : (I)1) : (I)0;
  R ra = evalr(A, U, w), rb = evalr(B, U, w);
  if (!ok(ra) || !ok(rb)) return false;
  I TA = ra.hf ? add(ra.mz, 1) : 0;
  I tot = 0; for (int v = 0; v < 16; v++) if (U >> v & 1) tot = add(tot, w[v]);
  I TB = rb.ht ? rb.mo : add(tot, 1);
  if (TB <= TA) return false;
  out.k = (M)(U | (1u << x)); memcpy(out.w, w, sizeof w); out.w[x] = TB - TA;
  R rf = evalr(F, out.k, out.w);
  if (!ok(rf)) { fprintf(stderr, "Lemma 1 violated\n"); abort(); }
  for (auto& p : C) if ((out.k >> p.first & 1) && (out.k >> p.second & 1) && !(out.w[p.first] < out.w[p.second])) return false;
  return true;
}
static bool same_dir(const WV& a, const WV& b, M vs) {
  if (!vs) return true; int v0 = __builtin_ctz(vs);
  for (unsigned r = vs; r; r &= r - 1) { int v = __builtin_ctz(r); if (mul(a.w[v], b.w[v0]) != mul(b.w[v], a.w[v0])) return false; }
  return true;
}
static void normv(const WV& W, I* n) {
  I g = 0; for (int v = 0; v < 16; v++) if (W.k >> v & 1) g = gcdI(g, W.w[v]);
  for (int v = 0; v < 16; v++) n[v] = (W.k >> v & 1) ? W.w[v] / g : 0;
}

// returns false where the Python reference raises Fail (no exceptions on this path: on older C++ runtimes every
// throw takes a global unwinder lock, which serialised 32 threads)
static bool solve(const Fn& F, const Opt& o, const Cons& C, std::vector<WV>& out) {
  out.clear();
  if (leaf(F.c)) {
    WV W; if (!leaf_weights(F.s, C, W)) return false;
    if (!ok(evalr(F, W.k, W.w))) return false;
    out.push_back(W); return true;
  } std::vector<std::vector<I>> keys;
  int xs[16]; int nx = mml_all(F, xs); if (!o.ties) nx = 1;
  Fn A, B;
  for (int ix = 0; ix < nx; ix++) {
    int x = xs[ix]; split(F, x, A, B);
    M sA = A.s, sB = B.s;
    if (!((sA & ~sB) == 0 || (sB & ~sA) == 0)) continue;
    M U = sA | sB; bool bigA = pc(sA) >= pc(sB);
    const Fn& big = bigA ? A : B; const Fn& small = bigA ? B : A;
    M sS = small.s, D = (M)(U & ~sS); int nU = pc(U);
    Cons Cbig = C;
    for (unsigned r = D; r; r &= r - 1) for (unsigned q = sS; q; q &= q - 1) Cbig.push_back({(uint8_t)__builtin_ctz(r), (uint8_t)__builtin_ctz(q)});
    std::vector<WV> cands; bool failed = false;
    auto mk = [&](auto f) { WV W; W.k = U; for (int v = 0; v < 16; v++) W.w[v] = (U >> v & 1) ? f(v) : (I)0; return W; };
    do {
      int lb = leaf(big.c), ls = leaf(small.c);
      if (lb && ls) {
        WV W; if (!leaf_weights(U, Cbig, W)) { failed = true; break; }
        cands.push_back(W);
        if (o.scale && D) for (int k = 2; k <= nU + 1; k++) cands.push_back(mk([&](int v) { return (sS >> v & 1) ? (I)k : (I)1; }));
      } else if (lb) {
        std::vector<WV> Lsm; if (!solve(small, o, C, Lsm)) { failed = true; break; }
        for (auto& Ws : Lsm) {
          I m = 1; bool any = false;
          for (int v = 0; v < 16; v++) if (Ws.k >> v & 1) { if (!any || Ws.w[v] < m) m = Ws.w[v]; any = true; }
          if (!any) m = 1;
          if (!D || m > 1) cands.push_back(mk([&](int v) { return (sS >> v & 1) ? Ws.w[v] : std::max((I)1, m - 1); }));
          cands.push_back(mk([&](int v) { return (sS >> v & 1) ? mul(2, Ws.w[v]) : (I)1; }));
          if (o.scale) for (int k = 3; k <= nU + 1; k++) cands.push_back(mk([&](int v) { return (sS >> v & 1) ? mul(k, Ws.w[v]) : (I)1; }));
        }
      } else if (ls) {
        if (!solve(big, o, Cbig, cands)) { failed = true; break; }
      } else {
        std::vector<WV> Lb, Ls; if (!solve(big, o, Cbig, Lb) || !solve(small, o, C, Ls)) { failed = true; break; }
        for (auto& Wb : Lb) for (auto& Ws : Ls) {
          if (same_dir(Ws, Wb, sS)) cands.push_back(Wb);
          else if (o.generous) {
            cands.push_back(Wb);
            cands.push_back(mk([&](int v) { return (Ws.k >> v & 1) ? Ws.w[v] : Wb.w[v]; }));
            if (o.segment) {
              I sb = 0, ss = 0;
              for (unsigned r = sS; r; r &= r - 1) { int v = __builtin_ctz(r); sb = add(sb, Wb.w[v]); ss = add(ss, Ws.w[v]); }
              static const int LP[3][2] = {{1, 3}, {1, 2}, {2, 3}};
              for (auto& l : LP) {
                I num[16], dn[16], den = 1;
                for (int v = 0; v < 16; v++) if (U >> v & 1) {
                  if (sS >> v & 1) {     // lam*Wb*ss + (1-lam)*Ws*sb, exact
                    I a = add(mul(mul(l[0], Wb.w[v]), ss), mul(mul(l[1] - l[0], Ws.w[v]), sb)), d = l[1], g = gcdI(a, d);
                    num[v] = a / g; dn[v] = d / g;
                  } else if (!o.pyfloat) { num[v] = mul(Wb.w[v], ss); dn[v] = 1; g_segD = true; }
                  else {   // Python 2008-script semantics: lam*Wb*ss + float((1-lam)) * (Wb*ss/sb) * sb in doubles
                    g_segD = true;
                    I a0 = mul(l[0], mul(Wb.w[v], ss)); I g0 = gcdI(a0, l[1]);
                    double q = (double)(a0 / g0) / (double)(l[1] / g0)
                             + ((double)(l[1] - l[0]) / (double)l[1]) * ((double)mul(Wb.w[v], ss) / (double)sb) * (double)sb;
                    if (q == std::floor(q)) { num[v] = (I)q; dn[v] = 1; }
                    else { int e; double fm = std::frexp(q, &e); long long mm = (long long)std::ldexp(fm, 53); e -= 53;
                           while (!(mm & 1) && e < 0) { mm >>= 1; e++; }
                           if (-e > 120) throw Overflow();
                           num[v] = mm; dn[v] = (I)1 << (-e); }
                  }   // = lam*Wb*ss + (1-lam)*(Wb*ss/sb)*sb
                  den = mul(den, dn[v]);
                }
                cands.push_back(mk([&](int v) { return mul(num[v], den / dn[v]); }));
              }
            }
          }
        }
      }
    } while (0);
    if (failed) cands.clear();
    if (o.chow) {
      M sF = F.s; int vs[16], k = 0; for (unsigned r = sF; r; r &= r - 1) vs[k++] = __builtin_ctz(r);
      I ch[16] = {0};
      for (unsigned g = 0; g < (1u << k); g++) {
        unsigned s = 0; for (int j = 0; j < k; j++) if (g >> j & 1) s |= 1u << vs[j];
        if (at(F, s)) for (int j = 0; j < k; j++) ch[vs[j]] += (g >> j & 1) ? 1 : -1;
      }
      cands.push_back(mk([&](int v) { return ch[v]; }));
      std::vector<I> rk; for (unsigned r = U; r; r &= r - 1) rk.push_back(ch[__builtin_ctz(r)]);
      std::sort(rk.begin(), rk.end()); rk.erase(std::unique(rk.begin(), rk.end()), rk.end());
      cands.push_back(mk([&](int v) { return (I)(std::lower_bound(rk.begin(), rk.end(), ch[v]) - rk.begin() + 1); }));
    }
    for (auto& W : cands) {
      bool pos = true; for (int v = 0; v < 16; v++) if ((W.k >> v & 1) && W.w[v] <= 0) { pos = false; break; }
      if (!pos) continue;
      WV Wf;
      if (combine(F, x, A, B, W, C, Wf)) {
        I n[16]; normv(Wf, n); std::vector<I> key(n, n + 16); key.push_back(Wf.k);
        if (std::find(keys.begin(), keys.end(), key) == keys.end()) { keys.push_back(key); out.push_back(Wf); }
        if ((int)out.size() >= o.beam) break;
      }
    }
    if ((int)out.size() >= o.beam) break;
  }
  if (out.empty()) return false;
  if ((int)out.size() > o.beam) out.resize(o.beam);
  return true;
}
static bool recognise(const Fn& F, const Opt& o) { std::vector<WV> r; return solve(F, o, Cons(), r); }

static bool cascade(const std::vector<M>& F) {
  if (leaf(F)) return true;
  M singles = 0; for (M c : F) if (pc(c) == 1) singles |= c;
  if (singles) {
    std::vector<M> G; M sG = 0; for (M c : F) if (pc(c) > 1) { G.push_back(c); sG |= c; }
    return !(sG & singles) && cascade(G);
  }
  M common = 0xffff; for (M c : F) common &= c;
  if (!common) return false;
  std::vector<M> G; for (M c : F) G.push_back((M)(c & ~common));
  return cascade(G);
}
static int merges(const Fn& F) {
  if (leaf(F.c)) return 0;
  int xs[16]; mml_all(F, xs); Fn A, B; split(F, xs[0], A, B);
  return ((leaf(A.c) || leaf(B.c)) ? 0 : 1) + merges(A) + merges(B);
}

// ---------------------------------------------------------------- input
struct Level { int m = 0, Wl = 0; u64 k = 0; std::vector<u64> tabs; };
static Level load_tabs(const std::string& p) {
  Level L; FILE* f = fopen(p.c_str(), "rb"); if (!f) { perror(p.c_str()); exit(1); }
  char mg[4]; int32_t h[2]; int64_t k;
  if (fread(mg, 1, 4, f) != 4 || memcmp(mg, "TLV1", 4) || fread(h, 4, 2, f) != 2 || fread(&k, 8, 1, f) != 1) { fprintf(stderr, "%s: not a TLV1 file\n", p.c_str()); exit(1); }
  L.m = h[0]; L.Wl = h[1]; L.k = (u64)k; L.tabs.resize(L.k * L.Wl);
  if (fread(L.tabs.data(), 8, L.tabs.size(), f) != L.tabs.size()) { fprintf(stderr, "%s: short read\n", p.c_str()); exit(1); }
  fclose(f); return L;
}
struct Rec { uint32_t a, b; int64_t T; int64_t w[10]; };
static_assert(sizeof(Rec) == 96, "record layout");
struct Source {                      // yields truth tables (NW words each) of the level being classified
  bool recs = false; Level P; std::vector<std::string> files; std::string lvl; u64 total = 0, hdr = 0;
  std::vector<std::pair<std::string, u64>> fstart;   // records: file, first global index
  void open_level(const std::string& p) {
    lvl = p; FILE* f = fopen(p.c_str(), "rb"); if (!f) { perror(p.c_str()); exit(1); }
    char mg[4]; int32_t h[2]; int64_t k;
    if (fread(mg, 1, 4, f) != 4 || fread(h, 4, 2, f) != 2 || fread(&k, 8, 1, f) != 1) exit(1);
    fclose(f); NV = h[0]; NW = h[1]; total = (u64)k; hdr = 20;
  }
  void open_records(const std::string& parent, const std::string& path) {
    recs = true; P = load_tabs(parent); NV = P.m + 1; NW = NV >= 6 ? 1 << (NV - 6) : 1;
    struct stat st; stat(path.c_str(), &st);
    if (S_ISDIR(st.st_mode)) {
      DIR* d = opendir(path.c_str()); dirent* e;
      while ((e = readdir(d))) { std::string n = e->d_name; if (n.rfind("records_", 0) == 0 && n.size() > 4 && n.substr(n.size() - 4) == ".bin") files.push_back(path + "/" + n); }
      closedir(d); std::sort(files.begin(), files.end());
    } else files.push_back(path);
    for (auto& f : files) { struct stat s2; stat(f.c_str(), &s2); fstart.push_back({f, total}); total += s2.st_size / sizeof(Rec); }
  }
  // read tables for global indices [i0, i1)
  void read(u64 i0, u64 i1, std::vector<u64>& out) {
    out.assign((i1 - i0) * NW, 0);
    if (!recs) {
      FILE* f = fopen(lvl.c_str(), "rb"); fseeko(f, (off_t)(hdr + i0 * NW * 8), SEEK_SET);
      if (fread(out.data(), 8, out.size(), f) != out.size()) { fprintf(stderr, "short read\n"); exit(1); }
      fclose(f); return;
    }
    std::vector<Rec> rv(i1 - i0); u64 got = 0;
    for (size_t j = 0; j < fstart.size() && got < rv.size(); j++) {
      u64 s0 = fstart[j].second, s1 = j + 1 < fstart.size() ? fstart[j + 1].second : total;
      u64 lo = std::max(s0, i0 + got), hi = std::min(s1, i1); if (lo >= hi) continue;
      FILE* f = fopen(fstart[j].first.c_str(), "rb"); fseeko(f, (off_t)((lo - s0) * sizeof(Rec)), SEEK_SET);
      if (fread(&rv[lo - i0], sizeof(Rec), hi - lo, f) != hi - lo) { fprintf(stderr, "short read %s\n", fstart[j].first.c_str()); exit(1); }
      fclose(f); got = hi - i0;
    }
    int half = 1 << P.m;
    #pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)rv.size(); i++) {
      const u64* A = &P.tabs[(size_t)rv[i].a * P.Wl]; const u64* B = &P.tabs[(size_t)rv[i].b * P.Wl]; u64* F = &out[(size_t)i * NW];
      if (half >= 64) { int hw = half / 64; for (int w = 0; w < hw; w++) { F[w] = B[w]; F[hw + w] = A[w]; } }
      else { u64 msk = (1ULL << half) - 1; F[0] = (B[0] & msk) | ((A[0] & msk) << half); }
    }
  }
};

static inline u64 mix(u64 x) { x += 0x9e3779b97f4a7c15ULL; x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; return x ^ (x >> 31); }

enum { K_N, K_CASC, K_CHAIN, K_PAPER, K_EXTN, K_EXT, K_OVF, K_NC };
static const char* KN[K_NC] = {"functions", "cascade", "chain", "paper", "ext_tested", "ext", "overflow"};

int main(int argc, char** argv) {
  std::string level, parent, records, outdir = "heur", rows = "base,ext", dump;
  double frac = 1.0; int pyf = 0; u64 r0 = 0, r1 = ~0ULL, chunk = 1 << 20;
  for (int i = 1; i < argc; i++) {
    std::string s = argv[i];
    if (s == "--level") level = argv[++i]; else if (s == "--parent") parent = argv[++i]; else if (s == "--records") records = argv[++i];
    else if (s == "--out") outdir = argv[++i]; else if (s == "--rows") rows = argv[++i]; else if (s == "--ext-frac") frac = atof(argv[++i]);
    else if (s == "--range") { r0 = strtoull(argv[++i], 0, 10); r1 = strtoull(argv[++i], 0, 10); }
    else if (s == "--pyfloat") pyf = 1; else if (s == "--chunk") chunk = strtoull(argv[++i], 0, 10); else if (s == "--dump") dump = argv[++i];
    else { fprintf(stderr, "unknown argument %s\n", s.c_str()); return 1; }
  }
  Source src;
  if (!level.empty()) src.open_level(level); else if (!parent.empty() && !records.empty()) src.open_records(parent, records);
  else { fprintf(stderr, "usage: %s (--level levelN.tlv | --parent levelM.tlv --records DIR|FILE) [--out DIR] [--rows base,ext] [--ext-frac f] [--range i0 i1] [--chunk n] [--dump file]\n", argv[0]); return 1; }
  bool do_base = rows.find("base") != std::string::npos, do_ext = rows.find("ext") != std::string::npos;
  if (r1 > src.total) r1 = src.total;
  Opt paper, ext; ext.scale = ext.generous = ext.ties = ext.segment = ext.chow = true; ext.beam = 4; ext.pyfloat = pyf;
  u64 thr = frac >= 1 ? ~0ULL : (u64)(frac * 18446744073709551616.0);
  std::string mk = "mkdir -p " + outdir; if (system(mk.c_str())) {}
  char params[512]; snprintf(params, sizeof params, "#params n=%d total=%llu range=%llu,%llu chunk=%llu rows=%s ext_frac=%g%s", NV, (unsigned long long)src.total, (unsigned long long)r0, (unsigned long long)r1, (unsigned long long)chunk, rows.c_str(), frac, pyf ? " pyfloat" : "");
  std::string progp = outdir + "/progress.tsv"; std::set<u64> done;
  { std::ifstream in(progp); std::string line;
    while (std::getline(in, line)) {
      if (line.rfind("#params", 0) == 0) { if (line != params) { fprintf(stderr, "%s was made with other settings:\n  %s\nnow:\n  %s\n", progp.c_str(), line.c_str(), params); return 1; } continue; }
      if (line.empty() || line[0] == '#') continue; done.insert(std::stoull(line)); } }
  FILE* prog = fopen(progp.c_str(), "a");
  if (ftell(prog) == 0) { fprintf(prog, "%s\n#i0\ti1", params); for (int c = 0; c < K_NC; c++) fprintf(prog, "\t%s", KN[c]); fprintf(prog, "\tseconds\n"); fflush(prog); }
  FILE* df = dump.empty() ? nullptr : fopen(dump.c_str(), "w");
  printf("n = %d: %llu functions, classifying [%llu, %llu) in chunks of %llu (%zu done), %d threads\n", NV, (unsigned long long)src.total,
         (unsigned long long)r0, (unsigned long long)r1, (unsigned long long)chunk, done.size(), omp_get_max_threads());
  fflush(stdout);
  auto tstart = std::chrono::steady_clock::now();
  std::vector<u64> tabs;
  for (u64 c0 = r0; c0 < r1; c0 += chunk) {
    if (done.count(c0)) continue;
    u64 c1 = std::min(r1, c0 + chunk); auto t0 = std::chrono::steady_clock::now();
    src.read(c0, c1, tabs);
    u64 cnt[K_NC] = {0}; std::vector<uint8_t> flags(df ? c1 - c0 : 0);
    #pragma omp parallel
    { u64 loc[K_NC] = {0}; Fn F;
      #pragma omp for schedule(dynamic, 256) nowait
      for (long long i = 0; i < (long long)(c1 - c0); i++) {
        from_table(&tabs[(size_t)i * NW], F); loc[K_N]++; uint8_t fl = 0;
        if (do_base) try {
            bool a = cascade(F.c), b = merges(F) == 0, p = recognise(F, paper);
            loc[K_CASC] += a; loc[K_CHAIN] += b; loc[K_PAPER] += p; fl |= a | b << 1 | p << 2;
          } catch (Overflow&) { loc[K_OVF]++; fl |= 32; }
        if (do_ext && mix(c0 + i) < thr) try {
            g_segD = false; bool e = recognise(F, ext); loc[K_EXTN]++; loc[K_EXT] += e; fl |= 8 | e << 4 | g_segD << 7;
          } catch (Overflow&) { loc[K_OVF]++; fl |= 64; }
        if (df) flags[i] = fl;
      }
      #pragma omp critical
      for (int c = 0; c < K_NC; c++) cnt[c] += loc[c];
    }
    if (df) for (auto f : flags) fprintf(df, "%d\n", f);
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(prog, "%llu\t%llu", (unsigned long long)c0, (unsigned long long)c1); for (int c = 0; c < K_NC; c++) fprintf(prog, "\t%llu", (unsigned long long)cnt[c]); fprintf(prog, "\t%.2f\n", secs); fflush(prog);
    printf("chunk [%llu,%llu): cascade %llu chain %llu paper %llu ext %llu/%llu overflow %llu  %.1fs\n", (unsigned long long)c0, (unsigned long long)c1,
           (unsigned long long)cnt[K_CASC], (unsigned long long)cnt[K_CHAIN], (unsigned long long)cnt[K_PAPER], (unsigned long long)cnt[K_EXT], (unsigned long long)cnt[K_EXTN], (unsigned long long)cnt[K_OVF], secs);
    fflush(stdout);
  }
  fclose(prog); if (df) fclose(df);
  // totals from every progress line (this session and earlier ones)
  u64 tot[K_NC] = {0}; double secs = 0;
  { std::ifstream in(progp); std::string line;
    while (std::getline(in, line)) { if (line.empty() || line[0] == '#') continue; std::istringstream ss(line); u64 x; ss >> x >> x; for (int c = 0; c < K_NC; c++) { ss >> x; tot[c] += x; } double s; ss >> s; secs += s; } }
  FILE* js = fopen((outdir + "/column.json").c_str(), "w");
  fprintf(js, "{\n  \"n\": %d,\n  \"total\": %llu,\n  \"range\": [%llu, %llu],\n", NV, (unsigned long long)src.total, (unsigned long long)r0, (unsigned long long)r1);
  for (int c = 0; c < K_NC; c++) fprintf(js, "  \"%s\": %llu,\n", KN[c], (unsigned long long)tot[c]);
  fprintf(js, "  \"seconds\": %.1f\n}\n", secs); fclose(js);
  printf("\n=== n = %d over %llu functions (%.0f s this session)\n", NV, (unsigned long long)tot[K_N],
         std::chrono::duration<double>(std::chrono::steady_clock::now() - tstart).count());
  auto pr = [&](const char* nm, u64 v, u64 of) { printf("  %-34s %15llu / %llu  = %.4f%%\n", nm, (unsigned long long)v, (unsigned long long)of, of ? 100.0 * v / of : 0.0); };
  if (do_base) { pr("2007 unate cascades", tot[K_CASC], tot[K_N]); pr("chain-shaped trees", tot[K_CHAIN], tot[K_N]); pr("2008 MMLFT rules", tot[K_PAPER], tot[K_N]); }
  if (do_ext) pr(frac >= 1 ? "all four extensions" : "all four extensions (sampled)", tot[K_EXT], tot[K_EXTN]);
  if (tot[K_OVF]) printf("  %llu functions hit 128-bit overflow and are not counted in any row above\n", (unsigned long long)tot[K_OVF]);
  printf("  totals: %s/column.json\n", outdir.c_str());
  return 0;
}
