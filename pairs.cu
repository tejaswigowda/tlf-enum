// Exact count of candidate pairs (A, B) for the next level of the pair recursion.
// A pair passes the bit filter iff  (B & ~A) == 0  and  (B & R(A)) == R(A).
// One thread per A; B tables are streamed through shared memory in tiles.
//
// build: nvcc -O3 -arch=sm_80 -o pairs pairs.cu
// run:   ./pairs pairs_in_8.bin counts_8.bin
// output: uint64 count per A (same order as the input) + total on stdout.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <chrono>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
  fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

template <int W>
__global__ void count_pairs(const uint64_t* __restrict__ tabs, const uint64_t* __restrict__ req,
                            long long k, unsigned long long* __restrict__ counts) {
  extern __shared__ uint64_t tile[];
  const int T = blockDim.x;
  long long a = (long long)blockIdx.x * T + threadIdx.x;
  bool active = a < k;
  uint64_t nA[W], R[W];
#pragma unroll
  for (int w = 0; w < W; w++) {
    nA[w] = active ? ~tabs[a * W + w] : 0ULL;
    R[w]  = active ?  req[a * W + w]  : 0ULL;
  }
  unsigned long long c = 0;
  for (long long base = 0; base < k; base += T) {
    long long b = base + threadIdx.x;
#pragma unroll
    for (int w = 0; w < W; w++) tile[threadIdx.x * W + w] = (b < k) ? tabs[b * W + w] : 0ULL;
    __syncthreads();
    int lim = (int)((k - base) < T ? (k - base) : T);
    if (active) {
      for (int j = 0; j < lim; j++) {
        uint64_t bad = 0;
#pragma unroll
        for (int w = 0; w < W; w++) {
          uint64_t Bw = tile[j * W + w];
          bad |= (Bw & nA[w]) | ((Bw & R[w]) ^ R[w]);
        }
        c += (bad == 0);
      }
    }
    __syncthreads();
  }
  if (active) counts[a] = c;
}

template <int W>
void run(const std::vector<uint64_t>& tabs, const std::vector<uint64_t>& req, long long k,
         std::vector<unsigned long long>& counts) {
  uint64_t *dT, *dR; unsigned long long* dC;
  CK(cudaMalloc(&dT, tabs.size() * 8)); CK(cudaMalloc(&dR, req.size() * 8)); CK(cudaMalloc(&dC, k * 8));
  CK(cudaMemcpy(dT, tabs.data(), tabs.size() * 8, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dR, req.data(), req.size() * 8, cudaMemcpyHostToDevice));
  const int threads = 256;
  long long blocks = (k + threads - 1) / threads;
  count_pairs<W><<<(unsigned)blocks, threads, threads * W * sizeof(uint64_t)>>>(dT, dR, k, dC);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  counts.resize(k);
  CK(cudaMemcpy(counts.data(), dC, k * 8, cudaMemcpyDeviceToHost));
  cudaFree(dT); cudaFree(dR); cudaFree(dC);
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: %s pairs_in.bin counts_out.bin\n", argv[0]); return 1; }
  FILE* f = fopen(argv[1], "rb"); if (!f) { perror("open"); return 1; }
  int32_t hdr[2]; long long k;
  if (fread(hdr, 4, 2, f) != 2 || fread(&k, 8, 1, f) != 1) { fprintf(stderr, "bad header\n"); return 1; }
  int m = hdr[0], W = hdr[1];
  std::vector<uint64_t> tabs((size_t)k * W), req((size_t)k * W);
  if (fread(tabs.data(), 8, tabs.size(), f) != tabs.size() || fread(req.data(), 8, req.size(), f) != req.size()) {
    fprintf(stderr, "short read\n"); return 1; }
  fclose(f);
  printf("level m=%d: k=%lld functions, %d words/table, %.3e pair tests\n", m, k, W, (double)k * (double)k);
  std::vector<unsigned long long> counts;
  auto t0 = std::chrono::steady_clock::now();
  switch (W) {
    case 1: run<1>(tabs, req, k, counts); break;
    case 2: run<2>(tabs, req, k, counts); break;
    case 4: run<4>(tabs, req, k, counts); break;
    case 8: run<8>(tabs, req, k, counts); break;
    default: fprintf(stderr, "unsupported W=%d\n", W); return 1;
  }
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  unsigned long long total = 0, mx = 0;
  for (auto c : counts) { total += c; if (c > mx) mx = c; }
  printf("candidate pairs for level %d: %llu   (max per A %llu)   %.1f s\n", m + 1, total, mx, secs);
  FILE* g = fopen(argv[2], "wb"); fwrite(counts.data(), 8, counts.size(), g); fclose(g);
  return 0;
}
