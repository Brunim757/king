// Microbenchmark for the GEMM shapes used by the LM.
#include "king/gemm.hpp"

#include <chrono>
#include <cstdio>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace king;

static double bench(const char* name, int M, int N, int K, int kind) {
  std::vector<float> A(static_cast<size_t>(M) * K), B(static_cast<size_t>(K) * N),
      C(static_cast<size_t>(M) * N);
  std::mt19937 rng(1);
  std::uniform_real_distribution<float> u(-1, 1);
  for (auto& x : A) x = u(rng);
  for (auto& x : B) x = u(rng);
  const int reps = 20;
  // warm
  if (kind == 0) gemm_nn(A.data(), B.data(), C.data(), M, N, K);
  if (kind == 1) gemm_nt(A.data(), B.data(), C.data(), M, N, K);
  if (kind == 2) gemm_tn(A.data(), B.data(), C.data(), M, N, K);
  auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < reps; ++i) {
    if (kind == 0) gemm_nn(A.data(), B.data(), C.data(), M, N, K);
    if (kind == 1) gemm_nt(A.data(), B.data(), C.data(), M, N, K);
    if (kind == 2) gemm_tn(A.data(), B.data(), C.data(), M, N, K);
  }
  double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
  double gf = 2.0 * M * N * K / s / 1e9;
  std::printf("%-9s M=%-4d N=%-4d K=%-4d %7.2f ms  %6.1f GFLOP/s\n", name, M, N, K, s * 1e3, gf);
  return gf;
}

int main() {
  for (int t : {1, 2, 4}) {
#ifdef _OPENMP
    omp_set_num_threads(t);
#endif
    std::printf("-- threads %d --\n", t);
    bench("nn qkv", 672, 384, 128, 0);
    bench("nt qkv", 672, 384, 128, 1);
    bench("tn wqkv", 384, 128, 672, 2);
    bench("nt fc1", 672, 512, 128, 1);
    bench("tn wfc1", 512, 128, 672, 2);
    bench("nn dx", 672, 128, 512, 0);
  }
  return 0;
}
