#pragma once
#include <cstddef>

namespace king {

// Small blocked GEMM kernels.  All matrices are row-major float32.  The output
// is parallelised over rows, so separate threads never write the same element.
// Work thresholds avoid spawning threads for tiny tensors.

inline long gemm_work(int M, int N, int K) {
  return static_cast<long>(M) * N * K;
}

// C[M,N] = A[M,K] * B[K,N]
inline void gemm_nn(const float* A, const float* B, float* C, int M, int N, int K,
                    bool accum = false) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 8 && gemm_work(M, N, K) > 200000)
#endif
  for (int m = 0; m < M; ++m) {
    float* c = C + static_cast<size_t>(m) * N;
    if (!accum)
      for (int n = 0; n < N; ++n) c[n] = 0.f;
    const float* a = A + static_cast<size_t>(m) * K;
    for (int k = 0; k < K; ++k) {
      const float ak = a[k];
      const float* b = B + static_cast<size_t>(k) * N;
      for (int n = 0; n < N; ++n) c[n] += ak * b[n];
    }
  }
}

// C[M,N] = A[M,K] * B[N,K]^T   (B stores one K-vector per output column)
inline void gemm_nt(const float* A, const float* B, float* C, int M, int N, int K,
                    bool accum = false) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 8 && gemm_work(M, N, K) > 200000)
#endif
  for (int m = 0; m < M; ++m) {
    const float* a = A + static_cast<size_t>(m) * K;
    float* c = C + static_cast<size_t>(m) * N;
    for (int n = 0; n < N; ++n) {
      const float* b = B + static_cast<size_t>(n) * K;
      float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      int k = 0;
      for (; k + 4 <= K; k += 4) {
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
      }
      for (; k < K; ++k) s0 += a[k] * b[k];
      const float s = (s0 + s1) + (s2 + s3);
      c[n] = accum ? c[n] + s : s;
    }
  }
}

// C[M,N] = A[K,M]^T * B[K,N]
inline void gemm_tn(const float* A, const float* B, float* C, int M, int N, int K,
                    bool accum = false) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) if (M >= 8 && gemm_work(M, N, K) > 200000)
#endif
  for (int m = 0; m < M; ++m) {
    float* c = C + static_cast<size_t>(m) * N;
    if (!accum)
      for (int n = 0; n < N; ++n) c[n] = 0.f;
    for (int k = 0; k < K; ++k) {
      const float a = A[static_cast<size_t>(k) * M + m];
      const float* b = B + static_cast<size_t>(k) * N;
      for (int n = 0; n < N; ++n) c[n] += a * b[n];
    }
  }
}

}  // namespace king
