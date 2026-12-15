// Where does LM time go?  Times blocks/modules with LM-sized tensors.
#include "king/nn.hpp"

#include <chrono>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace king;

static double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
  const int B = 8, T = 84, d = 128, hidden = 512;
#ifdef _OPENMP
  omp_set_num_threads(argi(argc, argv, "--threads", 4));
#endif
  Rng rng(1);
  const int n = B * T;
  std::vector<float> x(static_cast<size_t>(n) * d), y(static_cast<size_t>(n) * d),
      dy(static_cast<size_t>(n) * d), dx(static_cast<size_t>(n) * d);
  for (auto& v : x) v = rng.uniform() - 0.5f;
  for (auto& v : dy) v = rng.uniform() - 0.5f;
  const int reps = 10;

  auto timeit = [&](const char* name, auto&& fn) {
    fn();  // warm
    const double t0 = now();
    for (int r = 0; r < reps; ++r) fn();
    std::printf("%-20s %7.2f ms\n", name, (now() - t0) / reps * 1e3);
  };

  Block blk;
  blk.init(d, 4, hidden, rng);
  timeit("block fwd", [&] { blk.forward(x.data(), y.data(), T, B); });
  timeit("block fwd+bwd", [&] {
    blk.backward(dy.data(), dx.data(), T, B);
  });

  Attention att;
  att.init(d, 4, rng);
  timeit("attn fwd", [&] { att.forward(x.data(), y.data(), T, B); });
  timeit("attn fwd+bwd", [&] { att.backward(dy.data(), dx.data(), T, B); });

  MLP mlp;
  mlp.init(d, hidden, rng);
  timeit("mlp fwd", [&] { mlp.forward(x.data(), y.data(), n); });
  timeit("mlp fwd+bwd", [&] { mlp.backward(dy.data(), dx.data(), n); });

  LayerNorm ln;
  ln.init(d, rng);
  timeit("ln fwd", [&] { ln.forward(x.data(), y.data(), n); });
  timeit("ln fwd+bwd", [&] { ln.backward(dy.data(), dx.data(), n); });

  Linear head;
  head.init(d, 1024, rng);
  std::vector<float> logits(static_cast<size_t>(n) * 1024);
  timeit("head fwd", [&] { head.forward(x.data(), logits.data(), n); });
  timeit("head fwd+bwd", [&] { head.backward(logits.data(), dx.data(), n); });
  return 0;
}
