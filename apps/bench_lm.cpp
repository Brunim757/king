// Per-phase timing for the MaskGIT LM (forward, backward, full step).
#include "king/lm.hpp"

#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace king;

int main(int argc, char** argv) {
  const int B = argi(argc, argv, "--batch", 8);
  const int d = argi(argc, argv, "--d", 128);
  const int layers = argi(argc, argv, "--layers", 4);
  const int heads = argi(argc, argv, "--heads", 4);
  const int hidden = argi(argc, argv, "--hidden", d * 4);
  const int t_img = argi(argc, argv, "--t-img", 64);
  const int t_txt = argi(argc, argv, "--t-txt", 20);
  const int reps = argi(argc, argv, "--reps", 10);
#ifdef _OPENMP
  omp_set_num_threads(std::max(1, argi(argc, argv, "--threads", 4)));
#endif

  Rng rng(1);
  LM lm;
  lm.d = d;
  lm.layers = layers;
  lm.heads = heads;
  lm.hidden = hidden;
  lm.vocab = 1536;
  lm.T_txt = t_txt;
  lm.T_img = t_img;
  lm.K = 1024;
  lm.init(rng);

  LMBatch b;
  b.B = B;
  b.tok.resize(static_cast<size_t>(B) * lm.T());
  b.target.resize(static_cast<size_t>(B) * lm.T_img);
  b.msk.assign(static_cast<size_t>(B) * lm.T_img, 1);
  for (size_t i = 0; i < b.tok.size(); ++i) b.tok[i] = rng.randint(1500);
  for (size_t i = 0; i < b.target.size(); ++i) b.target[i] = rng.randint(1024);
  for (int s = 0; s < B; ++s)
    for (int j = 0; j < lm.T_img; ++j)
      b.tok[static_cast<size_t>(s) * lm.T() + lm.T_txt + j] = lm.K;

  std::vector<CkptEntry> entries;
  lm.params(entries);
  std::vector<Param*> ps;
  for (auto& e : entries) ps.push_back(e.p);
  AdamW adam;
  adam.lr = 1e-4f;

  // warmup
  lm.train_batch(b, 0.f, rng);

  double t0 = now_s();
  for (int r = 0; r < reps; ++r) lm.forward(b.tok.data(), B);
  double tf = (now_s() - t0) / reps;

  t0 = now_s();
  for (int r = 0; r < reps; ++r) {
    for (auto* p : ps) std::fill(p->g.begin(), p->g.end(), 0.f);
    lm.train_batch(b, 0.f, rng);
  }
  double tb = (now_s() - t0) / reps;

  t0 = now_s();
  for (int r = 0; r < reps; ++r) adam.step(ps);
  double ta = (now_s() - t0) / reps;

  std::printf("B=%d d=%d L=%d heads=%d hidden=%d T=%d\n", B, d, layers,
              heads, hidden, lm.T());
  std::printf("fwd    %7.1f ms  (%6.1f img/s)\n", tf * 1e3, B / tf);
  std::printf("fwd+bwd %7.1f ms (%6.1f img/s)\n", tb * 1e3, B / tb);
  std::printf("adam   %7.1f ms\n", ta * 1e3);
  return 0;
}
