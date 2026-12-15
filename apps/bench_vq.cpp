// Micro-benchmark of the VQ-VAE training step, to see where the time goes.
#include "king/vq.hpp"

#include <cstdio>
#include <vector>

using namespace king;

int main() {
  Rng rng(1);
  VQVAE vq;
  vq.init(rng);
  std::vector<Param*> ps;
  vq.params(ps);

  std::vector<float> img(32 * 32 * 4);
  for (auto& v : img) v = rng.uniform() * 2.f - 1.f;
  std::vector<float> buf;

  const int N = 10;

  double t = now_s();
  for (int i = 0; i < N; ++i) vq.encode(img.data());
  std::printf("encode      %7.2f ms\n", (now_s() - t) * 1000 / N);

  t = now_s();
  for (int i = 0; i < N; ++i) vq.quantize();
  std::printf("quantize    %7.2f ms\n", (now_s() - t) * 1000 / N);

  t = now_s();
  for (int i = 0; i < N; ++i) vq.decode(vq.zq, buf);
  std::printf("decode      %7.2f ms\n", (now_s() - t) * 1000 / N);

  t = now_s();
  for (int i = 0; i < N; ++i) vq.train_one(img.data(), 0.25f);
  std::printf("train_one   %7.2f ms\n", (now_s() - t) * 1000 / N);

  AdamW adam;
  t = now_s();
  for (int i = 0; i < N; ++i) adam.step(ps);
  std::printf("adam.step   %7.2f ms\n", (now_s() - t) * 1000 / N);
  return 0;
}
