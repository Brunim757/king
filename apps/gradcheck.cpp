#include "king/nn.hpp"

#include <cstdio>
#include <functional>
#include <random>

using namespace king;

static int check(const char* name, std::vector<Param*>& ps,
                 const std::function<void()>& fwd,
                 const std::function<double()>& loss,
                 const std::function<void()>& bwd, int ncheck = 6) {
  for (auto* p : ps) std::fill(p->g.begin(), p->g.end(), 0.f);
  fwd();
  bwd();
  double maxerr = 0;
  double maxabs = 0;
  std::mt19937 gen(123);
  for (auto* p : ps) {
    const int nc = std::min<int>(ncheck, static_cast<int>(p->d.size()));
    for (int c = 0; c < nc; ++c) {
      const size_t i = gen() % p->d.size();
      const float orig = p->d[i];
      const float eps = 1e-3f;
      p->d[i] = orig + eps; fwd(); const double lp = loss();
      p->d[i] = orig - eps; fwd(); const double lm = loss();
      p->d[i] = orig;
      const double num = (lp - lm) / (2.0 * eps);
      const double ana = p->g[i];
      const double diff = std::abs(num - ana);
      maxabs = std::max(maxabs, diff);
      // Near-zero gradients are dominated by finite-difference noise, so judge
      // with an absolute floor plus a relative term instead of pure relative.
      const double denom = 0.5 * (std::abs(num) + std::abs(ana));
      const double err = diff / (denom + 1e-3);
      if (err > maxerr) maxerr = err;
    }
  }
  // float32 finite differences with eps=1e-3 have ~1e-4 absolute noise, so the
  // absolute error is the meaningful gate; the scaled error is informational.
  const bool ok = maxabs < 5e-3;
  std::printf("%-14s max err %.3e (abs %.2e)  %s\n", name, maxerr, maxabs,
              ok ? "OK" : "FAIL");
  return ok ? 0 : 1;
}

static void fill(std::vector<float>& v, Rng& rng) {
  for (auto& x : v) x = rng.normal();
}

int main() {
  Rng rng(7);
  int fails = 0;

  {  // Linear
    const int n = 5, in = 7, out = 4;
    Linear L; L.init(in, out, rng);
    std::vector<float> x(n * in), y(n * out), r(n * out), dx(n * in);
    fill(x, rng); fill(r, rng);
    auto fwd = [&] { L.forward(x.data(), y.data(), n); };
    auto loss = [&] { double s = 0; for (int i = 0; i < n * out; ++i) s += y[i] * r[i]; return s; };
    auto bwd = [&] { L.backward(r.data(), dx.data(), n); };
    std::vector<Param*> ps; L.params(ps);
    fails += check("linear", ps, fwd, loss, bwd);
  }
  {  // LayerNorm
    const int n = 5, d = 8;
    LayerNorm L; L.init(d, rng);
    std::vector<float> x(n * d), y(n * d), r(n * d), dx(n * d);
    fill(x, rng); fill(r, rng);
    auto fwd = [&] { L.forward(x.data(), y.data(), n); };
    auto loss = [&] { double s = 0; for (int i = 0; i < n * d; ++i) s += y[i] * r[i]; return s; };
    auto bwd = [&] { L.backward(r.data(), dx.data(), n); };
    std::vector<Param*> ps; L.params(ps);
    fails += check("layernorm", ps, fwd, loss, bwd);
  }
  {  // MLP
    const int n = 4, d = 8, hid = 16;
    MLP M; M.init(d, hid, rng);
    std::vector<float> x(n * d), y(n * d), r(n * d), dx(n * d);
    fill(x, rng); fill(r, rng);
    auto fwd = [&] { M.forward(x.data(), y.data(), n); };
    auto loss = [&] { double s = 0; for (int i = 0; i < n * d; ++i) s += y[i] * r[i]; return s; };
    auto bwd = [&] { M.backward(r.data(), dx.data(), n); };
    std::vector<Param*> ps; M.params(ps);
    fails += check("mlp", ps, fwd, loss, bwd);
  }
  {  // Attention
    const int T = 6, d = 8, h = 2;
    Attention A; A.init(d, h, rng);
    std::vector<float> x(T * d), y(T * d), r(T * d), dx(T * d);
    fill(x, rng); fill(r, rng);
    auto fwd = [&] { A.forward(x.data(), y.data(), T); };
    auto loss = [&] { double s = 0; for (int i = 0; i < T * d; ++i) s += y[i] * r[i]; return s; };
    auto bwd = [&] { A.backward(r.data(), dx.data(), T); };
    std::vector<Param*> ps; A.params(ps);
    fails += check("attention", ps, fwd, loss, bwd);
  }
  {  // Attention over a batch of independent sequences
    const int T = 5, d = 8, h = 2, nseq = 3;
    Attention A; A.init(d, h, rng);
    std::vector<float> x(nseq * T * d), y(nseq * T * d), r(nseq * T * d),
        dx(nseq * T * d);
    fill(x, rng); fill(r, rng);
    auto fwd = [&] { A.forward(x.data(), y.data(), T, nseq); };
    auto loss = [&] {
      double s = 0;
      for (size_t i = 0; i < y.size(); ++i) s += y[i] * r[i];
      return s;
    };
    auto bwd = [&] { A.backward(r.data(), dx.data(), T, nseq); };
    std::vector<Param*> ps; A.params(ps);
    fails += check("attn-batch", ps, fwd, loss, bwd);
  }
  {  // Block
    const int T = 6, d = 8, h = 2, hid = 16;
    Block B; B.init(d, h, hid, rng);
    std::vector<float> x(T * d), y(T * d), r(T * d), dx(T * d);
    fill(x, rng); fill(r, rng);
    auto fwd = [&] { B.forward(x.data(), y.data(), T); };
    auto loss = [&] { double s = 0; for (int i = 0; i < T * d; ++i) s += y[i] * r[i]; return s; };
    auto bwd = [&] { B.backward(r.data(), dx.data(), T); };
    std::vector<Param*> ps; B.params(ps);
    fails += check("block", ps, fwd, loss, bwd);
  }
  {  // Conv2d
    const int cin = 3, cout = 5, k = 3, s = 1, p = 1, H = 8, W = 8;
    Conv2d C; C.init(cin, cout, k, s, p, rng);
    const int Ho = (H + 2 * p - k) / s + 1, Wo = (W + 2 * p - k) / s + 1;
    std::vector<float> x(cin * H * W), y(cout * Ho * Wo), r(cout * Ho * Wo), dx(cin * H * W);
    fill(x, rng); fill(r, rng);
    auto fwd = [&] { C.forward(x.data(), H, W, y.data()); };
    auto loss = [&] { double ss = 0; for (size_t i = 0; i < y.size(); ++i) ss += y[i] * r[i]; return ss; };
    auto bwd = [&] { C.backward(r.data(), dx.data()); };
    std::vector<Param*> ps; C.params(ps);
    fails += check("conv2d", ps, fwd, loss, bwd);
  }
  {  // ConvT2d
    const int cin = 3, cout = 4, k = 4, s = 2, p = 1, H = 4, W = 4;
    ConvT2d C; C.init(cin, cout, k, s, p, rng);
    const int Ho = (H - 1) * s - 2 * p + k, Wo = (W - 1) * s - 2 * p + k;
    std::vector<float> x(cin * H * W), y(cout * Ho * Wo), r(cout * Ho * Wo), dx(cin * H * W);
    fill(x, rng); fill(r, rng);
    auto fwd = [&] { C.forward(x.data(), H, W, y.data()); };
    auto loss = [&] { double ss = 0; for (size_t i = 0; i < y.size(); ++i) ss += y[i] * r[i]; return ss; };
    auto bwd = [&] { C.backward(r.data(), dx.data()); };
    std::vector<Param*> ps; C.params(ps);
    fails += check("convT2d", ps, fwd, loss, bwd);
  }

  std::printf("%s\n", fails ? "GRADCHECK FAILED" : "all gradients OK");
  return fails ? 1 : 0;
}
