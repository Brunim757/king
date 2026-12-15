#pragma once
#include "king/common.hpp"
#include "king/gemm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace king {

// ---------------------------------------------------------------------------
// Parameters + AdamW
// ---------------------------------------------------------------------------
struct Param {
  std::vector<float> d, g, m, v;
  bool decay = true;

  void init(size_t n, float std, Rng& rng, bool dec = true) {
    d.assign(n, 0.f);
    g.assign(n, 0.f);
    m.assign(n, 0.f);
    v.assign(n, 0.f);
    decay = dec;
    for (auto& x : d) x = rng.normal() * std;
  }
  size_t size() const { return d.size(); }
};

struct AdamW {
  float lr = 3e-4f, b1 = 0.9f, b2 = 0.95f, eps = 1e-8f, wd = 0.1f, clip = 1.0f;
  long t = 0;

  // Returns the pre-clip global gradient norm.
  float step(std::vector<Param*>& ps) {
    double sq = 0;
    for (auto* p : ps)
      for (float g : p->g) sq += static_cast<double>(g) * g;
    const float gn = static_cast<float>(std::sqrt(sq));
    const float scale = (clip > 0 && gn > clip) ? clip / gn : 1.f;
    ++t;
    const float bc1 = 1.f - std::pow(b1, static_cast<float>(t));
    const float bc2 = 1.f - std::pow(b2, static_cast<float>(t));
    for (auto* p : ps) {
      for (size_t i = 0; i < p->d.size(); ++i) {
        const float g = p->g[i] * scale;
        p->m[i] = b1 * p->m[i] + (1.f - b1) * g;
        p->v[i] = b2 * p->v[i] + (1.f - b2) * g * g;
        const float mh = p->m[i] / bc1;
        const float vh = p->v[i] / bc2;
        float upd = mh / (std::sqrt(vh) + eps);
        if (p->decay) upd += wd * p->d[i];
        p->d[i] -= lr * upd;
      }
    }
    for (auto* p : ps) std::fill(p->g.begin(), p->g.end(), 0.f);
    return gn;
  }
  void zero_grad(std::vector<Param*>& ps) {
    for (auto* p : ps) std::fill(p->g.begin(), p->g.end(), 0.f);
  }
};

// ---------------------------------------------------------------------------
// Activations.  ReLU throughout: branch-free, vectorises, and avoids the cost
// of erf/tanh calls in the inner loops (which dominate on CPU).
// ---------------------------------------------------------------------------
inline float relu(float x) { return x > 0.f ? x : 0.f; }
inline float drelu(float x) { return x > 0.f ? 1.f : 0.f; }
inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }

// ---------------------------------------------------------------------------
// Linear: y = x @ W^T + b, x:[n,in], W:[out,in]
// ---------------------------------------------------------------------------
struct Linear {
  int in = 0, out = 0;
  Param w, b;
  std::vector<float> x;

  void init(int in_, int out_, Rng& rng, float std = -1.f) {
    in = in_;
    out = out_;
    if (std < 0) std = 1.f / std::sqrt(static_cast<float>(in));
    w.init(static_cast<size_t>(in) * out, std, rng, true);
    b.init(out, 0.f, rng, false);
  }
  void forward(const float* xin, float* y, int n) {
    x.assign(xin, xin + static_cast<size_t>(n) * in);
    gemm_nt(xin, w.d.data(), y, n, out, in, false);
    for (int r = 0; r < n; ++r) {
      float* yr = y + static_cast<size_t>(r) * out;
      for (int o = 0; o < out; ++o) yr[o] += b.d[o];
    }
  }
  void backward(const float* dy, float* dx, int n) {
    gemm_tn(dy, x.data(), w.g.data(), out, in, n, true);
    for (int r = 0; r < n; ++r) {
      const float* dyr = dy + static_cast<size_t>(r) * out;
      for (int o = 0; o < out; ++o) b.g[o] += dyr[o];
    }
    if (dx) gemm_nn(dy, w.d.data(), dx, n, in, out, false);
  }
  void params(std::vector<Param*>& ps) {
    ps.push_back(&w);
    ps.push_back(&b);
  }
};

// ---------------------------------------------------------------------------
// LayerNorm over the last dim.  x:[n,d]
// ---------------------------------------------------------------------------
struct LayerNorm {
  int d = 0;
  Param g, b;
  std::vector<float> xhat, rstd;

  void init(int d_, Rng& rng) {
    d = d_;
    g.init(d, 0.f, rng, false);
    for (auto& v : g.d) v = 1.f;
    b.init(d, 0.f, rng, false);
  }
  void forward(const float* x, float* y, int n) {
    xhat.resize(static_cast<size_t>(n) * d);
    rstd.resize(n);
    for (int r = 0; r < n; ++r) {
      const float* xr = x + static_cast<size_t>(r) * d;
      float* hr = &xhat[static_cast<size_t>(r) * d];
      float mean = 0;
      for (int i = 0; i < d; ++i) mean += xr[i];
      mean /= d;
      float var = 0;
      for (int i = 0; i < d; ++i) {
        const float t = xr[i] - mean;
        var += t * t;
      }
      var /= d;
      const float rs = 1.f / std::sqrt(var + 1e-6f);
      rstd[r] = rs;
      float* yr = y + static_cast<size_t>(r) * d;
      for (int i = 0; i < d; ++i) {
        hr[i] = (xr[i] - mean) * rs;
        yr[i] = hr[i] * g.d[i] + b.d[i];
      }
    }
  }
  void backward(const float* dy, float* dx, int n) {
    for (int r = 0; r < n; ++r) {
      const float* dyr = dy + static_cast<size_t>(r) * d;
      const float* hr = &xhat[static_cast<size_t>(r) * d];
      const float rs = rstd[r];
      float* dxr = dx + static_cast<size_t>(r) * d;
      float sum_dxh = 0, sum_dxh_h = 0;
      for (int i = 0; i < d; ++i) {
        const float dyi = dyr[i];
        const float dxh = dyi * g.d[i];
        g.g[i] += dyi * hr[i];
        b.g[i] += dyi;
        sum_dxh += dxh;
        sum_dxh_h += dxh * hr[i];
      }
      for (int i = 0; i < d; ++i) {
        const float dxh = dyr[i] * g.d[i];
        dxr[i] = rs * (dxh - sum_dxh / d - hr[i] * sum_dxh_h / d);
      }
    }
  }
  void params(std::vector<Param*>& ps) {
    ps.push_back(&g);
    ps.push_back(&b);
  }
};

// ---------------------------------------------------------------------------
// Full (bidirectional) multi-head self-attention over `nseq` independent
// sequences of length T.  x:[nseq*T, d]
// ---------------------------------------------------------------------------
struct Attention {
  int d = 0, h = 0, hd = 0;
  Linear qkv, proj;
  std::vector<float> q, k, v, qkv_out, att, ctx, dqkv;

  void init(int d_, int h_, Rng& rng) {
    d = d_;
    h = h_;
    hd = d / h;
    qkv.init(d, 3 * d, rng);
    proj.init(d, d, rng);
  }
  void forward(const float* x, float* y, int T, int nseq = 1) {
    const int n = nseq * T;
    qkv_out.resize(static_cast<size_t>(n) * 3 * d);
    qkv.forward(x, qkv_out.data(), n);
    q.resize(static_cast<size_t>(n) * d);
    k.resize(static_cast<size_t>(n) * d);
    v.resize(static_cast<size_t>(n) * d);
    for (int t = 0; t < n; ++t) {
      const float* src = &qkv_out[static_cast<size_t>(t) * 3 * d];
      for (int i = 0; i < d; ++i) {
        q[static_cast<size_t>(t) * d + i] = src[i];
        k[static_cast<size_t>(t) * d + i] = src[d + i];
        v[static_cast<size_t>(t) * d + i] = src[2 * d + i];
      }
    }
    att.assign(static_cast<size_t>(nseq) * h * T * T, 0.f);
    ctx.assign(static_cast<size_t>(n) * d, 0.f);
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (nseq > 1)
#endif
    for (int s = 0; s < nseq; ++s)
      for (int hh = 0; hh < h; ++hh) {
        float* a = &att[(static_cast<size_t>(s) * h + hh) * T * T];
        for (int t = 0; t < T; ++t) {
          float* ar = a + static_cast<size_t>(t) * T;
          const float* qt = &q[(static_cast<size_t>(s) * T + t) * d + hh * hd];
          float maxv = -1e30f;
          for (int u = 0; u < T; ++u) {
            const float* kt =
                &k[(static_cast<size_t>(s) * T + u) * d + hh * hd];
            float dot = 0;
            for (int i = 0; i < hd; ++i) dot += qt[i] * kt[i];
            dot *= scale;
            ar[u] = dot;
            maxv = std::max(maxv, dot);
          }
          float sum = 0;
          for (int u = 0; u < T; ++u) {
            ar[u] = std::exp(ar[u] - maxv);
            sum += ar[u];
          }
          const float inv = 1.f / sum;
          for (int u = 0; u < T; ++u) ar[u] *= inv;
          float* ct = &ctx[(static_cast<size_t>(s) * T + t) * d + hh * hd];
          for (int u = 0; u < T; ++u) {
            const float au = ar[u];
            const float* vt =
                &v[(static_cast<size_t>(s) * T + u) * d + hh * hd];
            for (int i = 0; i < hd; ++i) ct[i] += au * vt[i];
          }
        }
      }
    proj.forward(ctx.data(), y, n);
  }
  void backward(const float* dy, float* dx, int T, int nseq = 1) {
    const int n = nseq * T;
    std::vector<float> dctx(static_cast<size_t>(n) * d);
    proj.backward(dy, dctx.data(), n);
    std::vector<float> dq(static_cast<size_t>(n) * d, 0.f);
    std::vector<float> dk(static_cast<size_t>(n) * d, 0.f);
    std::vector<float> dv(static_cast<size_t>(n) * d, 0.f);
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (nseq > 1)
#endif
    for (int s = 0; s < nseq; ++s)
      for (int hh = 0; hh < h; ++hh) {
        const float* a = &att[(static_cast<size_t>(s) * h + hh) * T * T];
        std::vector<float> datt(T);
        for (int t = 0; t < T; ++t) {
          const float* ar = a + static_cast<size_t>(t) * T;
          const float* dct = &dctx[(static_cast<size_t>(s) * T + t) * d + hh * hd];
          for (int u = 0; u < T; ++u) {
            const float* vt =
                &v[(static_cast<size_t>(s) * T + u) * d + hh * hd];
            float acc = 0;
            for (int i = 0; i < hd; ++i) acc += dct[i] * vt[i];
            datt[u] = acc;
          }
          float dot = 0;
          for (int u = 0; u < T; ++u) dot += ar[u] * datt[u];
          float* dqt = &dq[(static_cast<size_t>(s) * T + t) * d + hh * hd];
          const float* qt = &q[(static_cast<size_t>(s) * T + t) * d + hh * hd];
          for (int u = 0; u < T; ++u) {
            const float ds = ar[u] * (datt[u] - dot) * scale;
            const float* kt =
                &k[(static_cast<size_t>(s) * T + u) * d + hh * hd];
            const float* vt =
                &v[(static_cast<size_t>(s) * T + u) * d + hh * hd];
            float* dkt = &dk[(static_cast<size_t>(s) * T + u) * d + hh * hd];
            float* dvt = &dv[(static_cast<size_t>(s) * T + u) * d + hh * hd];
            for (int i = 0; i < hd; ++i) {
              dqt[i] += ds * kt[i];
              dkt[i] += ds * qt[i];
              dvt[i] += ar[u] * dct[i];
            }
          }
        }
      }
    dqkv.assign(static_cast<size_t>(n) * 3 * d, 0.f);
    for (int t = 0; t < n; ++t)
      for (int i = 0; i < d; ++i) {
        dqkv[static_cast<size_t>(t) * 3 * d + i] = dq[static_cast<size_t>(t) * d + i];
        dqkv[static_cast<size_t>(t) * 3 * d + d + i] = dk[static_cast<size_t>(t) * d + i];
        dqkv[static_cast<size_t>(t) * 3 * d + 2 * d + i] =
            dv[static_cast<size_t>(t) * d + i];
      }
    qkv.backward(dqkv.data(), dx, n);
  }
  void params(std::vector<Param*>& ps) {
    qkv.params(ps);
    proj.params(ps);
  }
};

// ---------------------------------------------------------------------------
// ReLU MLP: d -> hidden -> d
// ---------------------------------------------------------------------------
struct MLP {
  Linear fc1, fc2;
  std::vector<float> pre, hid;

  void init(int d, int hidden, Rng& rng) {
    fc1.init(d, hidden, rng);
    fc2.init(hidden, d, rng);
  }
  void forward(const float* x, float* y, int n) {
    pre.resize(static_cast<size_t>(n) * fc1.out);
    hid.resize(pre.size());
    fc1.forward(x, pre.data(), n);
    for (size_t i = 0; i < hid.size(); ++i) hid[i] = relu(pre[i]);
    fc2.forward(hid.data(), y, n);
  }
  void backward(const float* dy, float* dx, int n) {
    std::vector<float> dhid(static_cast<size_t>(n) * fc2.in);
    fc2.backward(dy, dhid.data(), n);
    for (size_t i = 0; i < dhid.size(); ++i) dhid[i] *= drelu(pre[i]);
    fc1.backward(dhid.data(), dx, n);
  }
  void params(std::vector<Param*>& ps) {
    fc1.params(ps);
    fc2.params(ps);
  }
};

// Pre-norm transformer block (bidirectional).
struct Block {
  LayerNorm ln1, ln2;
  Attention attn;
  MLP mlp;
  std::vector<float> h1, a, h2, m;

  void init(int d, int heads, int hidden, Rng& rng) {
    ln1.init(d, rng);
    ln2.init(d, rng);
    attn.init(d, heads, rng);
    mlp.init(d, hidden, rng);
  }
  void forward(const float* x, float* y, int T, int nseq = 1) {
    const int n = nseq * T;
    h1.resize(static_cast<size_t>(n) * attn.d);
    a.resize(h1.size());
    h2.resize(h1.size());
    m.resize(h1.size());
    ln1.forward(x, h1.data(), n);
    attn.forward(h1.data(), a.data(), T, nseq);
    for (int i = 0; i < n * attn.d; ++i) h2[i] = x[i] + a[i];
    ln2.forward(h2.data(), m.data(), n);
    mlp.forward(m.data(), y, n);
    for (int i = 0; i < n * attn.d; ++i) y[i] += h2[i];
  }
  void backward(const float* dy, float* dx, int T, int nseq = 1) {
    const int n = nseq * T;
    const int dn = n * attn.d;
    std::vector<float> dh2(dy, dy + dn);
    std::vector<float> dln2(dn);
    mlp.backward(dy, dln2.data(), n);
    std::vector<float> dh2b(dn);
    ln2.backward(dln2.data(), dh2b.data(), n);
    for (int i = 0; i < dn; ++i) dh2[i] += dh2b[i];
    std::vector<float> dln1(dn);
    std::vector<float> dattn(dn);
    attn.backward(dh2.data(), dattn.data(), T, nseq);
    ln1.backward(dattn.data(), dln1.data(), n);
    for (int i = 0; i < dn; ++i) dx[i] = dh2[i] + dln1[i];
  }
  void params(std::vector<Param*>& ps) {
    ln1.params(ps);
    attn.params(ps);
    ln2.params(ps);
    mlp.params(ps);
  }
};

// ---------------------------------------------------------------------------
// Convolutions, channel-last (NHWC), implemented as im2col + GEMM.
// ---------------------------------------------------------------------------
struct Conv2d {
  int cin = 0, cout = 0, k = 0, s = 1, p = 0;
  int H = 0, W = 0, Ho = 0, Wo = 0;
  Param w, b;  // w: [cin*k*k][cout]
  std::vector<float> x;     // cached input [H*W*cin]
  std::vector<float> cols;  // [Ho*Wo][cin*k*k]

  void init(int cin_, int cout_, int k_, int s_, int p_, Rng& rng) {
    cin = cin_;
    cout = cout_;
    k = k_;
    s = s_;
    p = p_;
    const float std = 1.f / std::sqrt(static_cast<float>(cin * k * k));
    w.init(static_cast<size_t>(cout) * cin * k * k, std, rng, true);
    b.init(cout, 0.f, rng, false);
  }
  int kred() const { return cin * k * k; }

  void forward(const float* xin, int H_, int W_, float* y) {
    H = H_;
    W = W_;
    Ho = (H + 2 * p - k) / s + 1;
    Wo = (W + 2 * p - k) / s + 1;
    const int K = kred();
    const int M = Ho * Wo;
    x.assign(xin, xin + static_cast<size_t>(H) * W * cin);
    cols.resize(static_cast<size_t>(M) * K);

    for (int ho = 0; ho < Ho; ++ho) {
      const int h0 = ho * s - p;
      for (int wo = 0; wo < Wo; ++wo) {
        const int w0 = wo * s - p;
        float* dst = &cols[(static_cast<size_t>(ho) * Wo + wo) * K];
        for (int ci = 0; ci < cin; ++ci)
          for (int kh = 0; kh < k; ++kh) {
            const int hi = h0 + kh;
            for (int kw = 0; kw < k; ++kw) {
              const int wi = w0 + kw;
              *dst++ = (hi >= 0 && hi < H && wi >= 0 && wi < W)
                           ? x[(static_cast<size_t>(hi) * W + wi) * cin + ci]
                           : 0.f;
            }
          }
      }
    }

    gemm_nn(cols.data(), w.d.data(), y, M, cout, K, false);
    for (int m = 0; m < M; ++m) {
      float* yr = y + static_cast<size_t>(m) * cout;
      for (int co = 0; co < cout; ++co) yr[co] += b.d[co];
    }
  }

  void backward(const float* dy, float* dx) {
    const int K = kred();
    const int M = Ho * Wo;
    gemm_tn(cols.data(), dy, w.g.data(), K, cout, M, true);
    for (int m = 0; m < M; ++m) {
      const float* dyr = dy + static_cast<size_t>(m) * cout;
      for (int co = 0; co < cout; ++co) b.g[co] += dyr[co];
    }
    if (!dx) return;
    std::vector<float> dcols(static_cast<size_t>(M) * K);
    gemm_nt(dy, w.d.data(), dcols.data(), M, K, cout, false);
    std::fill(dx, dx + static_cast<size_t>(H) * W * cin, 0.f);
    for (int ho = 0; ho < Ho; ++ho) {
      const int h0 = ho * s - p;
      for (int wo = 0; wo < Wo; ++wo) {
        const int w0 = wo * s - p;
        const float* src = &dcols[(static_cast<size_t>(ho) * Wo + wo) * K];
        for (int ci = 0; ci < cin; ++ci)
          for (int kh = 0; kh < k; ++kh) {
            const int hi = h0 + kh;
            for (int kw = 0; kw < k; ++kw) {
              const int wi = w0 + kw;
              if (hi >= 0 && hi < H && wi >= 0 && wi < W)
                dx[(static_cast<size_t>(hi) * W + wi) * cin + ci] += *src;
              ++src;
            }
          }
      }
    }
  }
  void params(std::vector<Param*>& ps) {
    ps.push_back(&w);
    ps.push_back(&b);
  }
};

// Transposed conv (NHWC).  w: [k][k][cout][cin]
struct ConvT2d {
  int cin = 0, cout = 0, k = 0, s = 1, p = 0;
  int H = 0, W = 0, Ho = 0, Wo = 0;
  Param w, b;
  std::vector<float> x;  // [H*W*cin]
  std::vector<float> tmp;

  void init(int cin_, int cout_, int k_, int s_, int p_, Rng& rng) {
    cin = cin_;
    cout = cout_;
    k = k_;
    s = s_;
    p = p_;
    const float std = 1.f / std::sqrt(static_cast<float>(cin * k * k));
    w.init(static_cast<size_t>(cout) * cin * k * k, std, rng, true);
    b.init(cout, 0.f, rng, false);
  }

  void forward(const float* xin, int H_, int W_, float* y) {
    H = H_;
    W = W_;
    Ho = (H - 1) * s - 2 * p + k;
    Wo = (W - 1) * s - 2 * p + k;
    x.assign(xin, xin + static_cast<size_t>(H) * W * cin);
    std::fill(y, y + static_cast<size_t>(cout) * Ho * Wo, 0.f);
    tmp.resize(static_cast<size_t>(H) * W * cout);

    for (int kh = 0; kh < k; ++kh)
      for (int kw = 0; kw < k; ++kw) {
        const float* woff = &w.d[((static_cast<size_t>(kh) * k + kw) * cout) * cin];
        gemm_nt(x.data(), woff, tmp.data(), H * W, cout, cin, false);
        for (int hi = 0; hi < H; ++hi) {
          const int ho = hi * s - p + kh;
          if (ho < 0 || ho >= Ho) continue;
          for (int wi = 0; wi < W; ++wi) {
            const int wo = wi * s - p + kw;
            if (wo < 0 || wo >= Wo) continue;
            const float* t = &tmp[(static_cast<size_t>(hi) * W + wi) * cout];
            float* d = &y[(static_cast<size_t>(ho) * Wo + wo) * cout];
            for (int co = 0; co < cout; ++co) d[co] += t[co];
          }
        }
      }
    for (int m = 0; m < Ho * Wo; ++m) {
      float* yr = y + static_cast<size_t>(m) * cout;
      for (int co = 0; co < cout; ++co) yr[co] += b.d[co];
    }
  }

  void backward(const float* dy, float* dx) {
    for (int m = 0; m < Ho * Wo; ++m) {
      const float* dyr = dy + static_cast<size_t>(m) * cout;
      for (int co = 0; co < cout; ++co) b.g[co] += dyr[co];
    }
    if (dx) std::fill(dx, dx + static_cast<size_t>(H) * W * cin, 0.f);
    std::vector<float> dyg(static_cast<size_t>(H) * W * cout);

    for (int kh = 0; kh < k; ++kh)
      for (int kw = 0; kw < k; ++kw) {
        float* wg = &w.g[((static_cast<size_t>(kh) * k + kw) * cout) * cin];
        float* wd = &w.d[((static_cast<size_t>(kh) * k + kw) * cout) * cin];
        // Gather dy rows that this kernel tap contributes to.
        for (int hi = 0; hi < H; ++hi) {
          const int ho = hi * s - p + kh;
          for (int wi = 0; wi < W; ++wi) {
            const int wo = wi * s - p + kw;
            float* t = &dyg[(static_cast<size_t>(hi) * W + wi) * cout];
            if (ho >= 0 && ho < Ho && wo >= 0 && wo < Wo) {
              const float* d = &dy[(static_cast<size_t>(ho) * Wo + wo) * cout];
              std::memcpy(t, d, sizeof(float) * cout);
            } else {
              std::fill(t, t + cout, 0.f);
            }
          }
        }
        gemm_tn(dyg.data(), x.data(), wg, cout, cin, H * W, true);
        if (dx) gemm_nn(dyg.data(), wd, dx, H * W, cin, cout, true);
      }
  }
  void params(std::vector<Param*>& ps) {
    ps.push_back(&w);
    ps.push_back(&b);
  }
};

}  // namespace king
