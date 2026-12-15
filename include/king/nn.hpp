#pragma once
#include "king/common.hpp"

#include <algorithm>
#include <cmath>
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
// Elementwise
// ---------------------------------------------------------------------------
inline float gelu(float x) {
  return 0.5f * x * (1.f + std::erf(x * 0.70710678f));
}
inline float dgelu(float x) {
  const float c = 0.70710678f;
  const float pdf = 0.39894228f * std::exp(-0.5f * x * x);
  return 0.5f * (1.f + std::erf(x * c)) + x * pdf;
}

// y = x @ W^T + b, x:[n,in], W:[out,in]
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
    for (int r = 0; r < n; ++r) {
      const float* xr = xin + static_cast<size_t>(r) * in;
      float* yr = y + static_cast<size_t>(r) * out;
      for (int o = 0; o < out; ++o) {
        float s = b.d[o];
        const float* wr = &w.d[static_cast<size_t>(o) * in];
        for (int i = 0; i < in; ++i) s += wr[i] * xr[i];
        yr[o] = s;
      }
    }
  }
  void backward(const float* dy, float* dx, int n) {
    if (dx) std::fill(dx, dx + static_cast<size_t>(n) * in, 0.f);
    for (int r = 0; r < n; ++r) {
      const float* xr = &x[static_cast<size_t>(r) * in];
      const float* dyr = dy + static_cast<size_t>(r) * out;
      for (int o = 0; o < out; ++o) {
        const float go = dyr[o];
        if (go == 0.f) continue;
        b.g[o] += go;
        float* wg = &w.g[static_cast<size_t>(o) * in];
        const float* wr = &w.d[static_cast<size_t>(o) * in];
        for (int i = 0; i < in; ++i) {
          wg[i] += go * xr[i];
          if (dx) dx[static_cast<size_t>(r) * in + i] += wr[i] * go;
        }
      }
    }
  }
  void params(std::vector<Param*>& ps) {
    ps.push_back(&w);
    ps.push_back(&b);
  }
};

// LayerNorm over the last dim.  x:[n,d]
struct LayerNorm {
  int d = 0;
  Param g, b;
  std::vector<float> xhat;
  std::vector<float> rstd;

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
      for (int i = 0; i < d; ++i) {
        hr[i] = (xr[i] - mean) * rs;
        y[static_cast<size_t>(r) * d + i] = hr[i] * g.d[i] + b.d[i];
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

// Full (bidirectional) multi-head self-attention.  x:[T,d]
struct Attention {
  int d = 0, h = 0, hd = 0;
  Linear qkv, proj;
  std::vector<float> q, k, v, att, ctx;
  int T = 0;

  void init(int d_, int h_, Rng& rng) {
    d = d_;
    h = h_;
    hd = d / h;
    qkv.init(d, 3 * d, rng);
    proj.init(d, d, rng);
  }
  void forward(const float* x, float* y, int T_) {
    T = T_;
    std::vector<float> qkv_out(static_cast<size_t>(T) * 3 * d);
    qkv.forward(x, qkv_out.data(), T);
    q.resize(static_cast<size_t>(T) * d);
    k.resize(static_cast<size_t>(T) * d);
    v.resize(static_cast<size_t>(T) * d);
    for (int t = 0; t < T; ++t) {
      for (int i = 0; i < d; ++i) {
        q[static_cast<size_t>(t) * d + i] = qkv_out[static_cast<size_t>(t) * 3 * d + i];
        k[static_cast<size_t>(t) * d + i] = qkv_out[static_cast<size_t>(t) * 3 * d + d + i];
        v[static_cast<size_t>(t) * d + i] = qkv_out[static_cast<size_t>(t) * 3 * d + 2 * d + i];
      }
    }
    att.assign(static_cast<size_t>(h) * T * T, 0.f);
    ctx.assign(static_cast<size_t>(T) * d, 0.f);
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    for (int hh = 0; hh < h; ++hh) {
      for (int t = 0; t < T; ++t) {
        float* ar = &att[(static_cast<size_t>(hh) * T + t) * T];
        float maxv = -1e30f;
        for (int s = 0; s < T; ++s) {
          float dot = 0;
          for (int i = 0; i < hd; ++i)
            dot += q[static_cast<size_t>(t) * d + hh * hd + i] *
                   k[static_cast<size_t>(s) * d + hh * hd + i];
          ar[s] = dot * scale;
          maxv = std::max(maxv, ar[s]);
        }
        float sum = 0;
        for (int s = 0; s < T; ++s) {
          ar[s] = std::exp(ar[s] - maxv);
          sum += ar[s];
        }
        const float inv = 1.f / sum;
        for (int s = 0; s < T; ++s) ar[s] *= inv;
      }
      for (int t = 0; t < T; ++t)
        for (int i = 0; i < hd; ++i) {
          float acc = 0;
          for (int s = 0; s < T; ++s)
            acc += att[(static_cast<size_t>(hh) * T + t) * T + s] *
                   v[static_cast<size_t>(s) * d + hh * hd + i];
          ctx[static_cast<size_t>(t) * d + hh * hd + i] = acc;
        }
    }
    proj.forward(ctx.data(), y, T);
  }
  void backward(const float* dy, float* dx, int T_) {
    T = T_;
    std::vector<float> dctx(static_cast<size_t>(T) * d);
    proj.backward(dy, dctx.data(), T);
    std::vector<float> dq(static_cast<size_t>(T) * d, 0.f);
    std::vector<float> dk(static_cast<size_t>(T) * d, 0.f);
    std::vector<float> dv(static_cast<size_t>(T) * d, 0.f);
    const float scale = 1.f / std::sqrt(static_cast<float>(hd));
    for (int hh = 0; hh < h; ++hh) {
      for (int t = 0; t < T; ++t) {
        const float* ar = &att[(static_cast<size_t>(hh) * T + t) * T];
        // dAtt[t,s] = sum_i dctx[t,i] * V[s,i]
        std::vector<float> datt(T, 0.f);
        for (int s = 0; s < T; ++s) {
          float acc = 0;
          for (int i = 0; i < hd; ++i)
            acc += dctx[static_cast<size_t>(t) * d + hh * hd + i] *
                   v[static_cast<size_t>(s) * d + hh * hd + i];
          datt[s] = acc;
        }
        float dot = 0;
        for (int s = 0; s < T; ++s) dot += ar[s] * datt[s];
        for (int s = 0; s < T; ++s) {
          const float ds = ar[s] * (datt[s] - dot) * scale;
          for (int i = 0; i < hd; ++i) {
            dq[static_cast<size_t>(t) * d + hh * hd + i] +=
                ds * k[static_cast<size_t>(s) * d + hh * hd + i];
            dk[static_cast<size_t>(s) * d + hh * hd + i] +=
                ds * q[static_cast<size_t>(t) * d + hh * hd + i];
          }
        }
        for (int s = 0; s < T; ++s)
          for (int i = 0; i < hd; ++i)
            dv[static_cast<size_t>(s) * d + hh * hd + i] +=
                ar[s] * dctx[static_cast<size_t>(t) * d + hh * hd + i];
      }
    }
    std::vector<float> dqkv(static_cast<size_t>(T) * 3 * d, 0.f);
    for (int t = 0; t < T; ++t) {
      for (int i = 0; i < d; ++i) {
        dqkv[static_cast<size_t>(t) * 3 * d + i] = dq[static_cast<size_t>(t) * d + i];
        dqkv[static_cast<size_t>(t) * 3 * d + d + i] = dk[static_cast<size_t>(t) * d + i];
        dqkv[static_cast<size_t>(t) * 3 * d + 2 * d + i] = dv[static_cast<size_t>(t) * d + i];
      }
    }
    qkv.backward(dqkv.data(), dx, T);
  }
  void params(std::vector<Param*>& ps) {
    qkv.params(ps);
    proj.params(ps);
  }
};

// GELU MLP: d -> hidden -> d
struct MLP {
  Linear fc1, fc2;
  std::vector<float> hid, pre;

  void init(int d, int hidden, Rng& rng) {
    fc1.init(d, hidden, rng);
    fc2.init(hidden, d, rng);
  }
  void forward(const float* x, float* y, int n) {
    pre.resize(static_cast<size_t>(n) * fc1.out);
    hid.resize(static_cast<size_t>(n) * fc1.out);
    fc1.forward(x, pre.data(), n);
    for (size_t i = 0; i < hid.size(); ++i) hid[i] = gelu(pre[i]);
    fc2.forward(hid.data(), y, n);
  }
  void backward(const float* dy, float* dx, int n) {
    std::vector<float> dhid(static_cast<size_t>(n) * fc2.in);
    fc2.backward(dy, dhid.data(), n);
    for (size_t i = 0; i < dhid.size(); ++i) dhid[i] *= dgelu(pre[i]);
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
  void forward(const float* x, float* y, int T) {
    h1.resize(static_cast<size_t>(T) * attn.d);
    a.resize(static_cast<size_t>(T) * attn.d);
    h2.resize(static_cast<size_t>(T) * attn.d);
    m.resize(static_cast<size_t>(T) * attn.d);
    ln1.forward(x, h1.data(), T);
    attn.forward(h1.data(), a.data(), T);
    for (int i = 0; i < T * attn.d; ++i) h2[i] = x[i] + a[i];
    ln2.forward(h2.data(), m.data(), T);
    mlp.forward(m.data(), y, T);
    for (int i = 0; i < T * attn.d; ++i) y[i] += h2[i];
  }
  void backward(const float* dy, float* dx, int T) {
    // y = h2 + mlp(ln2(h2)); h2 = x + attn(ln1(x))
    std::vector<float> dh2(dy, dy + static_cast<size_t>(T) * attn.d);
    std::vector<float> dln2(static_cast<size_t>(T) * attn.d);
    mlp.backward(dy, dln2.data(), T);
    std::vector<float> dh2b(static_cast<size_t>(T) * attn.d);
    ln2.backward(dln2.data(), dh2b.data(), T);
    for (int i = 0; i < T * attn.d; ++i) dh2[i] += dh2b[i];
    std::vector<float> dln1(static_cast<size_t>(T) * attn.d);
    std::vector<float> dattn(static_cast<size_t>(T) * attn.d);
    attn.backward(dh2.data(), dattn.data(), T);
    ln1.backward(dattn.data(), dln1.data(), T);
    for (int i = 0; i < T * attn.d; ++i) dx[i] = dh2[i] + dln1[i];
  }
  void params(std::vector<Param*>& ps) {
    ln1.params(ps);
    attn.params(ps);
    ln2.params(ps);
    mlp.params(ps);
  }
};

// ---------------------------------------------------------------------------
// Convolutions (per-sample; gradients accumulate)
// ---------------------------------------------------------------------------
struct Conv2d {
  int cin = 0, cout = 0, k = 0, s = 1, p = 0;
  int H = 0, W = 0, Ho = 0, Wo = 0;
  Param w, b;
  std::vector<float> x;

  void init(int cin_, int cout_, int k_, int s_, int p_, Rng& rng) {
    cin = cin_; cout = cout_; k = k_; s = s_; p = p_;
    const float std = 1.f / std::sqrt(static_cast<float>(cin * k * k));
    w.init(static_cast<size_t>(cout) * cin * k * k, std, rng, true);
    b.init(cout, 0.f, rng, false);
  }
  void forward(const float* xin, int H_, int W_, float* y) {
    H = H_; W = W_;
    Ho = (H + 2 * p - k) / s + 1;
    Wo = (W + 2 * p - k) / s + 1;
    x.assign(xin, xin + static_cast<size_t>(cin) * H * W);
    for (int co = 0; co < cout; ++co) {
      const float* wc = &w.d[static_cast<size_t>(co) * cin * k * k];
      for (int ho = 0; ho < Ho; ++ho)
        for (int wo = 0; wo < Wo; ++wo) {
          float acc = b.d[co];
          for (int ci = 0; ci < cin; ++ci) {
            const float* xc = &x[static_cast<size_t>(ci) * H * W];
            const float* wci = &wc[static_cast<size_t>(ci) * k * k];
            for (int kh = 0; kh < k; ++kh)
              for (int kw = 0; kw < k; ++kw) {
                const int hi = ho * s - p + kh;
                const int wi = wo * s - p + kw;
                if (hi >= 0 && hi < H && wi >= 0 && wi < W)
                  acc += xc[hi * W + wi] * wci[kh * k + kw];
              }
          }
          y[(static_cast<size_t>(co) * Ho + ho) * Wo + wo] = acc;
        }
    }
  }
  void backward(const float* dy, float* dx) {
    if (dx) std::fill(dx, dx + static_cast<size_t>(cin) * H * W, 0.f);
    for (int co = 0; co < cout; ++co) {
      float* wc = &w.g[static_cast<size_t>(co) * cin * k * k];
      for (int ho = 0; ho < Ho; ++ho)
        for (int wo = 0; wo < Wo; ++wo) {
          const float go = dy[(static_cast<size_t>(co) * Ho + ho) * Wo + wo];
          if (go == 0.f) continue;
          b.g[co] += go;
          for (int ci = 0; ci < cin; ++ci) {
            const float* xc = &x[static_cast<size_t>(ci) * H * W];
            float* wci = &wc[static_cast<size_t>(ci) * k * k];
            for (int kh = 0; kh < k; ++kh)
              for (int kw = 0; kw < k; ++kw) {
                const int hi = ho * s - p + kh;
                const int wi = wo * s - p + kw;
                if (hi >= 0 && hi < H && wi >= 0 && wi < W) {
                  wci[kh * k + kw] += go * xc[hi * W + wi];
                  if (dx) {
                    const float* wci_d = &w.d[static_cast<size_t>(co) * cin * k * k +
                                              static_cast<size_t>(ci) * k * k];
                    dx[(static_cast<size_t>(ci) * H + hi) * W + wi] +=
                        go * wci_d[kh * k + kw];
                  }
                }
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

// Transposed conv.  weight:[cin,cout,k,k]
struct ConvT2d {
  int cin = 0, cout = 0, k = 0, s = 1, p = 0;
  int H = 0, W = 0, Ho = 0, Wo = 0;
  Param w, b;
  std::vector<float> x;

  void init(int cin_, int cout_, int k_, int s_, int p_, Rng& rng) {
    cin = cin_; cout = cout_; k = k_; s = s_; p = p_;
    const float std = 1.f / std::sqrt(static_cast<float>(cin * k * k));
    w.init(static_cast<size_t>(cin) * cout * k * k, std, rng, true);
    b.init(cout, 0.f, rng, false);
  }
  void forward(const float* xin, int H_, int W_, float* y) {
    H = H_; W = W_;
    Ho = (H - 1) * s - 2 * p + k;
    Wo = (W - 1) * s - 2 * p + k;
    x.assign(xin, xin + static_cast<size_t>(cin) * H * W);
    std::fill(y, y + static_cast<size_t>(cout) * Ho * Wo, 0.f);
    for (int ci = 0; ci < cin; ++ci)
      for (int hi = 0; hi < H; ++hi)
        for (int wi = 0; wi < W; ++wi) {
          const float xv = x[(static_cast<size_t>(ci) * H + hi) * W + wi];
          for (int co = 0; co < cout; ++co) {
            const float* wc = &w.d[((static_cast<size_t>(ci) * cout + co) * k + 0) * k];
            for (int kh = 0; kh < k; ++kh)
              for (int kw = 0; kw < k; ++kw) {
                const int ho = hi * s - p + kh;
                const int wo = wi * s - p + kw;
                if (ho >= 0 && ho < Ho && wo >= 0 && wo < Wo)
                  y[(static_cast<size_t>(co) * Ho + ho) * Wo + wo] +=
                      xv * wc[kh * k + kw];
              }
          }
        }
    for (int co = 0; co < cout; ++co)
      for (int i = 0; i < Ho * Wo; ++i)
        y[static_cast<size_t>(co) * Ho * Wo + i] += b.d[co];
  }
  void backward(const float* dy, float* dx) {
    if (dx) std::fill(dx, dx + static_cast<size_t>(cin) * H * W, 0.f);
    for (int co = 0; co < cout; ++co) {
      float gb = 0;
      for (int i = 0; i < Ho * Wo; ++i) gb += dy[static_cast<size_t>(co) * Ho * Wo + i];
      b.g[co] += gb;
    }
    for (int ci = 0; ci < cin; ++ci)
      for (int hi = 0; hi < H; ++hi)
        for (int wi = 0; wi < W; ++wi) {
          const float xv = x[(static_cast<size_t>(ci) * H + hi) * W + wi];
          float dxv = 0;
          for (int co = 0; co < cout; ++co) {
            float* wc = &w.g[((static_cast<size_t>(ci) * cout + co) * k + 0) * k];
            const float* wd = &w.d[((static_cast<size_t>(ci) * cout + co) * k + 0) * k];
            for (int kh = 0; kh < k; ++kh)
              for (int kw = 0; kw < k; ++kw) {
                const int ho = hi * s - p + kh;
                const int wo = wi * s - p + kw;
                if (ho >= 0 && ho < Ho && wo >= 0 && wo < Wo) {
                  const float go = dy[(static_cast<size_t>(co) * Ho + ho) * Wo + wo];
                  wc[kh * k + kw] += xv * go;
                  dxv += wd[kh * k + kw] * go;
                }
              }
          }
          if (dx) dx[(static_cast<size_t>(ci) * H + hi) * W + wi] += dxv;
        }
  }
  void params(std::vector<Param*>& ps) {
    ps.push_back(&w);
    ps.push_back(&b);
  }
};

}  // namespace king
