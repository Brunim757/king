#include "king/lm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <functional>

namespace king {

void LM::init(Rng& rng) {
  emb_txt.init(static_cast<size_t>(vocab) * d, 0.02f, rng, true);
  emb_img.init(static_cast<size_t>(K + 1) * d, 0.02f, rng, true);
  pos_txt.init(static_cast<size_t>(T_txt) * d, 0.01f, rng, true);
  pos_img.init(static_cast<size_t>(T_img) * d, 0.01f, rng, true);
  blocks.clear();
  blocks.resize(layers);
  for (auto& b : blocks) b.init(d, heads, hidden, rng);
  lnf.init(d, rng);
  head_w.init(static_cast<size_t>(K) * d, 0.02f, rng, true);
  head_b.init(K, 0.f, rng, false);
}

void LM::params(std::vector<CkptEntry>& out) {
  out.push_back({"emb_txt", &emb_txt});
  out.push_back({"emb_img", &emb_img});
  out.push_back({"pos_txt", &pos_txt});
  out.push_back({"pos_img", &pos_img});
  out.push_back({"head_w", &head_w});
  out.push_back({"head_b", &head_b});
  out.push_back({"lnf.g", &lnf.g});
  out.push_back({"lnf.b", &lnf.b});
  for (int i = 0; i < static_cast<int>(blocks.size()); ++i) {
    const std::string p = "b" + std::to_string(i) + ".";
    auto& b = blocks[i];
    out.push_back({p + "ln1.g", &b.ln1.g});
    out.push_back({p + "ln1.b", &b.ln1.b});
    out.push_back({p + "ln2.g", &b.ln2.g});
    out.push_back({p + "ln2.b", &b.ln2.b});
    out.push_back({p + "att.qkv.w", &b.attn.qkv.w});
    out.push_back({p + "att.qkv.b", &b.attn.qkv.b});
    out.push_back({p + "att.proj.w", &b.attn.proj.w});
    out.push_back({p + "att.proj.b", &b.attn.proj.b});
    out.push_back({p + "fc1.w", &b.mlp.fc1.w});
    out.push_back({p + "fc1.b", &b.mlp.fc1.b});
    out.push_back({p + "fc2.w", &b.mlp.fc2.w});
    out.push_back({p + "fc2.b", &b.mlp.fc2.b});
  }
}

void LM::forward(const int* tokens, int B) {
  const int T = this->T();
  const int n = B * T;
  tok.assign(tokens, tokens + static_cast<size_t>(n));
  emb.resize(static_cast<size_t>(n) * d);

  for (int b = 0; b < B; ++b)
    for (int t = 0; t < T; ++t) {
      const int id = tok[static_cast<size_t>(b) * T + t];
      float* row = &emb[(static_cast<size_t>(b) * T + t) * d];
      if (t < T_txt) {
        const float* e = &emb_txt.d[static_cast<size_t>(id) * d];
        const float* p = &pos_txt.d[static_cast<size_t>(t) * d];
        for (int i = 0; i < d; ++i) row[i] = e[i] + p[i];
      } else {
        const float* e = &emb_img.d[static_cast<size_t>(id) * d];
        const float* p = &pos_img.d[static_cast<size_t>(t - T_txt) * d];
        for (int i = 0; i < d; ++i) row[i] = e[i] + p[i];
      }
    }

  // Blocks write into dx, ping-ponging.
  dx.resize(static_cast<size_t>(n) * d);
  dx2.resize(static_cast<size_t>(n) * d);
  const float* in = emb.data();
  float* scratch[2] = {dx.data(), dx2.data()};
  for (size_t i = 0; i < blocks.size(); ++i) {
    float* out = scratch[i & 1];
    blocks[i].forward(in, out, T, B);
    in = out;
  }
  std::vector<float> normed(static_cast<size_t>(n) * d);
  lnf.forward(in, normed.data(), n);
  // Keep the final hidden states (pre-head) for backward.
  himg.resize(static_cast<size_t>(B * T_img) * d);
  for (int b = 0; b < B; ++b)
    for (int j = 0; j < T_img; ++j) {
      const float* src = &normed[(static_cast<size_t>(b) * T + T_txt + j) * d];
      float* dst = &himg[(static_cast<size_t>(b) * T_img + j) * d];
      std::memcpy(dst, src, sizeof(float) * d);
    }
  logits.resize(static_cast<size_t>(B * T_img) * K);
  gemm_nt(himg.data(), head_w.d.data(), logits.data(), B * T_img, K, d, false);
  for (int m = 0; m < B * T_img; ++m) {
    float* lr = &logits[static_cast<size_t>(m) * K];
    for (int k = 0; k < K; ++k) lr[k] += head_b.d[k];
  }
}

float LM::train_batch(const LMBatch& b, float cfg_drop, Rng& rng) {
  const int T = this->T();
  const int B = b.B;
  std::vector<int> toks(b.tok);
  if (cfg_drop > 0) {
    for (int s = 0; s < B; ++s)
      if (rng.uniform() < cfg_drop)
        for (int t = 0; t < T_txt; ++t) toks[static_cast<size_t>(s) * T + t] = pad_id;
  }
  forward(toks.data(), B);

  const int M = B * T_img;
  int cnt = 0;
  for (int m = 0; m < M; ++m)
    if (b.msk[m]) ++cnt;

  dlogits.assign(static_cast<size_t>(M) * K, 0.f);
  double ce = 0;
  for (int m = 0; m < M; ++m) {
    if (!b.msk[m]) continue;
    float* lr = &logits[static_cast<size_t>(m) * K];
    float* dr = &dlogits[static_cast<size_t>(m) * K];
    float maxv = -1e30f;
    for (int k = 0; k < K; ++k) maxv = std::max(maxv, lr[k]);
    double sum = 0;
    for (int k = 0; k < K; ++k) {
      const float e = std::exp(lr[k] - maxv);
      dr[k] = e;
      sum += e;
    }
    const float inv = static_cast<float>(1.0 / sum);
    const int tgt = b.target[m];
    for (int k = 0; k < K; ++k) dr[k] *= inv;
    ce -= std::log(std::max(1e-12f, dr[tgt]));
    const float scale = 1.f / static_cast<float>(std::max(1, cnt));
    dr[tgt] -= 1.f;
    for (int k = 0; k < K; ++k) dr[k] *= scale;
  }

  // Head backward.
  gemm_tn(dlogits.data(), himg.data(), head_w.g.data(), K, d, M, true);
  for (int m = 0; m < M; ++m) {
    const float* dr = &dlogits[static_cast<size_t>(m) * K];
    for (int k = 0; k < K; ++k) head_b.g[k] += dr[k];
  }
  dhimg.resize(static_cast<size_t>(M) * d);
  gemm_nn(dlogits.data(), head_w.d.data(), dhimg.data(), M, d, K, false);

  const int n = B * T;
  dlnf.assign(static_cast<size_t>(n) * d, 0.f);
  for (int s = 0; s < B; ++s)
    for (int j = 0; j < T_img; ++j) {
      const float* src = &dhimg[(static_cast<size_t>(s) * T_img + j) * d];
      float* dst = &dlnf[(static_cast<size_t>(s) * T + T_txt + j) * d];
      std::memcpy(dst, src, sizeof(float) * d);
    }

  float* a = dx.data();
  float* c = dx2.data();
  lnf.backward(dlnf.data(), a, n);
  for (int i = static_cast<int>(blocks.size()) - 1; i >= 0; --i) {
    blocks[i].backward(a, c, T, B);
    std::swap(a, c);
  }
  const float* demb = a;

  // Embedding + position gradients.
  for (int s = 0; s < B; ++s)
    for (int t = 0; t < T; ++t) {
      const float* g = &demb[(static_cast<size_t>(s) * T + t) * d];
      const int id = tok[static_cast<size_t>(s) * T + t];
      if (t < T_txt) {
        float* eg = &emb_txt.g[static_cast<size_t>(id) * d];
        float* pg = &pos_txt.g[static_cast<size_t>(t) * d];
        for (int i = 0; i < d; ++i) {
          eg[i] += g[i];
          pg[i] += g[i];
        }
      } else {
        float* eg = &emb_img.g[static_cast<size_t>(id) * d];
        float* pg = &pos_img.g[static_cast<size_t>(t - T_txt) * d];
        for (int i = 0; i < d; ++i) {
          eg[i] += g[i];
          pg[i] += g[i];
        }
      }
    }
  return static_cast<float>(ce / std::max(1, cnt));
}

float LM::eval_batch(const LMBatch& b) {
  forward(b.tok.data(), b.B);
  const int M = b.B * T_img;
  int cnt = 0;
  double ce = 0;
  for (int m = 0; m < M; ++m) {
    if (!b.msk[m]) continue;
    ++cnt;
    const float* lr = &logits[static_cast<size_t>(m) * K];
    float maxv = -1e30f;
    for (int k = 0; k < K; ++k) maxv = std::max(maxv, lr[k]);
    double sum = 0;
    for (int k = 0; k < K; ++k) sum += std::exp(lr[k] - maxv);
    double p = std::exp(lr[b.target[m]] - maxv) / sum;
    ce -= std::log(std::max(1e-12, p));
  }
  return static_cast<float>(ce / std::max(1, cnt));
}

void LM::generate(const std::vector<int>& text_ids, int steps, float cfg,
                  float temp, int top_k, Rng& rng, std::vector<int>& out) {
  const int T = this->T();
  const int B = 2;  // conditional + unconditional
  std::vector<int> toks(static_cast<size_t>(B) * T, pad_id);
  for (int t = 0; t < T_txt; ++t) {
    toks[static_cast<size_t>(t)] =
        t < static_cast<int>(text_ids.size()) ? text_ids[t] : pad_id;
    // second sequence (unconditional) stays PAD
  }
  for (int b = 0; b < B; ++b)
    for (int j = 0; j < T_img; ++j)
      toks[static_cast<size_t>(b) * T + T_txt + j] = K;  // masked

  out.assign(T_img, 0);
  std::vector<uint8_t> filled(T_img, 0);
  int remaining = T_img;
  std::vector<float> probs(K), sorted(K);
  struct Cand {
    float conf;
    int pos;
    int code;
  };
  std::vector<Cand> cand;
  cand.reserve(T_img);

  for (int it = 1; it <= steps; ++it) {
    forward(toks.data(), B);
    cand.clear();
    for (int j = 0; j < T_img; ++j) {
      if (filled[j]) continue;
      const float* lc = &logits[(static_cast<size_t>(j)) * K];
      const float* lu = &logits[(static_cast<size_t>(T_img + j)) * K];
      float maxv = -1e30f;
      for (int k = 0; k < K; ++k) {
        const float z = (lu[k] + cfg * (lc[k] - lu[k])) / temp;
        probs[k] = z;
        maxv = std::max(maxv, z);
      }
      for (int k = 0; k < K; ++k)
        probs[k] = std::exp(probs[k] - maxv);

      // Top-k truncation.  Codes outside the top-k are low-probability
      // interpolation noise; keeping them is what makes old samples look
      // grainy.  Ties are kept, so the effective k can be slightly larger.
      const int kk = (top_k > 0 && top_k < K) ? top_k : K;
      if (kk < K) {
        std::copy(probs.begin(), probs.end(), sorted.begin());
        std::nth_element(sorted.begin(), sorted.begin() + (kk - 1), sorted.end(),
                         std::greater<float>());
        const float thr = sorted[kk - 1];
        for (int k = 0; k < K; ++k)
          if (probs[k] < thr) probs[k] = 0.f;
      }
      double sum = 0;
      for (int k = 0; k < K; ++k) sum += probs[k];
      if (sum <= 0) sum = 1;
      const float r = rng.uniform() * static_cast<float>(sum);
      int pick = K - 1;
      float acc = 0;
      float pmax = 0;
      for (int k = 0; k < K; ++k) {
        pmax = std::max(pmax, probs[k]);
        acc += probs[k];
        if (pick == K - 1 && probs[k] > 0 && acc > r) pick = k;
      }
      if (probs[pick] <= 0)
        for (int k = K - 1; k >= 0; --k)
          if (probs[k] > 0) {
            pick = k;
            break;
          }
      // Confidence must be a probability: peak mass relative to the total,
      // not the raw exp() value, otherwise flat distributions look certain.
      cand.push_back({pmax / static_cast<float>(sum), j, pick});
    }
    std::sort(cand.begin(), cand.end(),
              [](const Cand& x, const Cand& y) { return x.conf > y.conf; });

    int keep = 0;
    if (it < steps)
      keep = static_cast<int>(std::lround(
          T_img * std::cos(0.5 * 3.14159265358979 * it / steps)));
    int unmask = remaining - keep;
    if (unmask < 1) unmask = 1;
    if (it == steps) unmask = remaining;
    if (unmask > static_cast<int>(cand.size())) unmask = static_cast<int>(cand.size());
    for (int c = 0; c < unmask; ++c) {
      const Cand& cd = cand[c];
      out[cd.pos] = cd.code;
      filled[cd.pos] = 1;
      --remaining;
      for (int b = 0; b < B; ++b)
        toks[static_cast<size_t>(b) * T + T_txt + cd.pos] = cd.code;
    }
  }
  // Safety: fill anything left.
  for (int j = 0; j < T_img; ++j)
    if (!filled[j]) out[j] = 0;
}

}  // namespace king
