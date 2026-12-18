#include "king/vq.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace king {

void VQVAE::init(Rng& rng) {
  const int H1 = size / 2, H2 = size / 4;
  L = H2;
  e1.init(in_ch, enc, 4, 2, 1, rng);  // 32 -> 16
  e2.init(enc, enc, 4, 2, 1, rng);    // 16 -> 8
  e3.init(enc, D, 3, 1, 1, rng);      // 8 -> 8, D channels
  d1.init(D, enc, 3, 1, 1, rng);
  d2.init(enc, enc, 4, 2, 1, rng);    // 8 -> 16
  d3.init(enc, enc, 4, 2, 1, rng);    // 16 -> 32
  d4.init(enc, in_ch, 3, 1, 1, rng);  // 32 -> 32, rgb
  // Codes live in the same space as encoder outputs.  They are updated by EMA
  // (see train_one) and checkpointed like any other tensor.
  code.init(static_cast<size_t>(K) * D, 2.f / std::sqrt(static_cast<float>(D)),
            rng, false);
  code_n.init(K, 0.f, rng, false);
  code_m.init(static_cast<size_t>(K) * D, 0.f, rng, false);
  hits.assign(K, 0);
  seen_buf.assign(K, 0);
  (void)H1;
  (void)H2;
}

void VQVAE::params(std::vector<Param*>& ps) {
  e1.params(ps);
  e2.params(ps);
  e3.params(ps);
  d1.params(ps);
  d2.params(ps);
  d3.params(ps);
  d4.params(ps);
  // `code` is not here on purpose: train_one updates it by EMA, and feeding it
  // to AdamW is what collapsed the v3 codebook.
}

void VQVAE::encode(const float* img) {
  const int H1 = size / 2, H2 = size / 4;
  o1.resize(static_cast<size_t>(enc) * H1 * H1);
  h1.resize(o1.size());
  o2.resize(static_cast<size_t>(enc) * H2 * H2);
  h2.resize(o2.size());
  ze.resize(static_cast<size_t>(D) * H2 * H2);

  e1.forward(img, size, size, o1.data());
  for (size_t i = 0; i < o1.size(); ++i) h1[i] = relu(o1[i]);
  e2.forward(h1.data(), H1, H1, o2.data());
  for (size_t i = 0; i < o2.size(); ++i) h2[i] = relu(o2[i]);
  e3.forward(h2.data(), H2, H2, ze.data());
}

void VQVAE::quantize() {
  const int P = L * L;
  idx.assign(P, 0);
  zq.assign(static_cast<size_t>(D) * P, 0.f);
  for (int p = 0; p < P; ++p) {
    const float* zp = &ze[static_cast<size_t>(p) * D];
    int best = 0;
    float best_d = 1e30f;
    for (int k = 0; k < K; ++k) {
      const float* ck = &code.d[static_cast<size_t>(k) * D];
      float d = 0.f;
      for (int c = 0; c < D; ++c) {
        const float t = zp[c] - ck[c];
        d += t * t;
      }
      if (d < best_d) {
        best_d = d;
        best = k;
      }
    }
    idx[p] = best;
    if (count_hits) ++hits[best];
    const float* ck = &code.d[static_cast<size_t>(best) * D];
    for (int c = 0; c < D; ++c) zq[static_cast<size_t>(p) * D + c] = ck[c];
  }
}

void VQVAE::decode(const std::vector<float>& zq_in, std::vector<float>& out) {
  const int H1 = size / 2, H2 = size / 4;
  p1.resize(static_cast<size_t>(enc) * H2 * H2);
  q1.resize(p1.size());
  p2.resize(static_cast<size_t>(enc) * H1 * H1);
  q2.resize(p2.size());
  p3.resize(static_cast<size_t>(enc) * size * size);
  q3.resize(p3.size());
  p4.resize(static_cast<size_t>(in_ch) * size * size);
  rec.resize(p4.size());

  d1.forward(zq_in.data(), H2, H2, p1.data());
  for (size_t i = 0; i < p1.size(); ++i) q1[i] = relu(p1[i]);
  d2.forward(q1.data(), H2, H2, p2.data());
  for (size_t i = 0; i < p2.size(); ++i) q2[i] = relu(p2[i]);
  d3.forward(q2.data(), H1, H1, p3.data());
  for (size_t i = 0; i < p3.size(); ++i) q3[i] = relu(p3[i]);
  d4.forward(q3.data(), size, size, p4.data());
  for (size_t i = 0; i < p4.size(); ++i) rec[i] = std::tanh(p4[i]);
  out = rec;
}

VQStats VQVAE::train_one(const float* img, float beta) {
  const int P = L * L;
  const int Nz = P * D;
  const float Npix = static_cast<float>(in_ch) * size * size;

  encode(img);
  quantize();
  decode(zq, rec);

  VQStats st;

  // L1 reconstruction.  d|e|/de = sign(e); then through tanh.
  //
  // The corpus has a transparent background: those pixels store rgb = -1, so
  // an unmasked loss is minimised by painting *everything* -1.  tanh then
  // saturates (|t| -> 1, derivative -> 0) and the rgb channels never recover:
  // the decoder learns a perfect alpha silhouette and solid black sprites.
  // Only opaque pixels count for rgb; alpha is scored everywhere.
  std::vector<float> dp4(rec.size());
  double l1 = 0, wsum = 0;
  for (size_t i = 0; i < rec.size(); ++i) {
    const float t = rec[i];
    const float e = t - img[i];
    float wgt = 1.f;
    if ((i & 3u) != 3u && img[(i / 4) * 4 + 3] <= 0.f) wgt = 0.f;
    l1 += wgt * std::fabs(e);
    wsum += wgt;
    const float s = e > 0.f ? 1.f : (e < 0.f ? -1.f : 0.f);
    dp4[i] = s * (1.f - t * t) * wgt / Npix;
  }
  st.recon = static_cast<float>(l1 / std::max(1.0, wsum));

  std::vector<float> dd3, dd2, dd1, dzq;
  dd3.resize(p3.size());
  d4.backward(dp4.data(), dd3.data());
  for (size_t i = 0; i < dd3.size(); ++i) dd3[i] *= drelu(p3[i]);
  dd2.resize(p2.size());
  d3.backward(dd3.data(), dd2.data());
  for (size_t i = 0; i < dd2.size(); ++i) dd2[i] *= drelu(p2[i]);
  dd1.resize(p1.size());
  d2.backward(dd2.data(), dd1.data());
  for (size_t i = 0; i < dd1.size(); ++i) dd1[i] *= drelu(p1[i]);
  dzq.resize(ze.size());
  d1.backward(dd1.data(), dzq.data());

  // Quantization: straight-through to the encoder, EMA towards the encoder
  // cluster means for the codebook (there is no codebook gradient at all).
  // The commitment term uses zq (the code each position was actually
  // quantized to, snapshotted in quantize()) so it does not see the codebook
  // move under its feet during this pass.
  std::vector<float> dze(ze.size());
  const float beta2 = 2.f * beta / static_cast<float>(Nz);
  double vq_sum = 0;
  for (int p = 0; p < P; ++p) {
    for (int c = 0; c < D; ++c) {
      const size_t at = static_cast<size_t>(p) * D + c;
      const float diff = ze[at] - zq[at];
      vq_sum += static_cast<double>(diff) * diff;
      dze[at] = dzq[at] + beta2 * diff;
    }
  }
  // Codebook EMA: one update per distinct code used by this image, weighted by
  // how many positions chose it (standard VQ-VAE EMA with decay per image).
  const float decay = ema_decay;
  std::vector<float> sum(D, 0.f);
  for (int p = 0; p < P; ++p) {
    const int k = idx[p];
    bool seen = false;
    for (int q = 0; q < p; ++q)
      if (idx[q] == k) {
        seen = true;
        break;
      }
    if (seen) continue;
    int cnt = 0;
    for (int c = 0; c < D; ++c) sum[c] = 0.f;
    for (int q = p; q < P; ++q) {
      if (idx[q] != k) continue;
      ++cnt;
      for (int c = 0; c < D; ++c)
        sum[c] += ze[static_cast<size_t>(q) * D + c];
    }
    float* nk = &code_n.d[k];
    *nk = *nk * decay + (1.f - decay) * static_cast<float>(cnt);
    float* mk = &code_m.d[static_cast<size_t>(k) * D];
    float* ck = &code.d[static_cast<size_t>(k) * D];
    const float inv = 1.f / (*nk + 1e-6f);
    for (int c = 0; c < D; ++c) {
      mk[c] = mk[c] * decay + (1.f - decay) * sum[c];
      ck[c] = mk[c] * inv;
    }
  }
  st.vq = static_cast<float>(vq_sum / Nz);
  st.commit = beta * st.vq;

  std::vector<float> dh2(h2.size()), dh1(h1.size());
  e3.backward(dze.data(), dh2.data());
  for (size_t i = 0; i < dh2.size(); ++i) dh2[i] *= drelu(o2[i]);
  e2.backward(dh2.data(), dh1.data());
  for (size_t i = 0; i < dh1.size(); ++i) dh1[i] *= drelu(o1[i]);
  e1.backward(dh1.data(), nullptr);

  st.unique = 0;
  std::fill(seen_buf.begin(), seen_buf.end(), 0);
  for (int p = 0; p < P; ++p)
    if (!seen_buf[idx[p]]) {
      seen_buf[idx[p]] = 1;
      ++st.unique;
    }
  return st;
}

float VQVAE::eval_one(const float* img) {
  const bool ch = count_hits;
  count_hits = false;
  encode(img);
  quantize();
  decode(zq, rec);
  count_hits = ch;
  double l1 = 0;
  for (size_t i = 0; i < rec.size(); ++i) l1 += std::fabs(rec[i] - img[i]);
  return static_cast<float>(l1 / rec.size());
}

void VQVAE::decode_codes(const std::vector<int>& codes, std::vector<float>& out) {
  const int P = L * L;
  std::vector<float> z(static_cast<size_t>(D) * P, 0.f);
  for (int p = 0; p < P && p < static_cast<int>(codes.size()); ++p) {
    const int k = codes[p] < 0 ? 0 : (codes[p] >= K ? K - 1 : codes[p]);
    const float* ck = &code.d[static_cast<size_t>(k) * D];
    for (int c = 0; c < D; ++c) z[static_cast<size_t>(p) * D + c] = ck[c];
  }
  decode(z, out);
}

float VQVAE::perplexity() const {
  double sum = 0;
  for (int h : hits) sum += h;
  if (sum <= 0) return 0.f;
  double ent = 0;
  for (int h : hits)
    if (h > 0) {
      const double p = h / sum;
      ent -= p * std::log(p);
    }
  return static_cast<float>(std::exp(ent));
}

void VQVAE::reset_hits() { std::fill(hits.begin(), hits.end(), 0); }

std::vector<CkptEntry> vq_entries(VQVAE& m) {
  return {
      {"e1.w", &m.e1.w}, {"e1.b", &m.e1.b}, {"e2.w", &m.e2.w},
      {"e2.b", &m.e2.b}, {"e3.w", &m.e3.w}, {"e3.b", &m.e3.b},
      {"d1.w", &m.d1.w}, {"d1.b", &m.d1.b}, {"d2.w", &m.d2.w},
      {"d2.b", &m.d2.b}, {"d3.w", &m.d3.w}, {"d3.b", &m.d3.b},
      {"d4.w", &m.d4.w}, {"d4.b", &m.d4.b}, {"code", &m.code},
      {"code_n", &m.code_n}, {"code_m", &m.code_m},
  };
}

}  // namespace king
