#pragma once
#include "king/nn.hpp"
#include "king/ckpt.hpp"

#include <vector>

namespace king {

struct VQStats {
  float recon = 0.f;    // mean |rec - img| over RGBA
  float vq = 0.f;       // mean (ze - zq)^2 over latent elements
  float commit = 0.f;   // beta * vq
  int unique = 0;       // distinct codes in this image
};

// VQ-VAE tokenizer: 32x32x4 RGBA -> 8x8 grid of D-dim vectors -> K codes.
// The decoder reconstructs the sprite.  Straight-through estimator with
// codebook + commitment losses; everything is one AdamW parameter list.
struct VQVAE {
  int size = 32, in_ch = 4, enc = 64, D = 64, K = 1024, L = 8;
  bool count_hits = true;

  Conv2d e1, e2, e3;   // 32->16->8, then 3x3 projection to D
  Conv2d d1;           // 8x8 3x3
  ConvT2d d2, d3;      // 8->16->32

  Param code;               // [K, D]
  std::vector<int> hits;    // code usage counts (diagnostics / dead-code reset)
  std::vector<uint8_t> seen_buf;  // scratch for per-image unique count

  // Forward caches (one image at a time; training is per-sample).
  std::vector<float> o1, h1, o2, h2, ze;  // encoder pre-activations + latent
  std::vector<int> idx;                   // [L*L] chosen codes
  std::vector<float> zq;                  // [D, L*L] quantized latent
  std::vector<float> p1, q1, p2, q2, p3, rec;

  void init(Rng& rng);
  void params(std::vector<Param*>& ps);

  void encode(const float* img);  // fills o1..ze
  void quantize();                // fills idx, zq (nearest neighbour)
  void decode(const std::vector<float>& zq_in, std::vector<float>& out);

  // Forward + backward for one image in [-1,1]; accumulates gradients.
  VQStats train_one(const float* img, float beta);

  // Forward only, returns mean |rec - img| (no gradient accumulation).
  float eval_one(const float* img);

  // Sampling: 64 codes -> RGBA floats in [-1,1].
  void decode_codes(const std::vector<int>& codes, std::vector<float>& out);

  // exp(entropy) of the code histogram accumulated in `hits`.
  float perplexity() const;
  void reset_hits();
};

// Checkpoint entries for a VQ-VAE (names are validated on load).
std::vector<CkptEntry> vq_entries(VQVAE& m);

}  // namespace king
