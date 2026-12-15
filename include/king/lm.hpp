#pragma once
#include "king/ckpt.hpp"
#include "king/nn.hpp"

#include <string>
#include <vector>

namespace king {

struct LMBatch {
  int B = 0;
  std::vector<int> tok;      // [B][T] text ids, then image ids (K = masked)
  std::vector<int> target;   // [B][T_img] true codes
  std::vector<uint8_t> msk;  // [B][T_img] 1 = predict this slot
};

// MaskGIT-style bidirectional transformer over a text prefix followed by the
// VQ token grid.  Trained with random masks + classifier-free guidance dropout.
struct LM {
  int d = 128, layers = 4, heads = 4, hidden = 512;
  int T_img = 64, T_txt = 20, vocab = 1536, K = 1024;
  int pad_id = 259;

  Param emb_txt, emb_img, pos_txt, pos_img, head_w, head_b;
  std::vector<Block> blocks;
  LayerNorm lnf;

  // scratch
  std::vector<float> emb, himg, logits, dlogits, dhimg, dlnf, dx, dx2;
  std::vector<int> tok;

  int T() const { return T_txt + T_img; }
  void init(Rng& rng);
  void params(std::vector<CkptEntry>& out);

  // Full forward over `B` sequences; fills `tok` and `logits`.
  void forward(const int* tokens, int B);
  // Forward + CE + backward on the last forward; returns mean CE (masked only).
  float train_batch(const LMBatch& b, float cfg_drop, Rng& rng);
  // Forward + CE, no gradients (for validation).
  float eval_batch(const LMBatch& b);

  // Iterative parallel decoding.  Fills `out` with T_img codes.  `top_k`
  // restricts sampling to the k most likely codes (0 = full distribution);
  // this removes low-probability colour noise and makes the sprites crisper.
  void generate(const std::vector<int>& text_ids, int steps, float cfg,
                float temp, int top_k, Rng& rng, std::vector<int>& out);
};

}  // namespace king
