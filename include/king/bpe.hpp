#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace king {

// Byte-level BPE.  Works on raw UTF-8 bytes, so any language/label is
// representable (no <unk>).  Words carry their leading space, GPT-2 style, so
// merges never cross word boundaries.
//
// Token ids: 0..255 = raw bytes, 256 = [MASK], 257 = [BOS], 258 = [EOS],
// 259 = [PAD], 260.. = learned merges.
struct Bpe {
  static constexpr int MASK = 256;
  static constexpr int BOS = 257;
  static constexpr int EOS = 258;
  static constexpr int PAD = 259;
  static constexpr int BASE = 260;

  int vocab_size = BASE;
  std::vector<std::pair<int, int>> merges;  // in merge order

  std::unordered_map<uint64_t, int> rank;      // pair -> merge order
  std::unordered_map<uint64_t, int> merged_id; // pair -> new token id

  bool train(const std::vector<std::string>& captions, int target_vocab);
  bool save(const std::string& path) const;
  bool load(const std::string& path);

  // Encodes one caption (no BOS/EOS); word boundaries preserved.
  std::vector<int> encode(const std::string& text) const;

  // Fixes the prefix to exactly `len` ids: [BOS] text... [EOS] [PAD]...
  std::vector<int> prefix(const std::string& text, int len) const;

  static uint64_t key(int a, int b) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(a)) << 32) |
           static_cast<uint32_t>(b);
  }
};

// Lowercases ASCII, collapses whitespace, trims.
std::string normalize_text(const std::string& s);

}  // namespace king
