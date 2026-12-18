#pragma once
#include "king/nn.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace king {

// One named parameter in a checkpoint.  The name is written to disk and checked
// on load, so a model/config mismatch fails loudly instead of silently loading
// weights into the wrong tensors.
struct CkptEntry {
  std::string name;
  Param* p;
};

namespace ckpt_detail {

inline void put_u32(std::vector<uint8_t>& b, uint32_t v) {
  for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void put_u64(std::vector<uint8_t>& b, uint64_t v) {
  for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
}
inline void put_f32(std::vector<uint8_t>& b, float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  put_u32(b, u);
}
inline void put_str(std::vector<uint8_t>& b, const std::string& s) {
  put_u32(b, static_cast<uint32_t>(s.size()));
  b.insert(b.end(), s.begin(), s.end());
}
inline void put_vec(std::vector<uint8_t>& b, const std::vector<float>& v) {
  b.reserve(b.size() + v.size() * 4);
  for (float f : v) put_f32(b, f);
}

struct Reader {
  const uint8_t* p;
  size_t n, off = 0;
  bool ok = true;

  bool has(size_t k) {
    if (!ok || off + k > n) {
      ok = false;
      return false;
    }
    return true;
  }
  uint32_t u32() {
    if (!has(4)) return 0;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<uint32_t>(p[off + i]) << (8 * i);
    off += 4;
    return v;
  }
  uint64_t u64() {
    if (!has(8)) return 0;
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[off + i]) << (8 * i);
    off += 8;
    return v;
  }
  float f32() {
    const uint32_t u = u32();
    float f;
    std::memcpy(&f, &u, 4);
    return f;
  }
  std::string str() {
    const uint32_t len = u32();
    if (!has(len)) return {};
    std::string s(reinterpret_cast<const char*>(p + off), len);
    off += len;
    return s;
  }
};

}  // namespace ckpt_detail

// Saves weights, optimizer moments (optionally) and a step counter atomically.
inline bool save_ckpt(const std::string& path, const std::vector<CkptEntry>& ps,
                      uint64_t step, const std::string& meta, bool with_opt) {
  using namespace ckpt_detail;
  std::vector<uint8_t> b;
  const char magic[] = "KINGCKPT1\n";
  b.insert(b.end(), magic, magic + 10);
  put_u32(b, with_opt ? 1u : 0u);
  put_u64(b, step);
  put_str(b, meta);
  put_u32(b, static_cast<uint32_t>(ps.size()));
  for (const auto& e : ps) {
    put_str(b, e.name);
    put_u64(b, e.p->d.size());
    put_vec(b, e.p->d);
  }
  if (with_opt) {
    for (const auto& e : ps) put_vec(b, e.p->m);
    for (const auto& e : ps) put_vec(b, e.p->v);
  }

  const std::string tmp = path + ".tmp";
  FILE* f = std::fopen(tmp.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(b.data(), 1, b.size(), f) == b.size();
  std::fclose(f);
  if (!ok) {
    std::remove(tmp.c_str());
    return false;
  }
  return std::rename(tmp.c_str(), path.c_str()) == 0;
}

inline bool load_ckpt(const std::string& path, const std::vector<CkptEntry>& ps,
                      uint64_t* step, std::string* meta, bool with_opt) {
  using namespace ckpt_detail;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  const long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (sz <= 0) {
    std::fclose(f);
    return false;
  }
  std::vector<uint8_t> b(static_cast<size_t>(sz));
  const size_t got = std::fread(b.data(), 1, b.size(), f);
  std::fclose(f);
  if (got != b.size()) return false;

  Reader r{b.data(), b.size()};
  const char magic[] = "KINGCKPT1\n";
  if (!r.has(10) || std::memcmp(r.p, magic, 10) != 0) {
    std::fprintf(stderr, "ckpt: bad magic in %s\n", path.c_str());
    return false;
  }
  r.off += 10;
  const uint32_t has_opt = r.u32();
  const uint64_t st = r.u64();
  const std::string m = r.str();
  const uint32_t n = r.u32();
  if (!r.ok || n != ps.size()) {
    std::fprintf(stderr, "ckpt: %s has %u params, model expects %zu\n",
                 path.c_str(), n, ps.size());
    return false;
  }
  for (const auto& e : ps) {
    const std::string name = r.str();
    const uint64_t cnt = r.u64();
    if (!r.ok || name != e.name || cnt != e.p->d.size()) {
      std::fprintf(stderr, "ckpt: param mismatch '%s' (%llu) vs '%s' (%zu)\n",
                   name.c_str(), static_cast<unsigned long long>(cnt), e.name.c_str(),
                   e.p->d.size());
      return false;
    }
    for (auto& v : e.p->d) v = r.f32();
    if (!r.ok) return false;
  }
  if (has_opt && with_opt) {
    for (const auto& e : ps)
      for (auto& v : e.p->m) v = r.f32();
    for (const auto& e : ps)
      for (auto& v : e.p->v) v = r.f32();
  }
  if (!r.ok) return false;
  if (step) *step = st;
  if (meta) *meta = m;
  return true;
}

// Loads only the tensors whose name AND size match.  Used to warm-start a model
// from a checkpoint with a different codebook (e.g. v4 LM from v3): the
// transformer blocks are copied, code embeddings are left fresh.  Returns the
// number of tensors copied, or -1 on a broken file.
inline int load_ckpt_partial(const std::string& path,
                             const std::vector<CkptEntry>& ps, uint64_t* step,
                             std::string* meta) {
  using namespace ckpt_detail;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return -1;
  std::fseek(f, 0, SEEK_END);
  const long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (sz <= 0) {
    std::fclose(f);
    return -1;
  }
  std::vector<uint8_t> b(static_cast<size_t>(sz));
  const size_t got = std::fread(b.data(), 1, b.size(), f);
  std::fclose(f);
  if (got != b.size()) return -1;

  Reader r{b.data(), b.size()};
  const char magic[] = "KINGCKPT1\n";
  if (!r.has(10) || std::memcmp(r.p, magic, 10) != 0) {
    std::fprintf(stderr, "ckpt: bad magic in %s\n", path.c_str());
    return -1;
  }
  r.off += 10;
  (void)r.u32();  // optimizer flag
  const uint64_t st = r.u64();
  const std::string m = r.str();
  const uint32_t n = r.u32();
  if (!r.ok) return -1;
  int copied = 0;
  for (uint32_t i = 0; i < n; ++i) {
    const std::string name = r.str();
    const uint64_t cnt = r.u64();
    if (!r.ok) return -1;
    Param* dst = nullptr;
    for (const auto& e : ps) {
      if (e.name == name && e.p->d.size() == cnt) {
        dst = e.p;
        break;
      }
    }
    if (dst) {
      for (auto& v : dst->d) v = r.f32();
      if (!r.ok) return -1;
      ++copied;
    } else {
      if (!r.has(static_cast<size_t>(cnt) * 4)) return -1;
      r.off += static_cast<size_t>(cnt) * 4;
    }
  }
  if (step) *step = st;
  if (meta) *meta = m;
  return copied;
}

// Reads only the header (step + architecture meta), without touching tensors.
// Used by the sampler to configure itself from the checkpoint instead of
// relying on command-line flags that must match the trained model.
inline bool peek_ckpt(const std::string& path, uint64_t* step, std::string* meta) {
  using namespace ckpt_detail;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  char head[10];
  if (std::fread(head, 1, 10, f) != 10 ||
      std::memcmp(head, "KINGCKPT1\n", 10) != 0) {
    std::fclose(f);
    return false;
  }
  uint32_t has_opt = 0, mlen = 0;
  uint64_t st = 0;
  if (std::fread(&has_opt, 4, 1, f) != 1 || std::fread(&st, 8, 1, f) != 1 ||
      std::fread(&mlen, 4, 1, f) != 1 || mlen > (1u << 20)) {
    std::fclose(f);
    return false;
  }
  std::string m(mlen, '\0');
  if (mlen && std::fread(&m[0], 1, mlen, f) != mlen) {
    std::fclose(f);
    return false;
  }
  std::fclose(f);
  (void)has_opt;
  if (step) *step = st;
  if (meta) *meta = m;
  return true;
}

// Looks up an integer `key=value` in a checkpoint meta string.
inline int meta_int(const std::string& meta, const std::string& key, int def) {
  const std::string needle = key + "=";
  size_t at = 0;
  while ((at = meta.find(needle, at)) != std::string::npos) {
    const bool boundary = at == 0 || meta[at - 1] == ' ';
    if (boundary) {
      const size_t v = at + needle.size();
      char* end = nullptr;
      const long n = std::strtol(meta.c_str() + v, &end, 10);
      if (end && end != meta.c_str() + v) return static_cast<int>(n);
    }
    at += needle.size();
  }
  return def;
}

}  // namespace king
