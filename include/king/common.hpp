#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <chrono>

namespace king {

inline double now_s() {
  return std::chrono::duration<double>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// xorshift128+ — fast, deterministic, good enough for training noise.
struct Rng {
  uint64_t s0, s1;
  explicit Rng(uint64_t seed = 1337) {
    s0 = seed * 6364136223846793005ull + 1442695040888963407ull;
    s1 = s0 ^ 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < 8; ++i) next();
  }
  uint64_t next() {
    uint64_t x = s0, y = s1;
    s0 = y;
    x ^= x << 23;
    s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
    return s1 + y;
  }
  float uniform() { return (next() >> 40) * (1.0f / 16777216.0f); }
  float normal() {
    float u1 = uniform() + 1e-7f, u2 = uniform();
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853f * u2);
  }
  int randint(int n) { return static_cast<int>(next() % static_cast<uint64_t>(n)); }
};

inline const char* argval(int argc, char** argv, const char* key, const char* def) {
  const size_t kl = std::strlen(key);
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], key) == 0 && i + 1 < argc) return argv[i + 1];
    if (std::strncmp(argv[i], key, kl) == 0 && argv[i][kl] == '=') return argv[i] + kl + 1;
  }
  return def;
}
inline int argi(int argc, char** argv, const char* key, int def) {
  const char* v = argval(argc, argv, key, nullptr);
  return v ? std::atoi(v) : def;
}
inline double argf(int argc, char** argv, const char* key, double def) {
  const char* v = argval(argc, argv, key, nullptr);
  return v ? std::atof(v) : def;
}
inline bool flag(int argc, char** argv, const char* key) {
  for (int i = 1; i < argc; ++i)
    if (std::strcmp(argv[i], key) == 0) return true;
  return false;
}

}  // namespace king
