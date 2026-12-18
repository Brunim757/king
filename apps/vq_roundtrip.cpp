#include "king/ckpt.hpp"
#include "king/common.hpp"
#include "king/image.hpp"
#include "king/vq.hpp"

#include <cmath>
#include <cstdio>
#include <set>
#include <vector>

// Round-trip a raw 32x32 RGBA file through the VQ tokenizer and write a
// top (original) / bottom (reconstruction) contact sheet.
//
//   king_vq_roundtrip --raw sprites.raw --vq runs/vq.bin --out rt.png
using namespace king;

int main(int argc, char** argv) {
  const char* rawpath = argval(argc, argv, "--raw", "");
  const char* vqpath = argval(argc, argv, "--vq", "runs/vq.bin");
  const char* out = argval(argc, argv, "--out", "/tmp/opencode/rt.png");
  const int limit = argi(argc, argv, "--limit", 8);
  const int scale = argi(argc, argv, "--scale", 6);
  const int quant = argi(argc, argv, "--quant", 0);
  if (!*rawpath) {
    std::fprintf(stderr, "usage: %s --raw sprites.raw --vq runs/vq.bin --out rt.png\n",
                 argv[0]);
    return 1;
  }

  Rng rng(1);
  VQVAE vq;
  uint64_t step = 0;
  std::string meta;
  if (!peek_ckpt(vqpath, &step, &meta)) {
    std::fprintf(stderr, "cannot read %s\n", vqpath);
    return 1;
  }
  vq.enc = meta_int(meta, "enc", 64);
  vq.D = meta_int(meta, "D", 64);
  vq.K = meta_int(meta, "K", 1024);
  vq.init(rng);
  if (!load_ckpt(vqpath, vq_entries(vq), &step, &meta, false)) {
    std::fprintf(stderr, "cannot load %s\n", vqpath);
    return 1;
  }
  std::printf("vq step %llu (%s)\n", static_cast<unsigned long long>(step), meta.c_str());
  vq.count_hits = false;

  FILE* f = std::fopen(rawpath, "rb");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", rawpath);
    return 1;
  }
  std::fseek(f, 0, SEEK_END);
  const long bytes = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  const size_t stride = 32u * 32u * 4u;
  int n = static_cast<int>(bytes / static_cast<long>(stride));
  if (limit > 0 && n > limit) n = limit;
  std::vector<uint8_t> raw(static_cast<size_t>(n) * stride);
  if (std::fread(raw.data(), 1, raw.size(), f) != raw.size()) return 1;
  std::fclose(f);

  std::vector<Image> orig(n), recon(n);
  double l1sum = 0;
  std::set<int> global_codes;
  for (int k = 0; k < n; ++k) {
    std::vector<float> img(stride);
    for (size_t i = 0; i < stride; ++i) {
      img[i] = raw[static_cast<size_t>(k) * stride + i] / 127.5f - 1.f;
    }
    vq.encode(img.data());
    vq.quantize();
    std::vector<float> r;
    vq.decode(vq.zq, r);
    double l1 = 0;
    for (size_t i = 0; i < stride; ++i) l1 += std::fabs(r[i] - img[i]);
    l1 /= stride;
    l1sum += l1;
    orig[k] = rgba_from_floats(img, 32, 32, 128);
    recon[k] = rgba_from_floats(r, 32, 32, 128);
    if (quant > 0) {
      quantize_rgba(orig[k], quant);
      quantize_rgba(recon[k], quant);
    }
    std::set<int> uniq(vq.idx.begin(), vq.idx.end());
    global_codes.insert(vq.idx.begin(), vq.idx.end());
    std::printf("img %d | L1 %.4f | uniq %zu | global %zu | codes", k, l1,
                uniq.size(), global_codes.size());
    for (int j = 0; j < 8; ++j) std::printf(" %d", vq.idx[j]);
    std::printf(" ...\n");
  }
  std::printf("mean L1 %.4f | distinct codes %zu/%d over %d sprites\n", l1sum / n,
              global_codes.size(), vq.K, n);

  Image sheet(n * 32, 64);
  for (int k = 0; k < n; ++k) {
    for (int y = 0; y < 32; ++y) {
      for (int x = 0; x < 32; ++x) {
        const uint8_t* a = orig[k].at(x, y);
        uint8_t* d = sheet.at(k * 32 + x, y);
        for (int c = 0; c < 4; ++c) d[c] = a[c];
        const uint8_t* b = recon[k].at(x, y);
        uint8_t* e = sheet.at(k * 32 + x, 32 + y);
        for (int c = 0; c < 4; ++c) e[c] = b[c];
      }
    }
  }
  Image big(sheet.w * scale, sheet.h * scale);
  for (int y = 0; y < big.h; ++y) {
    for (int x = 0; x < big.w; ++x) {
      const uint8_t* s = sheet.at(x / scale, y / scale);
      uint8_t* d = big.at(x, y);
      for (int c = 0; c < 4; ++c) d[c] = s[c];
    }
  }
  if (!save_png(out, big)) {
    std::fprintf(stderr, "failed to write %s\n", out);
    return 1;
  }
  std::printf("wrote %s (%dx%d)\n", out, big.w, big.h);
  return 0;
}