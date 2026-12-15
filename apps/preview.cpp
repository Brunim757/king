#include "king/image.hpp"
#include "king/common.hpp"

#include <cstdio>

// Small self-test: render a 32x32 RGBA pattern and write a PNG.  Used to verify
// the dependency-free PNG writer before any model exists.
int main(int argc, char** argv) {
  const char* out = king::argval(argc, argv, "--out", "/tmp/opencode/preview.png");
  king::Image img(32, 32);
  for (int y = 0; y < 32; ++y) {
    for (int x = 0; x < 32; ++x) {
      uint8_t* p = img.at(x, y);
      const bool checker = ((x / 4) + (y / 4)) & 1;
      p[0] = static_cast<uint8_t>(x * 8);
      p[1] = static_cast<uint8_t>(y * 8);
      p[2] = checker ? 200 : 40;
      p[3] = 255;
      if (x >= 12 && x < 20 && y >= 12 && y < 20) {
        p[0] = 255; p[1] = 220; p[2] = 40; p[3] = 255;
      }
    }
  }
  if (!king::save_png(out, img)) {
    std::fprintf(stderr, "failed to write %s\n", out);
    return 1;
  }
  std::printf("wrote %s (%dx%d)\n", out, img.w, img.h);
  return 0;
}
