#pragma once
#include <cstdint>
#include <string>
#include <vector>

namespace king {

// 8-bit RGBA image.  Sprites are square (32x32 in v1); keeping w/h explicit so
// the same type can carry previews or dataset contact sheets.
struct Image {
  int w = 0, h = 0;
  std::vector<uint8_t> px;  // RGBA, row-major

  Image() = default;
  Image(int w_, int h_) : w(w_), h(h_), px(static_cast<size_t>(w_) * h_ * 4, 0) {}

  uint8_t* at(int x, int y) { return &px[(static_cast<size_t>(y) * w + x) * 4]; }
  const uint8_t* at(int x, int y) const {
    return &px[(static_cast<size_t>(y) * w + x) * 4];
  }
};

// Minimal PNG writer (RGBA8, no external deps).  Uses stored deflate blocks so
// there is no zlib dependency; files are larger than optimal but valid and the
// sampler can write sprites directly.
bool save_png(const std::string& path, const Image& img);

// Read a raw RGBA buffer produced by scripts/fetch_data.py.
bool load_raw_rgba(const std::string& path, int w, int h, Image& img);

// Convert a float RGBA buffer in [-1,1] (model output) to 8-bit RGBA.  Pixel
// art uses hard alpha, so alpha is thresholded at `alpha_cut` (0..255); pass
// alpha_cut < 0 to keep the soft value.
Image rgba_from_floats(const std::vector<float>& f, int w, int h,
                       int alpha_cut = 128);

// Adaptive per-sprite palette (deterministic k-means over the opaque pixels).
// Keeps all RGBA information but flattens interpolation noise, which makes the
// sampler output read as pixel art instead of a blurred rendering.  `colors`
// is the maximum palette size per sprite (0 / <2 disables it).  The palette is
// chosen per sprite, not fixed globally.
void quantize_rgba(Image& img, int colors);

// Nearest-neighbour upscale, for readable previews.
Image upscale(const Image& src, int factor);

// Contact sheet: `imgs` laid out in `cols` columns, each cell `scale`-times
// larger.  Cells are separated by a 1px dark border.
bool save_grid(const std::string& path, const std::vector<Image>& imgs, int cols,
               int scale);

}  // namespace king
