#include "king/image.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace king {
namespace {

uint32_t crc_table[256];
bool crc_ready = false;

void make_crc_table() {
  for (uint32_t n = 0; n < 256; ++n) {
    uint32_t c = n;
    for (int k = 0; k < 8; ++k) c = (c & 1u) ? 0xEDB88320u ^ (c >> 1) : (c >> 1);
    crc_table[n] = c;
  }
  crc_ready = true;
}

uint32_t crc32(const uint8_t* buf, size_t len) {
  if (!crc_ready) make_crc_table();
  uint32_t c = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i)
    c = crc_table[(c ^ buf[i]) & 0xFFu] ^ (c >> 8);
  return c ^ 0xFFFFFFFFu;
}

uint32_t adler32(const uint8_t* data, size_t len) {
  uint32_t a = 1, b = 0;
  for (size_t i = 0; i < len; ++i) {
    a = (a + data[i]) % 65521u;
    b = (b + a) % 65521u;
  }
  return (b << 16) | a;
}

void put_u32(std::vector<uint8_t>& v, uint32_t x) {
  v.push_back(static_cast<uint8_t>(x >> 24));
  v.push_back(static_cast<uint8_t>(x >> 16));
  v.push_back(static_cast<uint8_t>(x >> 8));
  v.push_back(static_cast<uint8_t>(x));
}

void put_chunk(std::vector<uint8_t>& out, const char type[4],
               const std::vector<uint8_t>& data) {
  put_u32(out, static_cast<uint32_t>(data.size()));
  const size_t start = out.size();
  out.insert(out.end(), type, type + 4);
  out.insert(out.end(), data.begin(), data.end());
  const uint32_t crc = crc32(out.data() + start, 4 + data.size());
  put_u32(out, crc);
}

}  // namespace

bool save_png(const std::string& path, const Image& img) {
  if (img.w <= 0 || img.h <= 0 ||
      img.px.size() != static_cast<size_t>(img.w) * img.h * 4)
    return false;

  // Raw scanlines: filter byte 0 (None) + RGBA row.
  std::vector<uint8_t> raw;
  raw.reserve(static_cast<size_t>(img.h) * (1 + static_cast<size_t>(img.w) * 4));
  const size_t row_bytes = static_cast<size_t>(img.w) * 4;
  for (int y = 0; y < img.h; ++y) {
    raw.push_back(0);
    const uint8_t* row = img.px.data() + static_cast<size_t>(y) * row_bytes;
    raw.insert(raw.end(), row, row + row_bytes);
  }

  // zlib stream with stored (uncompressed) deflate blocks.
  std::vector<uint8_t> z;
  z.push_back(0x78);
  z.push_back(0x01);
  size_t off = 0;
  while (off < raw.size()) {
    const size_t n = std::min<size_t>(65535, raw.size() - off);
    const bool last = (off + n == raw.size());
    z.push_back(last ? 0x01 : 0x00);
    const uint16_t len = static_cast<uint16_t>(n);
    const uint16_t nlen = static_cast<uint16_t>(~len);
    z.push_back(static_cast<uint8_t>(len));
    z.push_back(static_cast<uint8_t>(len >> 8));
    z.push_back(static_cast<uint8_t>(nlen));
    z.push_back(static_cast<uint8_t>(nlen >> 8));
    z.insert(z.end(), raw.begin() + off, raw.begin() + off + n);
    off += n;
  }
  const uint32_t ad = adler32(raw.data(), raw.size());
  z.push_back(static_cast<uint8_t>(ad >> 24));
  z.push_back(static_cast<uint8_t>(ad >> 16));
  z.push_back(static_cast<uint8_t>(ad >> 8));
  z.push_back(static_cast<uint8_t>(ad));

  std::vector<uint8_t> out;
  const uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
  out.insert(out.end(), sig, sig + 8);

  std::vector<uint8_t> ihdr;
  put_u32(ihdr, static_cast<uint32_t>(img.w));
  put_u32(ihdr, static_cast<uint32_t>(img.h));
  ihdr.push_back(8);  // bit depth
  ihdr.push_back(6);  // color type RGBA
  ihdr.push_back(0);  // deflate
  ihdr.push_back(0);  // adaptive filtering
  ihdr.push_back(0);  // no interlace
  put_chunk(out, "IHDR", ihdr);
  put_chunk(out, "IDAT", z);
  put_chunk(out, "IEND", {});

  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(out.data(), 1, out.size(), f) == out.size();
  std::fclose(f);
  return ok;
}

bool load_raw_rgba(const std::string& path, int w, int h, Image& img) {
  const size_t want = static_cast<size_t>(w) * h * 4;
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  img.w = w;
  img.h = h;
  img.px.resize(want);
  const size_t got = std::fread(img.px.data(), 1, want, f);
  std::fclose(f);
  return got == want;
}

Image rgba_from_floats(const std::vector<float>& f, int w, int h, int alpha_cut) {
  Image img(w, h);
  const size_t n = static_cast<size_t>(w) * h;
  for (size_t i = 0; i < n; ++i) {
    for (int c = 0; c < 4; ++c) {
      int v = static_cast<int>(std::lround((f[i * 4 + c] * 0.5f + 0.5f) * 255.f));
      v = std::max(0, std::min(255, v));
      if (c == 3 && alpha_cut >= 0) v = v >= alpha_cut ? 255 : 0;
      img.px[i * 4 + c] = static_cast<uint8_t>(v);
    }
    if (img.px[i * 4 + 3] == 0) {
      img.px[i * 4 + 0] = 0;
      img.px[i * 4 + 1] = 0;
      img.px[i * 4 + 2] = 0;
    }
  }
  return img;
}

Image upscale(const Image& src, int factor) {
  Image out(src.w * factor, src.h * factor);
  for (int y = 0; y < out.h; ++y)
    for (int x = 0; x < out.w; ++x)
      std::memcpy(out.at(x, y), src.at(x / factor, y / factor), 4);
  return out;
}

bool save_grid(const std::string& path, const std::vector<Image>& imgs, int cols,
               int scale) {
  if (imgs.empty() || cols <= 0) return false;
  const int rows = (static_cast<int>(imgs.size()) + cols - 1) / cols;
  const int cw = imgs[0].w * scale, ch = imgs[0].h * scale;
  Image out(cols * (cw + 1) + 1, rows * (ch + 1) + 1);
  for (auto& p : out.px) p = 0;
  // Opaque dark background so transparent sprites stay visible.
  for (size_t i = 0; i < out.px.size(); i += 4) out.px[i + 3] = 255;
  for (size_t k = 0; k < imgs.size(); ++k) {
    const int cx = static_cast<int>(k) % cols, cy = static_cast<int>(k) / cols;
    const int ox = 1 + cx * (cw + 1), oy = 1 + cy * (ch + 1);
    const Image big = upscale(imgs[k], scale);
    for (int y = 0; y < ch; ++y)
      for (int x = 0; x < cw; ++x) {
        const uint8_t* s = big.at(x, y);
        uint8_t* d = out.at(ox + x, oy + y);
        if (s[3] == 0) {
          // Checkerboard for transparent pixels.
          const uint8_t v = ((x / 4 + y / 4) & 1) ? 40 : 26;
          d[0] = d[1] = d[2] = v;
          d[3] = 255;
        } else {
          std::memcpy(d, s, 4);
        }
      }
  }
  return save_png(path, out);
}

}  // namespace king
