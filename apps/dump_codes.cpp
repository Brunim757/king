#include <atomic>
// Precomputes VQ codes for the whole dataset (frozen tokenizer stage).
//
//   king_dump_codes --images data/images.raw --vq runs/vq.bin \
//                   --out data/codes.u16 --meta data/codes.meta --threads 4
//
// codes.u16: n * 64 uint16 little-endian, row-major (8x8 grid per image).
#include "king/ckpt.hpp"
#include "king/common.hpp"
#include "king/vq.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace king;

int main(int argc, char** argv) {
  const char* images = argval(argc, argv, "--images", "");
  const char* vqpath = argval(argc, argv, "--vq", "runs/vq.bin");
  const char* out = argval(argc, argv, "--out", "data/codes.u16");
  const char* meta = argval(argc, argv, "--meta", "data/codes.meta");
  const int limit = argi(argc, argv, "--limit", 0);
  const int threads = argi(argc, argv, "--threads", 4);
  if (!*images) {
    std::fprintf(stderr, "usage: %s --images data/images.raw --vq runs/vq.bin --out data/codes.u16\n",
                 argv[0]);
    return 1;
  }

  Rng rng(1);
  VQVAE proto;
  uint64_t step = 0;
  std::string m;
  if (!peek_ckpt(vqpath, &step, &m)) {
    std::fprintf(stderr, "cannot read %s\n", vqpath);
    return 1;
  }
  proto.size = meta_int(m, "size", 32);
  proto.enc = meta_int(m, "enc", 64);
  proto.D = meta_int(m, "D", 64);
  proto.K = meta_int(m, "K", 1024);
  proto.init(rng);
  if (!load_ckpt(vqpath, vq_entries(proto), &step, &m, false)) {
    std::fprintf(stderr, "cannot load %s\n", vqpath);
    return 1;
  }
  std::printf("vq step %llu\n", static_cast<unsigned long long>(step));

  const int fd_in = ::open(images, O_RDONLY);
  if (fd_in < 0) {
    std::fprintf(stderr, "cannot open %s\n", images);
    return 1;
  }
  struct stat st {};
  fstat(fd_in, &st);
  const size_t bytes = static_cast<size_t>(st.st_size);
  const size_t stride = 32u * 32u * 4u;
  const int n = static_cast<int>(bytes / stride);
  void* mm = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd_in, 0);
  ::close(fd_in);
  if (mm == MAP_FAILED) return 1;
  const uint8_t* base = static_cast<const uint8_t*>(mm);

  const int take = limit > 0 ? std::min(limit, n) : n;
  const int fd_out = ::open(out, O_RDWR | O_CREAT | O_TRUNC, 0644);
  if (fd_out < 0) {
    std::fprintf(stderr, "cannot write %s\n", out);
    return 1;
  }
  const size_t code_bytes = static_cast<size_t>(take) * 64 * sizeof(uint16_t);
  if (ftruncate(fd_out, static_cast<off_t>(code_bytes)) != 0) return 1;

  const double t0 = now_s();
  std::atomic<int> done{0};
#ifdef _OPENMP
#pragma omp parallel num_threads(std::max(1, threads))
#endif
  {
    VQVAE vq = proto;
    std::vector<float> img(stride);
    std::vector<uint16_t> codes(64);
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 32)
#endif
    for (int i = 0; i < take; ++i) {
      const uint8_t* px = base + static_cast<size_t>(i) * stride;
      for (size_t k = 0; k < stride; ++k)
        img[k] = static_cast<float>(px[k]) * (2.f / 255.f) - 1.f;
      vq.count_hits = false;
      vq.encode(img.data());
      vq.quantize();
      for (int j = 0; j < 64; ++j) codes[j] = static_cast<uint16_t>(vq.idx[j]);
      const off_t off = static_cast<off_t>(i) * 64 * sizeof(uint16_t);
      if (::pwrite(fd_out, codes.data(), 64 * sizeof(uint16_t), off) !=
          static_cast<ssize_t>(64 * sizeof(uint16_t)))
        std::fprintf(stderr, "short write at %d\n", i);
      const int d = ++done;
      if (d % 20000 == 0) {
        const double dt = now_s() - t0;
#ifdef _OPENMP
#pragma omp critical
#endif
        {
          std::printf("  %d/%d  %.1f img/s\n", d, take, d / dt);
          std::fflush(stdout);
        }
      }
    }
  }
  ::close(fd_out);
  munmap(mm, bytes);
  if (FILE* fm = std::fopen(meta, "w")) {
    std::fprintf(fm, "%llu\n", static_cast<unsigned long long>(step));
    std::fclose(fm);
  }
  std::printf("wrote %s (%d x 64 codes) in %.0fs\n", out, take, now_s() - t0);
  return 0;
}
