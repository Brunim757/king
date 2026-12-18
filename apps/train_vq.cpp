// VQ-VAE stage 1: train the 32x32 tokenizer on raw RGBA sprites.
//
//   king_train_vq --data data/images.raw --val data/val.raw --out runs/vq.bin
//
// Every invocation resumes runs/vq.bin (weights + AdamW moments + step), trains
// until --steps or --minutes, then saves.  Intended to be re-run by CI forever.
#include "king/ckpt.hpp"
#include "king/image.hpp"
#include "king/vq.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace king;

namespace {

struct RawSet {
  const uint8_t* base = nullptr;
  size_t bytes = 0, stride = 0;
  int n = 0;

  ~RawSet() {
    if (base) munmap(const_cast<uint8_t*>(base), bytes);
  }
  bool open(const std::string& path, size_t stride_) {
    stride = stride_;
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;
    struct stat st {};
    if (fstat(fd, &st) != 0) {
      ::close(fd);
      return false;
    }
    bytes = static_cast<size_t>(st.st_size);
    void* m = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    ::close(fd);
    if (m == MAP_FAILED) return false;
    base = static_cast<const uint8_t*>(m);
    n = static_cast<int>(bytes / stride);
    return n > 0;
  }
  const uint8_t* get(int i) const { return base + static_cast<size_t>(i) * stride; }
};

void normalize(const uint8_t* px, int size, std::vector<float>& out) {
  out.resize(static_cast<size_t>(4) * size * size);
  for (size_t i = 0; i < out.size(); ++i)
    out[i] = static_cast<float>(px[i]) * (2.f / 255.f) - 1.f;
}

float validate(VQVAE& m, const RawSet& val, int n, std::vector<float>& buf) {
  if (!val.base) return -1.f;
  const int take = std::min(n, val.n);
  double sum = 0;
  for (int i = 0; i < take; ++i) {
    normalize(val.get(i), m.size, buf);
    sum += m.eval_one(buf.data());
  }
  return static_cast<float>(sum / std::max(1, take));
}

// Renders originals + reconstructions side by side.
bool dump_grid(VQVAE& m, const RawSet& set, int n, const std::string& path,
               std::vector<float>& buf) {
  const int pairs = std::min(8, std::min(n, set.n));
  std::vector<Image> imgs;
  for (int i = 0; i < pairs; ++i) {
    Image orig(m.size, m.size);
    std::memcpy(orig.px.data(), set.get(i), static_cast<size_t>(m.size) * m.size * 4);
    imgs.push_back(orig);
    normalize(set.get(i), m.size, buf);
    m.encode(buf.data());
    m.count_hits = false;
    m.quantize();
    m.count_hits = true;
    std::vector<float> out;
    m.decode(m.zq, out);
    imgs.push_back(rgba_from_floats(out, m.size, m.size, 128));
  }
  return save_grid(path, imgs, 4, 5);
}

}  // namespace

int main(int argc, char** argv) {
  const char* data = argval(argc, argv, "--data", "");
  const char* valpath = argval(argc, argv, "--val", "");
  const char* out = argval(argc, argv, "--out", "runs/vq.bin");
  const char* grid = argval(argc, argv, "--grid", "");
  const int batch = argi(argc, argv, "--batch", 16);
  const int target_steps = argi(argc, argv, "--steps", 1000000);
  const int save_every = argi(argc, argv, "--save", 500);
  const int log_every = argi(argc, argv, "--log", 20);
  const int val_every = argi(argc, argv, "--val-every", 500);
  const int restart_every = argi(argc, argv, "--restart-every", 200);
  const int seed = argi(argc, argv, "--seed", 1);
  const double beta = argf(argc, argv, "--beta", 0.25);
  const double minutes = argf(argc, argv, "--minutes", 0);
  const double stop_l1 = argf(argc, argv, "--stop-l1", 0.0);
  const bool resume = argi(argc, argv, "--resume", 1) != 0;
#ifdef _OPENMP
  const int threads = argi(argc, argv, "--threads", 4);
  omp_set_num_threads(std::max(1, threads));
#endif

  if (!*data) {
    std::fprintf(stderr, "usage: %s --data data/images.raw [--val data/val.raw]\n",
                 argv[0]);
    return 1;
  }

  RawSet train;
  if (!train.open(data, 32u * 32u * 4u)) {
    std::fprintf(stderr, "cannot open %s\n", data);
    return 1;
  }
  RawSet val;
  if (*valpath && !val.open(valpath, 32u * 32u * 4u))
    std::fprintf(stderr, "warning: cannot open val %s\n", valpath);

  Rng rng(seed);
  VQVAE vq;
  vq.enc = argi(argc, argv, "--enc", 64);
  vq.D = argi(argc, argv, "--D", 64);
  vq.K = argi(argc, argv, "--K", 1024);
  vq.init(rng);

  std::vector<Param*> ps;
  vq.params(ps);
  AdamW adam;
  const float base_lr = static_cast<float>(argf(argc, argv, "--lr", 2e-4));
  const int warmup = std::max(1, argi(argc, argv, "--warmup", 300));
  adam.lr = base_lr;
  adam.wd = static_cast<float>(argf(argc, argv, "--wd", 0.0));

  uint64_t step = 0;
  const std::string meta = "vq size=" + std::to_string(vq.size) +
                           " enc=" + std::to_string(vq.enc) +
                           " D=" + std::to_string(vq.D) +
                           " K=" + std::to_string(vq.K) +
                           " L=" + std::to_string(vq.L);
  if (resume) {
    std::string got;
    if (load_ckpt(out, vq_entries(vq), &step, &got, true)) {
      std::printf("resumed %s at step %llu\n", out,
                  static_cast<unsigned long long>(step));
    } else {
      if (access(out, F_OK) == 0) {
        std::fprintf(stderr, "checkpoint %s exists but could not be loaded; "
                             "refusing to restart from scratch\n", out);
        return 1;
      }
      std::printf("no checkpoint at %s, starting fresh\n", out);
    }
  }
  if (step >= static_cast<uint64_t>(target_steps)) {
    std::printf("already at step %llu >= target %d\n",
                static_cast<unsigned long long>(step), target_steps);
    return 0;
  }

  // Fresh start: seed the codebook with real encoder outputs instead of random
  // vectors, so no code starts far from the latent distribution.
  if (step == 0) {
    std::vector<float> buf;
    const int want = std::min(train.n, vq.K);
    for (int k = 0; k < want; ++k) {
      const int si = rng.randint(train.n);
      normalize(train.get(si), vq.size, buf);
      vq.count_hits = false;
      vq.encode(buf.data());
      vq.count_hits = true;
      const int p = rng.randint(vq.L * vq.L);
      float* ck = &vq.code.d[static_cast<size_t>(k) * vq.D];
      float* mk = &vq.code_m.d[static_cast<size_t>(k) * vq.D];
      for (int c = 0; c < vq.D; ++c) ck[c] = vq.ze[static_cast<size_t>(p) * vq.D + c];
      for (int c = 0; c < vq.D; ++c) mk[c] = ck[c];
      vq.code_n.d[k] = 1.f;
    }
    std::printf("codebook seeded from %d encoder outputs\n", want);
  }

  const double t0 = now_s();
  const double budget = minutes > 0 ? minutes * 60.0 : 1e18;

  auto save = [&]() {
    if (!save_ckpt(out, vq_entries(vq), step, meta, true)) {
      std::fprintf(stderr, "failed to save %s\n", out);
      return false;
    }
    std::printf("saved %s (step %llu)\n", out,
                static_cast<unsigned long long>(step));
    return true;
  };

  std::vector<int> order(train.n);
  std::iota(order.begin(), order.end(), 0);
  auto shuffle = [&]() {
    for (int i = train.n - 1; i > 0; --i) std::swap(order[i], order[rng.randint(i + 1)]);
  };
  shuffle();
  int pos = 0;

  std::vector<std::vector<float>> bnorm(batch);
  std::vector<float> vbuf;
  double win_recon = 0, win_commit = 0;
  int win_unique = 0, win_n = 0;
  double win_t0 = now_s();

  while (step < static_cast<uint64_t>(target_steps)) {
    if (now_s() - t0 > budget) {
      std::printf("time budget reached at step %llu\n",
                  static_cast<unsigned long long>(step));
      break;
    }

    adam.zero_grad(ps);

    for (int b = 0; b < batch; ++b) {
      if (pos >= train.n) {
        shuffle();
        pos = 0;
      }
      const int si = order[pos++];
      normalize(train.get(si), vq.size, bnorm[b]);
      const VQStats s = vq.train_one(bnorm[b].data(), static_cast<float>(beta));
      win_recon += s.recon;
      win_commit += s.commit;
      win_unique += s.unique;
      ++win_n;
    }

    // Linear warmup keeps the first AdamW steps from wrecking the codebook.
    const float lr =
        base_lr * std::min(1.f, static_cast<float>(step + 1) /
                                   static_cast<float>(warmup));
    adam.lr = lr;
    const float gn = adam.step(ps);
    ++step;

    if (step % log_every == 0) {
      const double dt = now_s() - win_t0;
      const double ips = win_n / std::max(1e-9, dt);
      std::printf(
          "step %8llu | recon %.4f | commit %.5f | uniq/img %.1f | "
          "ppl %.0f | grad %.2f | %.1f img/s | lr %.1e\n",
          static_cast<unsigned long long>(step), win_recon / win_n,
          win_commit / win_n, static_cast<double>(win_unique) / win_n,
          vq.perplexity(), gn, ips, lr);
      std::fflush(stdout);
      win_t0 = now_s();
      win_recon = win_commit = 0;
      win_unique = win_n = 0;
    }

    if (restart_every > 0 && step % static_cast<uint64_t>(restart_every) == 0) {
      std::vector<int> dead_ids;
      for (int k = 0; k < vq.K; ++k)
        if (vq.hits[k] == 0) dead_ids.push_back(k);
      const int dead = static_cast<int>(dead_ids.size());
      if (dead > 0) {
        // Re-seed dead codes from real encoder outputs: encode a few random
        // images and hand out their latent positions (with a little noise).
        // One encode yields L*L=64 distinct seeds, so this is cheap.
        const int want = std::min(dead, 4 * vq.L * vq.L);
        std::vector<float> rbuf;
        int fixed = 0;
        for (size_t di = 0; di < dead_ids.size() && fixed < want;) {
          normalize(train.get(order[rng.randint(train.n)]), vq.size, rbuf);
          vq.count_hits = false;
          vq.encode(rbuf.data());
          vq.count_hits = true;
          for (int p = 0; p < vq.L * vq.L && fixed < want; ++p, ++di, ++fixed) {
            const int k = dead_ids[di];
            float* ck = &vq.code.d[static_cast<size_t>(k) * vq.D];
            float* mk = &vq.code_m.d[static_cast<size_t>(k) * vq.D];
            for (int c = 0; c < vq.D; ++c)
              ck[c] = vq.ze[static_cast<size_t>(p) * vq.D + c] +
                      0.05f * rng.normal();
            for (int c = 0; c < vq.D; ++c) mk[c] = ck[c];
            vq.code_n.d[k] = 1.f;
          }
        }
        std::printf("codebook: %d dead codes, reseeded %d\n", dead, fixed);
      }
      vq.reset_hits();
    }

    if (val_every > 0 && step % val_every == 0 && val.base) {
      const float vl = validate(vq, val, 256, vbuf);
      std::printf("  val L1 %.4f\n", vl);
      if (*grid) {
        dump_grid(vq, val.base ? val : train, 8, grid, vbuf);
        std::printf("  wrote %s\n", grid);
      }
      std::fflush(stdout);
      if (stop_l1 > 0 && vl <= stop_l1) {
        std::printf("TARGET_REACHED val L1 %.4f <= %.4f at step %llu\n", vl, stop_l1,
                    static_cast<unsigned long long>(step));
        save();
        return 0;
      }
    }

    if (save_every > 0 && step % save_every == 0) save();
  }

  if (!save()) return 1;
  return 0;
}
