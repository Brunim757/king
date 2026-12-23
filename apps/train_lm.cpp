// MaskGIT stage 2: text-conditioned code generation.  Resumes every run.
//
//   king_train_lm --codes data/codes.u16 --captions data/captions.txt \
//                 --bpe data/bpe.txt --vq runs/vq.bin --out runs/lm.bin
#include "king/bpe.hpp"
#include "king/ckpt.hpp"
#include "king/image.hpp"
#include "king/lm.hpp"
#include "king/vq.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <unistd.h>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

using namespace king;

namespace {

std::vector<std::string> read_lines(const std::string& path) {
  std::ifstream f(path);
  std::vector<std::string> out;
  std::string line;
  while (std::getline(f, line)) out.push_back(line);
  return out;
}

bool load_codes(const std::string& path, std::vector<uint16_t>& codes) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return false;
  std::fseek(f, 0, SEEK_END);
  const long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  if (sz <= 0 || sz % 128 != 0) {
    std::fclose(f);
    return false;
  }
  codes.resize(static_cast<size_t>(sz) / 2);
  const size_t got = std::fread(codes.data(), 1, codes.size() * 2, f);
  std::fclose(f);
  return got == codes.size() * 2;
}

// Fills a batch with random masks.
void make_batch(const LM& lm, const std::vector<std::vector<int>>& prefixes,
                const std::vector<uint16_t>& codes, int sample_base,
                const std::vector<int>& idxs, Rng& rng, LMBatch& b,
                int fixed_mask, bool flip) {
  const int T = lm.T(), TI = lm.T_img, TT = lm.T_txt;
  const int side = static_cast<int>(std::lround(std::sqrt(TI)));
  const bool can_flip = flip && side * side == TI;
  b.B = static_cast<int>(idxs.size());
  b.tok.resize(static_cast<size_t>(b.B) * T);
  b.target.resize(static_cast<size_t>(b.B) * TI);
  b.msk.assign(static_cast<size_t>(b.B) * TI, 0);
  std::vector<int> slots(TI);
  std::iota(slots.begin(), slots.end(), 0);
  for (int s = 0; s < b.B; ++s) {
    const int src = idxs[s] + sample_base;
    const auto& pre = prefixes[src];
    for (int t = 0; t < TT; ++t)
      b.tok[static_cast<size_t>(s) * T + t] = t < static_cast<int>(pre.size()) ? pre[t] : Bpe::PAD;
    const int nm = fixed_mask > 0 ? fixed_mask : 1 + rng.randint(TI - 1);
    for (int j = 0; j < nm; ++j)
      std::swap(slots[j], slots[j + rng.randint(TI - j)]);
    const bool mirror = can_flip && rng.uniform() < 0.5f;
    for (int j = 0; j < TI; ++j) {
      // Mirroring the token grid doubles the effective corpus and is safe for
      // centred sprites.  The caption does not describe left/right.
      const int oj = mirror ? (j / side) * side + (side - 1 - j % side) : j;
      const int code = codes[static_cast<size_t>(src) * TI + oj];
      b.target[static_cast<size_t>(s) * TI + j] = code;
      b.tok[static_cast<size_t>(s) * T + TT + j] = code;
    }
    for (int j = 0; j < nm; ++j) {
      const int pos = slots[j];
      b.msk[static_cast<size_t>(s) * TI + pos] = 1;
      b.tok[static_cast<size_t>(s) * T + TT + pos] = lm.K;
    }
  }
}

void save_grid_lm(const char* path, const std::vector<std::vector<float>>& sprites,
                  int size) {
  std::vector<Image> imgs;
  for (const auto& f : sprites) imgs.push_back(rgba_from_floats(f, size, size, 128));
  save_grid(path, imgs, 4, 5);
}

}  // namespace

int main(int argc, char** argv) {
  const char* codepath = argval(argc, argv, "--codes", "data/codes.u16");
  const char* captions = argval(argc, argv, "--captions", "data/captions.txt");
  const char* bpepath = argval(argc, argv, "--bpe", "data/bpe.txt");
  const char* vqpath = argval(argc, argv, "--vq", "runs/vq.bin");
  const char* valcodes = argval(argc, argv, "--val-codes", "");
  const char* valcaptions = argval(argc, argv, "--val-captions", "");
  const char* out = argval(argc, argv, "--out", "runs/lm.bin");
  const char* init_from = argval(argc, argv, "--init-from", "");
  const char* export_path = argval(argc, argv, "--export", "");
  const char* grid = argval(argc, argv, "--grid", "runs/lm_grid.png");
  const int batch = argi(argc, argv, "--batch", 16);
  const int target_steps = argi(argc, argv, "--steps", 1000000);
  const int save_every = argi(argc, argv, "--save", 250);
  const int log_every = argi(argc, argv, "--log", 10);
  const int val_every = argi(argc, argv, "--val-every", 500);
  const int grid_every = argi(argc, argv, "--grid-every", 1000);
  const int val_n = argi(argc, argv, "--val-n", 8);
  const int top_k = argi(argc, argv, "--top-k", 64);
  const int flip = argi(argc, argv, "--flip", 0);
  const int seed = argi(argc, argv, "--seed", 1);
  const int filters = argi(argc, argv, "--filters", 0);
  const double lr = argf(argc, argv, "--lr", 2e-4);
  // Cosine decay from `lr` (at step 0) to `lr_min` at `lr_decay` steps, then
  // flat.  0 disables it (old constant-rate behaviour).  With a constant
  // 3e-4 the LM never settles: val CE drifted 2.35 -> 2.6 between 365k and
  // 1.0M steps, because every batch overshoots the minimum.
  const double lr_min = argf(argc, argv, "--lr-min", 0.0);
  const double lr_decay = argf(argc, argv, "--lr-decay", 0.0);
  const double wd = argf(argc, argv, "--wd", 0.01);
  const double cfg_drop = argf(argc, argv, "--cfg-drop", 0.1);
  const double minutes = argf(argc, argv, "--minutes", 0);
  const bool resume = argi(argc, argv, "--resume", 1) != 0;
#ifdef _OPENMP
  omp_set_num_threads(std::max(1, argi(argc, argv, "--threads", 4)));
#endif
  (void)filters;

  Bpe bpe;
  if (!bpe.load(bpepath)) {
    std::fprintf(stderr, "cannot load %s (run king_train_bpe first)\n", bpepath);
    return 1;
  }
  std::vector<uint16_t> codes;
  if (!load_codes(codepath, codes)) {
    std::fprintf(stderr, "cannot load %s\n", codepath);
    return 1;
  }
  auto caps = read_lines(captions);
  const int n = static_cast<int>(codes.size() / 64);
  if (static_cast<int>(caps.size()) < n) {
    std::fprintf(stderr, "captions (%zu) < codes (%d)\n", caps.size(), n);
    return 1;
  }
  caps.resize(n);

  Rng rng(seed);
  LM lm;
  lm.vocab = bpe.vocab_size;
  lm.K = argi(argc, argv, "--k", 1024);
  lm.T_img = 64;
  lm.T_txt = argi(argc, argv, "--t-txt", 24);
  lm.d = argi(argc, argv, "--d", 128);
  lm.layers = argi(argc, argv, "--layers", 4);
  lm.heads = argi(argc, argv, "--heads", 4);
  lm.hidden = argi(argc, argv, "--hidden", 512);
  lm.pad_id = Bpe::PAD;
  lm.init(rng);
  {
    int mx = 0;
    for (uint16_t c : codes) mx = std::max(mx, static_cast<int>(c));
    if (mx >= lm.K) {
      std::fprintf(stderr, "codes go up to %d but LM K=%d (wrong --k?)\n", mx, lm.K);
      return 1;
    }
  }

  std::vector<CkptEntry> entries;
  lm.params(entries);
  std::vector<Param*> ps;
  for (auto& e : entries) ps.push_back(e.p);
  size_t np = 0;
  for (auto* p : ps) np += p->d.size();
  std::printf("lm params %.2fM | vocab %d | d %d | layers %d | T %d\n",
              np / 1e6, lm.vocab, lm.d, lm.layers, lm.T());

  AdamW adam;
  adam.lr = static_cast<float>(lr);
  adam.wd = static_cast<float>(wd);
  uint64_t step = 0;
  const std::string meta = "lm v=2 vocab=" + std::to_string(lm.vocab) +
                           " d=" + std::to_string(lm.d) +
                           " layers=" + std::to_string(lm.layers) +
                           " heads=" + std::to_string(lm.heads) +
                           " hidden=" + std::to_string(lm.hidden) +
                           " T_txt=" + std::to_string(lm.T_txt) +
                           " T_img=" + std::to_string(lm.T_img) +
                           " K=" + std::to_string(lm.K);
  if (resume) {
    std::string got;
    if (load_ckpt(out, entries, &step, &got, true)) {
      const int md = meta_int(got, "d", lm.d);
      const int ml = meta_int(got, "layers", lm.layers);
      const int mh = meta_int(got, "heads", 4);
      const int mhid = meta_int(got, "hidden", 512);
      const int mtt = meta_int(got, "T_txt", 24);
      const int mti = meta_int(got, "T_img", 64);
      if (md != lm.d || ml != lm.layers || mh != lm.heads ||
          mhid != lm.hidden || mtt != lm.T_txt || mti != lm.T_img) {
        std::fprintf(stderr,
                     "checkpoint architecture %s does not match requested "
                     "d=%d layers=%d heads=%d hidden=%d T_txt=%d T_img=%d\n",
                     got.c_str(), lm.d, lm.layers, lm.heads, lm.hidden,
                     lm.T_txt, lm.T_img);
        return 1;
      }
      std::printf("resumed %s at step %llu (%s)\n", out,
                  static_cast<unsigned long long>(step), got.c_str());
    } else if (access(out, F_OK) == 0) {
      std::fprintf(stderr, "checkpoint %s exists but cannot be loaded; refusing "
                           "to start from scratch\n", out);
      return 1;
    } else {
      std::printf("no checkpoint at %s, starting fresh\n", out);
    }
  }
  if (step == 0 && *init_from) {
    // Warm start: copy every tensor whose name and shape match (all transformer
    // blocks + text embeddings) and leave the image code embeddings/head fresh.
    const int copied = load_ckpt_partial(init_from, entries, nullptr, nullptr);
    if (copied < 0) {
      std::fprintf(stderr, "cannot warm-start from %s\n", init_from);
      return 1;
    }
    std::printf("warm-started %d/%zu tensors from %s (step %llu)\n", copied,
                entries.size(), init_from, static_cast<unsigned long long>(step));
  }
  if (step >= static_cast<uint64_t>(target_steps)) {
    std::printf("already at step %llu\n", static_cast<unsigned long long>(step));
    return 0;
  }

  // Caption prefixes (tokenisation cost paid once).
  std::vector<std::vector<int>> prefixes(caps.size());
  for (size_t i = 0; i < caps.size(); ++i) prefixes[i] = bpe.prefix(caps[i], lm.T_txt);
  std::vector<std::vector<int>> val_prefixes;
  std::vector<uint16_t> val_codes;
  int n_val = 0;
  if (*valcodes && *valcaptions) {
    if (load_codes(valcodes, val_codes)) {
      auto vc = read_lines(valcaptions);
      n_val = std::min<int>(static_cast<int>(val_codes.size() / 64), vc.size());
      val_prefixes.resize(n_val);
      for (int i = 0; i < n_val; ++i) val_prefixes[i] = bpe.prefix(vc[i], lm.T_txt);
      std::printf("val %d\n", n_val);
    }
  }

  VQVAE vq;
  bool have_vq = false;
  {
    Rng vrng(1);
    uint64_t vstep = 0;
    std::string vm;
    if (peek_ckpt(vqpath, &vstep, &vm)) {
      vq.size = meta_int(vm, "size", 32);
      vq.enc = meta_int(vm, "enc", 64);
      vq.D = meta_int(vm, "D", 64);
      vq.K = meta_int(vm, "K", 1024);
    }
    vq.init(vrng);
    have_vq = load_ckpt(vqpath, vq_entries(vq), &vstep, &vm, false);
    if (have_vq)
      std::printf("decoder loaded from %s (step %llu)\n", vqpath,
                  static_cast<unsigned long long>(vstep));
    else
      std::fprintf(stderr, "warning: no vq at %s, grid previews disabled\n", vqpath);
  }

  const double t0 = now_s();
  const double budget = minutes > 0 ? minutes * 60.0 : 1e18;
  auto save = [&]() {
    if (!save_ckpt(out, entries, step, meta, true)) {
      std::fprintf(stderr, "failed to save %s\n", out);
      return false;
    }
    std::printf("saved %s (step %llu)\n", out,
                static_cast<unsigned long long>(step));
    return true;
  };

  std::vector<int> order(n);
  std::iota(order.begin(), order.end(), 0);
  auto shuffle = [&]() {
    for (int i = n - 1; i > 0; --i) std::swap(order[i], order[rng.randint(i + 1)]);
  };
  shuffle();
  int pos = 0;
  std::vector<int> idxs(batch);

  // Fixed validation batch (deterministic 50% mask).
  LMBatch val_batch;
  const int nv = std::min(val_n, n_val);
  if (nv >= 8) {
    std::vector<int> vi(nv);
    std::iota(vi.begin(), vi.end(), 0);
    make_batch(lm, val_prefixes, val_codes, 0, vi, rng, val_batch, 32, false);
    std::printf("val batch %d images, fixed 32/64 mask\n", nv);
  }

  const std::vector<std::string> prompts = {
      "a red dragon", "a blue sword", "a green potion", "a golden star",
      "a purple wizard hat", "a silver shield", "a brown treasure chest",
      "a cyan gem"};
  std::vector<std::vector<int>> prompt_ids;
  for (const auto& p : prompts) prompt_ids.push_back(bpe.prefix(p, lm.T_txt));

  double win_ce = 0, win_t0 = now_s();
  int win_n = 0;
  while (step < static_cast<uint64_t>(target_steps)) {
    if (now_s() - t0 > budget) {
      std::printf("time budget reached at step %llu\n",
                  static_cast<unsigned long long>(step));
      break;
    }
    if (pos + batch > n) {
      shuffle();
      pos = 0;
    }
    for (int i = 0; i < batch; ++i) idxs[i] = order[pos++];
    LMBatch b;
    make_batch(lm, prefixes, codes, 0, idxs, rng, b, 0, flip != 0);
    const float ce = lm.train_batch(b, static_cast<float>(cfg_drop), rng);
    double lr_now = lr;
    if (lr_decay > 0.0) {
      const double t = std::min(1.0, static_cast<double>(step) / lr_decay);
      const double c = 0.5 * (1.0 + std::cos(3.14159265358979323846 * t));
      lr_now = lr_min + (lr - lr_min) * c;
    }
    adam.lr = static_cast<float>(lr_now) *
              std::min(1.f, static_cast<float>(step + 1) / 500.f);
    const float gn = adam.step(ps);
    ++step;
    win_ce += ce;
    ++win_n;

    if (step % log_every == 0) {
      const double dt = now_s() - win_t0;
      std::printf("step %7llu | ce %.4f | grad %.2f | %.1f img/s | lr %.1e\n",
                  static_cast<unsigned long long>(step), win_ce / win_n, gn,
                  win_n * batch / std::max(1e-9, dt), adam.lr);
      std::fflush(stdout);
      win_ce = 0;
      win_n = 0;
      win_t0 = now_s();
    }

    if (val_every > 0 && step % val_every == 0 && val_batch.B > 0) {
      const float vce = lm.eval_batch(val_batch);
      std::printf("  val ce %.4f\n", vce);
      std::fflush(stdout);
    }

    if (have_vq && grid_every > 0 && step % grid_every == 0) {
      std::vector<std::vector<float>> sprites;
      for (const auto& ids : prompt_ids) {
        std::vector<int> gc;
        lm.generate(ids, 8, 3.0f, 0.9f, top_k, rng, gc);
        std::vector<float> px;
        vq.decode_codes(gc, px);
        sprites.push_back(std::move(px));
      }
      save_grid_lm(grid, sprites, vq.size);
      std::printf("  wrote %s\n", grid);
      std::fflush(stdout);
    }

    if (save_every > 0 && step % save_every == 0) save();
  }
  if (!save()) return 1;
  if (*export_path) {
    if (save_ckpt(export_path, entries, step, meta, false))
      std::printf("exported weights-only %s\n", export_path);
    else
      std::fprintf(stderr, "failed to export %s\n", export_path);
  }
  return 0;
}
