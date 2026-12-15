#include "king/bpe.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace king {
namespace {

// Splits into words that include their leading space ("a red" -> ["a", " red"]).
// Input should already start with a space via normalize_text+caller.
std::vector<std::string> split_words(const std::string& text) {
  std::vector<std::string> out;
  std::string cur;
  for (char c : text) {
    if (c == ' ') {
      if (!cur.empty() && cur != " ") out.push_back(cur);
      cur = " ";
    } else {
      cur.push_back(c);
    }
  }
  if (!cur.empty() && cur != " ") out.push_back(cur);
  return out;
}

void apply_merge(std::vector<int>& s, int a, int b, int id) {
  std::vector<int> out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size();) {
    if (i + 1 < s.size() && s[i] == a && s[i + 1] == b) {
      out.push_back(id);
      i += 2;
    } else {
      out.push_back(s[i]);
      ++i;
    }
  }
  s.swap(out);
}

}  // namespace

std::string normalize_text(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 1);
  out.push_back(' ');  // every word, including the first, carries a space
  bool prev_space = true;
  for (unsigned char c : s) {
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
      if (!prev_space) out.push_back(' ');
      prev_space = true;
    } else {
      if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
      out.push_back(static_cast<char>(c));
      prev_space = false;
    }
  }
  while (out.size() > 1 && out.back() == ' ') out.pop_back();
  return out;
}

bool Bpe::train(const std::vector<std::string>& captions, int target_vocab) {
  const int target_merges = std::max(0, target_vocab - BASE);

  // Word frequency table.  Capping to the most frequent words keeps each merge
  // iteration cheap; rare words still encode fine through bytes + merges.
  std::unordered_map<std::string, int> counts;
  counts.reserve(captions.size() * 4);
  for (const auto& c : captions) {
    for (const auto& w : split_words(normalize_text(c))) ++counts[w];
  }
  std::vector<std::pair<std::string, int>> words(counts.begin(), counts.end());
  std::sort(words.begin(), words.end(), [](const auto& a, const auto& b) {
    if (a.second != b.second) return a.second > b.second;
    return a.first < b.first;
  });
  if (words.size() > 12000) words.resize(12000);

  struct Word {
    std::vector<int> sym;
    int freq;
  };
  std::vector<Word> wl;
  wl.reserve(words.size());
  for (auto& w : words) {
    Word wd;
    wd.sym.assign(w.first.begin(), w.first.end());
    for (auto& s : wd.sym) s = static_cast<unsigned char>(s);
    wd.freq = w.second;
    wl.push_back(std::move(wd));
  }

  merges.clear();
  rank.clear();
  merged_id.clear();
  std::unordered_map<uint64_t, int> pc;
  pc.reserve(1 << 16);

  for (int it = 0; it < target_merges; ++it) {
    pc.clear();
    for (const auto& w : wl) {
      for (size_t i = 0; i + 1 < w.sym.size(); ++i) {
        const uint64_t k = key(w.sym[i], w.sym[i + 1]);
        pc[k] += w.freq;
      }
    }
    if (pc.empty()) break;

    uint64_t best_k = 0;
    int best_c = 0;
    for (const auto& kv : pc) {
      if (kv.second > best_c ||
          (kv.second == best_c && kv.first < best_k)) {
        best_c = kv.second;
        best_k = kv.first;
      }
    }
    if (best_c < 2) break;

    const int a = static_cast<int>(best_k >> 32);
    const int b = static_cast<int>(best_k & 0xffffffffu);
    const int id = BASE + static_cast<int>(merges.size());
    merges.emplace_back(a, b);
    rank[best_k] = it;
    merged_id[best_k] = id;
    for (auto& w : wl) apply_merge(w.sym, a, b, id);
  }
  vocab_size = BASE + static_cast<int>(merges.size());
  return !merges.empty();
}

bool Bpe::save(const std::string& path) const {
  std::ofstream f(path);
  if (!f) return false;
  f << "king-bpe 1\n";
  f << "vocab " << vocab_size << "\n";
  f << "merges " << merges.size() << "\n";
  for (size_t i = 0; i < merges.size(); ++i)
    f << merges[i].first << ' ' << merges[i].second << ' ' << (BASE + i) << "\n";
  return static_cast<bool>(f);
}

bool Bpe::load(const std::string& path) {
  std::ifstream f(path);
  if (!f) return false;
  std::string magic;
  int ver = 0;
  if (!(f >> magic >> ver) || magic != "king-bpe") return false;
  std::string tag;
  int n = 0;
  if (!(f >> tag >> vocab_size) || tag != "vocab") return false;
  if (!(f >> tag >> n) || tag != "merges") return false;
  merges.clear();
  rank.clear();
  merged_id.clear();
  for (int i = 0; i < n; ++i) {
    int a, b, id;
    if (!(f >> a >> b >> id)) return false;
    merges.emplace_back(a, b);
    rank[key(a, b)] = i;
    merged_id[key(a, b)] = id;
  }
  return true;
}

std::vector<int> Bpe::encode(const std::string& text) const {
  std::vector<int> out;
  for (const auto& w : split_words(normalize_text(text))) {
    std::vector<int> s(w.begin(), w.end());
    for (auto& c : s) c = static_cast<unsigned char>(c);
    while (s.size() > 1) {
      int best_rank = 1 << 30, best_pos = -1, best_id = -1;
      for (size_t i = 0; i + 1 < s.size(); ++i) {
        const auto it = rank.find(key(s[i], s[i + 1]));
        if (it != rank.end() && it->second < best_rank) {
          best_rank = it->second;
          best_pos = static_cast<int>(i);
          best_id = merged_id.find(key(s[i], s[i + 1]))->second;
        }
      }
      if (best_pos < 0) break;
      s[best_pos] = best_id;
      s.erase(s.begin() + best_pos + 1);
    }
    out.insert(out.end(), s.begin(), s.end());
  }
  return out;
}

std::vector<int> Bpe::prefix(const std::string& text, int len) const {
  std::vector<int> out;
  out.reserve(len);
  out.push_back(BOS);
  const auto ids = encode(text);
  const int limit = std::max(1, len - 1);  // leave room for EOS
  for (int id : ids) {
    if (static_cast<int>(out.size()) >= limit) break;
    out.push_back(id);
  }
  out.push_back(EOS);
  while (static_cast<int>(out.size()) < len) out.push_back(PAD);
  if (static_cast<int>(out.size()) > len) {
    out.resize(len);
    out[len - 1] = EOS;
  }
  return out;
}

}  // namespace king
