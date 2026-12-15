// Trains the byte-level BPE tokenizer on the caption file.
#include "king/bpe.hpp"
#include "king/common.hpp"

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

using namespace king;

int main(int argc, char** argv) {
  const char* captions = argval(argc, argv, "--captions", "");
  const char* out = argval(argc, argv, "--out", "data/bpe.txt");
  const int vocab = argi(argc, argv, "--vocab", 1536);
  if (!*captions) {
    std::fprintf(stderr, "usage: %s --captions data/captions.txt --out data/bpe.txt\n",
                 argv[0]);
    return 1;
  }
  std::ifstream f(captions);
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", captions);
    return 1;
  }
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(f, line)) {
    if (!line.empty()) lines.push_back(line);
  }
  std::printf("captions %zu, target vocab %d\n", lines.size(), vocab);

  Bpe bpe;
  if (!bpe.train(lines, vocab)) {
    std::fprintf(stderr, "bpe training produced no merges\n");
    return 1;
  }
  if (!bpe.save(out)) {
    std::fprintf(stderr, "cannot write %s\n", out);
    return 1;
  }
  std::printf("vocab %d (%zu merges), saved %s\n", bpe.vocab_size,
              bpe.merges.size(), out);
  const auto ids = bpe.encode(lines.empty() ? "a red dragon" : lines[0]);
  std::printf("sample: %s ->", lines.empty() ? "a red dragon" : lines[0].c_str());
  for (int id : ids) std::printf(" %d", id);
  std::printf("\n");
  return 0;
}
