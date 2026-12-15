// Prints step/meta from a KINGCKPT1 file without loading the model.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s checkpoint.bin\n", argv[0]);
    return 1;
  }
  FILE* f = std::fopen(argv[1], "rb");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", argv[1]);
    return 1;
  }
  char magic[10];
  uint32_t flags = 0, len = 0;
  uint64_t step = 0;
  if (std::fread(magic, 1, 10, f) != 10 ||
      std::memcmp(magic, "KINGCKPT1\n", 10) != 0 ||
      std::fread(&flags, 4, 1, f) != 1 || std::fread(&step, 8, 1, f) != 1 ||
      std::fread(&len, 4, 1, f) != 1 || len > (1u << 20)) {
    std::fprintf(stderr, "not a king checkpoint\n");
    std::fclose(f);
    return 2;
  }
  std::string meta(len, '\0');
  if (len && std::fread(meta.data(), 1, len, f) != len) {
    std::fclose(f);
    return 2;
  }
  std::fclose(f);
  std::printf("step %llu\nmeta %s\noptimizer %s\n",
              static_cast<unsigned long long>(step), meta.c_str(),
              flags ? "yes" : "no");
  return 0;
}
