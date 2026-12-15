// Text -> sprite sampling.  Loads the frozen VQ decoder + MaskGIT LM.
//
//   king_generate --prompt "a red dragon" --n 4 --cfg 3 --steps 8
//
// Portuguese prompts are mapped to the English caption vocabulary the model was
// trained on (the BPE itself is byte-level and handles any UTF-8).
#include "king/bpe.hpp"
#include "king/ckpt.hpp"
#include "king/image.hpp"
#include "king/lm.hpp"
#include "king/vq.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

using namespace king;

namespace {

const std::map<std::string, std::string>& pt_dict() {
  static const std::map<std::string, std::string> d = {
      {"dragão", "dragon"},   {"dragao", "dragon"},  {"espada", "sword"},
      {"escudo", "shield"},   {"poção", "potion"},   {"pocao", "potion"},
      {"caveira", "skull"},   {"fogo", "fire"},      {"gelo", "ice"},
      {"pedra", "stone"},     {"ouro", "gold"},      {"prata", "silver"},
      {"verde", "green"},     {"vermelho", "red"},   {"azul", "blue"},
      {"roxo", "purple"},     {"amarelo", "yellow"}, {"laranja", "orange"},
      {"preto", "black"},     {"branco", "white"},   {"cinza", "gray"},
      {"marrom", "brown"},    {"rosa", "pink"},      {"ciano", "cyan"},
      {"mago", "wizard"},     {"bruxo", "wizard"},   {"chapéu", "hat"},
      {"chapeu", "hat"},      {"machado", "axe"},    {"arco", "bow"},
      {"flecha", "arrow"},    {"lança", "spear"},    {"lanca", "spear"},
      {"martelo", "hammer"},  {"armadura", "armor"}, {"elmo", "helmet"},
      {"bota", "boot"},       {"chave", "key"},      {"baú", "chest"},
      {"bau", "chest"},       {"tesouro", "treasure"}, {"moeda", "coin"},
      {"gema", "gem"},        {"joia", "jewel"},     {"coroa", "crown"},
      {"anel", "ring"},       {"varinha", "wand"},   {"estrela", "star"},
      {"lua", "moon"},        {"sol", "sun"},        {"nuvem", "cloud"},
      {"planta", "plant"},    {"flor", "flower"},    {"árvore", "tree"},
      {"arvore", "tree"},     {"cogumelo", "mushroom"}, {"maçã", "apple"},
      {"peixe", "fish"},      {"gato", "cat"},       {"cachorro", "dog"},
      {"pássaro", "bird"},    {"passaro", "bird"},   {"cobra", "snake"},
      {"rato", "mouse"},      {"monstro", "monster"}, {"fantasma", "ghost"},
      {"zumbi", "zombie"},    {"esqueleto", "skeleton"}, {"robô", "robot"},
      {"robo", "robot"},      {"nave", "spaceship"}, {"carro", "car"},
      {"casa", "house"},      {"castelo", "castle"}, {"porta", "door"},
      {"fogueira", "campfire"}, {"pequeno", "small"}, {"grande", "large"},
      {"bonito", "beautiful"},
      {"dourado", "golden"},  {"dourada", "golden"},  {"prateado", "silver"},
      {"prateada", "silver"},  {"flamejante", "flaming"}, {"mágico", "magical"},
      {"magico", "magical"},   {"mágica", "magical"},  {"sagrado", "holy"},
      {"escuro", "dark"},      {"escura", "dark"},     {"brilhante", "shiny"},
      {"lendário", "legendary"}, {"lendario", "legendary"}, {"venenoso", "poisonous"},
      {"gigante", "giant"},    {"cavaleiro", "knight"}, {"arqueiro", "archer"},
      {"guerreiro", "warrior"}, {"feiticeiro", "sorcerer"}, {"feiticeira", "sorceress"},
      {"morcego", "bat"},      {"aranha", "spider"},   {"lobo", "wolf"},
      {"urso", "bear"},        {"cavalo", "horse"},   {"cabra", "goat"},
      {"vaca", "cow"},         {"porco", "pig"},      {"galinha", "chicken"},
      {"tubarão", "shark"},    {"tubarao", "shark"},  {"polvo", "octopus"},
      {"tartaruga", "turtle"}, {"sapo", "frog"},      {"lagarto", "lizard"},
      {"abelha", "bee"},       {"borboleta", "butterfly"}, {"cacto", "cactus"},
      {"folha", "leaf"},       {"semente", "seed"},   {"fruta", "fruit"},
      {"uva", "grape"},        {"cenoura", "carrot"}, {"pão", "bread"},
      {"queijo", "cheese"},    {"bolo", "cake"},      {"rocha", "rock"},
      {"veneno", "poison"},    {"água", "water"},     {"terra", "earth"},
      {"vento", "wind"},       {"raio", "lightning"}, {"tempestade", "storm"},
      {"coração", "heart"},    {"coracao", "heart"},  {"bandeira", "flag"},
      {"mapa", "map"},         {"bússola", "compass"}, {"bussola", "compass"},
      {"relógio", "clock"},    {"relogio", "clock"},  {"ampulheta", "hourglass"},
      {"lâmpada", "lamp"},     {"lampada", "lamp"},   {"tocha", "torch"},
      {"vela", "candle"},      {"bomba", "bomb"},     {"osso", "bone"},
      {"asa", "wing"},         {"cauda", "tail"},     {"chifre", "horn"},
      {"olho", "eye"},         {"dente", "tooth"},    {"garra", "claw"},
      {"escama", "scale"},     {"roda", "wheel"},     {"foguete", "rocket"},
      {"trem", "train"},       {"barco", "boat"},     {"navio", "ship"},
      {"carruagem", "carriage"}, {"ponte", "bridge"}, {"portão", "gate"},
      {"portao", "gate"},      {"muralha", "wall"},   {"trono", "throne"},
      {"mesa", "table"},       {"cadeira", "chair"},  {"cama", "bed"},
      {"livro", "book"},       {"pergaminho", "scroll"}, {"espelho", "mirror"},
      {"chama", "flame"},      {"fumça", "smoke"},    {"fumaça", "smoke"},
      {"areia", "sand"},       {"neve", "snow"},      {"chuva", "rain"},
      {"sangue", "blood"},     {"carne", "meat"},     {"osso", "bone"},
  };
  return d;
}

bool is_descriptor(const std::string& w) {
  static const std::vector<std::string> words = {
      "red",   "blue",  "green", "yellow", "orange", "purple", "pink",
      "cyan",  "black", "white", "gray",   "grey",   "brown",  "golden",
      "silver", "gold", "bronze", "copper", "iron",  "steel",  "wooden",
      "stone", "crystal", "glass", "fire", "ice",   "water",  "earth",
      "wind",  "dark",  "light", "holy",   "evil",   "magical", "magic",
      "shiny", "glowing", "flaming", "frozen", "legendary", "poisonous",
      "giant", "small", "large", "tiny", "beautiful", "ancient", "cursed",
      "treasure", "diamond", "ruby", "emerald", "sapphire", "pearl"};
  return std::find(words.begin(), words.end(), w) != words.end();
}

bool is_pt_stopword(const std::string& w) {
  return w == "de" || w == "do" || w == "da" || w == "dos" || w == "das" ||
         w == "of";
}

// The caption corpus is English, so "sword golden" should become "golden
// sword" and "shield de silver" should become "silver shield".  This is a
// small, deterministic reordering pass; unknown words are left untouched.
std::string reorder_english(const std::vector<std::string>& in) {
  std::vector<std::string> w;
  for (const auto& x : in)
    if (!is_pt_stopword(x)) w.push_back(x);
  if (w.size() < 2) return w.empty() ? std::string() : w[0];

  size_t art = 0;
  const std::string first = w[0];
  if (first == "a" || first == "an" || first == "the") art = 1;
  size_t start = w.size();
  while (start > art && is_descriptor(w[start - 1])) --start;
  if (start > art && start < w.size()) {
    std::vector<std::string> out;
    out.insert(out.end(), w.begin(), w.begin() + art);
    out.insert(out.end(), w.begin() + start, w.end());
    out.insert(out.end(), w.begin() + art, w.begin() + start);
    w.swap(out);
  }

  std::string out;
  for (const auto& x : w) {
    if (!out.empty()) out.push_back(' ');
    out += x;
  }
  return out;
}

std::string translate_pt(const std::string& s) {
  std::vector<std::string> words;
  std::string word;
  auto flush = [&]() {
    if (word.empty()) return;
    std::string low = word;
    for (auto& c : low)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const auto it = pt_dict().find(low);
    words.push_back(it != pt_dict().end() ? it->second : word);
    word.clear();
  };
  for (char c : s) {
    if (c == ' ' || c == '\t' || c == '\n') {
      flush();
    } else {
      word.push_back(c);
    }
  }
  flush();
  return reorder_english(words);
}

}  // namespace

int main(int argc, char** argv) {
  const char* prompts = argval(argc, argv, "--prompt", "a red dragon");
  const char* out = argval(argc, argv, "--out", "runs/sample.png");
  const char* dir = argval(argc, argv, "--dir", "");
  const char* bpepath = argval(argc, argv, "--bpe", "data/bpe.txt");
  const char* vqpath = argval(argc, argv, "--vq", "runs/vq.bin");
  const char* lmpath = argval(argc, argv, "--lm", "runs/lm.bin");
  const int per_prompt = argi(argc, argv, "--n", 4);
  const int steps = argi(argc, argv, "--steps", 16);
  const int colors = argi(argc, argv, "--colors", 32);
  const int top_k = argi(argc, argv, "--top-k", 64);
  const int seed = argi(argc, argv, "--seed", 1);
  const double cfg = argf(argc, argv, "--cfg", 4.0);
  const double temp = argf(argc, argv, "--temp", 0.9);

  Bpe bpe;
  if (!bpe.load(bpepath)) {
    std::fprintf(stderr, "cannot load %s\n", bpepath);
    return 1;
  }
  Rng rng(seed);

  uint64_t vs = 0;
  std::string vm;
  if (!peek_ckpt(vqpath, &vs, &vm)) {
    std::fprintf(stderr, "cannot read %s\n", vqpath);
    return 1;
  }
  VQVAE vq;
  vq.size = meta_int(vm, "size", 32);
  vq.enc = meta_int(vm, "enc", 64);
  vq.D = meta_int(vm, "D", 64);
  vq.K = meta_int(vm, "K", 1024);
  vq.init(rng);
  if (!load_ckpt(vqpath, vq_entries(vq), &vs, &vm, false)) {
    std::fprintf(stderr, "cannot load %s\n", vqpath);
    return 1;
  }

  uint64_t ls = 0;
  std::string lm_meta;
  if (!peek_ckpt(lmpath, &ls, &lm_meta)) {
    std::fprintf(stderr, "cannot read %s\n", lmpath);
    return 1;
  }
  LM lm;
  lm.vocab = bpe.vocab_size;
  lm.K = meta_int(lm_meta, "K", 1024);
  lm.T_img = meta_int(lm_meta, "T_img", 64);
  lm.T_txt = meta_int(lm_meta, "T_txt", argi(argc, argv, "--t-txt", 24));
  lm.d = meta_int(lm_meta, "d", argi(argc, argv, "--d", 128));
  lm.layers = meta_int(lm_meta, "layers", argi(argc, argv, "--layers", 4));
  lm.heads = meta_int(lm_meta, "heads", argi(argc, argv, "--heads", 4));
  lm.hidden = meta_int(lm_meta, "hidden", argi(argc, argv, "--hidden", 512));
  lm.pad_id = Bpe::PAD;
  lm.init(rng);
  std::vector<CkptEntry> entries;
  lm.params(entries);
  if (!load_ckpt(lmpath, entries, &ls, &lm_meta, false)) {
    std::fprintf(stderr, "cannot load %s\n", lmpath);
    return 1;
  }
  std::printf("vq step %llu, lm step %llu\n",
              static_cast<unsigned long long>(vs),
              static_cast<unsigned long long>(ls));

  std::vector<std::string> plist;
  {
    std::string cur;
    for (const char* p = prompts; *p; ++p) {
      if (*p == '|') {
        plist.push_back(cur);
        cur.clear();
      } else {
        cur.push_back(*p);
      }
    }
    if (!cur.empty()) plist.push_back(cur);
  }

  std::vector<Image> imgs;
  int k = 0;
  for (const auto& raw : plist) {
    const std::string caption = translate_pt(raw);
    const auto ids = bpe.prefix(caption, lm.T_txt);
    for (int i = 0; i < per_prompt; ++i) {
      std::vector<int> codes;
      const double t0 = now_s();
      lm.generate(ids, steps, static_cast<float>(cfg), static_cast<float>(temp),
                  top_k, rng, codes);
      std::vector<float> px;
      vq.decode_codes(codes, px);
      Image img = rgba_from_floats(px, vq.size, vq.size, 128);
      quantize_rgba(img, colors);
      imgs.push_back(img);
      std::printf("[%d] \"%s\" (%s) %.2fs codes:", k, raw.c_str(), caption.c_str(),
                  now_s() - t0);
      for (int j = 0; j < 8; ++j) std::printf(" %d", codes[j]);
      std::printf(" ...\n");
      if (*dir) {
        char path[512];
        std::snprintf(path, sizeof(path), "%s/%03d.png", dir, k);
        save_png(path, img);
      }
      ++k;
    }
  }
  const int cols = std::min<int>(4, static_cast<int>(imgs.size()));
  if (!save_grid(out, imgs, std::max(1, cols), 6)) {
    std::fprintf(stderr, "failed to write %s\n", out);
    return 1;
  }
  std::printf("wrote %s (%zu sprites)\n", out, imgs.size());
  return 0;
}
