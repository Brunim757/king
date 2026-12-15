# King — pixel-art sprite generator, from scratch

A text-to-sprite model written in C++ from scratch: hand-written layers,
hand-written backpropagation, hand-written optimiser, hand-written PNG writer.
No PyTorch, no TensorFlow, no ONNX, no ML frameworks. The only runtime
dependency is OpenMP.

## Target

- **32×32 RGBA**, full colour and transparency from the start (no fixed palette).
- **Text conditioned**: `"dragão"`, `"a red dragon"`, `"golden sword"`.
- **Pixel-art finish**: an adaptive per-sprite palette (32 colours by default)
  removes interpolation noise from the VQ decoder; `--colors 0` keeps the raw
  RGBA output.
- **Fast sampling**: 64 visual tokens decoded in parallel (MaskGIT), not 1024
  pixels one at a time.
- **Continuous training** on GitHub Actions from the latest checkpoint, on a
  cron schedule.

## Modelo pronto (download)

Os checkpoints atuais ficam na release [`ckpt`](https://github.com/Brunim757/king/releases/tag/ckpt),
atualizada ao fim de cada treino:

- [`king-model.zip`](https://github.com/Brunim757/king/releases/download/ckpt/king-model.zip) — os três arquivos abaixo juntos
- [`lm.bin`](https://github.com/Brunim757/king/releases/download/ckpt/lm.bin) — gerador MaskGIT (etapa 2)
- [`vq.bin`](https://github.com/Brunim757/king/releases/download/ckpt/vq.bin) — tokenizador VQ-VAE (etapa 1)
- [`bpe.txt`](https://github.com/Brunim757/king/releases/download/ckpt/bpe.txt) — tokenizador de texto BPE

O mesmo modelo também é anexado em cada artifact `king-<run_number>` da página
da run do Actions. Depois de compilar:

```bash
unzip king-model.zip -d runs/
./build/king_generate --bpe runs/bpe.txt --vq runs/vq.bin --lm runs/lm.bin \
  --prompt "dragão" --n 4 --steps 16 --cfg 4.0 --colors 32 --out runs/sample.png
```

`--prompt` accepts `|` to generate several prompts in one grid. Portuguese is
translated and reordered to the English caption style (`"espada dourada"` →
`"golden sword"`). Use `--colors 0` for the raw, unquantised RGBA output.

## Architecture

```
caption ──BPE──> text prefix ─┐
                              ▼
  32×32 RGBA ──VQ-VAE──> 8×8 codes (64 tokens)
                              │
                              ▼
              MaskGIT bidirectional transformer
              (text prefix + masked image tokens)
                              │
                              ▼
                    VQ-VAE decoder ──> PNG
```

**Stage 1 — VQ-VAE tokenizer.** Conv encoder `32×32×4 -> 8×8×64`, codebook
`K=1024`, conv-transpose decoder. L1 reconstruction, straight-through
quantisation with commitment loss, dead-code reseeding. NHWC layout with
im2col GEMM so the phone and the CI runner use the same fast path.

**Stage 2 — MaskGIT generator.** A bidirectional transformer (`d=128`, 4 layers,
4 heads, MLP 512) over 24 text tokens followed by 64 image tokens. Training
masks a random number of image tokens and predicts them with cross-entropy.
Classifier-free guidance: the text prefix is dropped for 10% of examples, and
sampling mixes conditional/unconditional logits. Sampling starts fully masked
and unmasks the most confident positions over ~12 steps with a cosine schedule.

**Text.** Byte-level BPE trained on the captions (no `<unk>`; any language and
typos are representable). Portuguese prompt words are mapped to the English
caption vocabulary before tokenisation.

## Data

Real, downloaded, captioned datasets — nothing synthetic is checked in.

| source | licence | size | use |
| --- | --- | --- | --- |
| `Angais/pixel-art-atlas-1.4m` | CC0 | 1.4M 16×16 sprites, 6194 subjects | primary, subject-balanced |
| `azygod/pixelart-172k` | MIT | 172k 32×32 icons | hash-sampled mix for sharper colour |

`scripts/fetch_data.py` decodes the Angais palette-token archive (one 259 MB
zip, no PNG decoding) and balances train rows per subject. Fantasy/game
subjects (`dragon`, `sword`, `knight`, `potion`, …) get a much larger cap so
those prompts have real support. Azygod is mixed in at a fixed hash fraction.
The result is packed once and cached by CI:

- `data/images.raw` — `32*32*4` bytes per sprite
- `data/captions.txt` — one caption per line, same order
- `data/val.raw`, `data/val.txt` — held-out split
- `data/codes.u16` — 64 `uint16` VQ codes per sprite (frozen tokenizer output)

## Training

Everything runs on GitHub Actions (`.github/workflows/train.yml`) every 6 hours:

1. restore dataset + checkpoint caches, build, run gradient checks;
2. train the VQ tokenizer (60 min on the first run, frozen afterwards);
3. recompute `codes.u16` only when the VQ checkpoint changed;
4. train the MaskGIT LM for the rest of the job budget, resuming `runs/lm.bin`;
5. sample a fixed prompt grid, upload previews + checkpoints as the workflow
   artifact `king-<run_number>`, and back up `lm.bin`, `vq.bin`, `bpe.txt` and
   `king-model.zip` to the `ckpt` release.

Checkpoints and the dataset are stored in the Actions cache (and mirrored to the
`ckpt` release). Training never restarts from scratch: if a checkpoint exists
but cannot be loaded, the trainer refuses to run instead of silently
reinitialising.

Manual run with extra tokenizer work:

```bash
gh workflow run train.yml -f vq_minutes=60 -f fresh_codes=1
```

Local (light) use:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

./build/king_gradcheck          # all layer gradients
./build/king_train_bpe --captions data/captions.txt --out data/bpe.txt --vocab 1536
./build/king_train_vq --data data/images.raw --val data/val.raw --out runs/vq.bin --minutes 20
./build/king_dump_codes --images data/images.raw --vq runs/vq.bin --out data/codes.u16 --meta data/codes.meta
./build/king_train_lm --codes data/codes.u16 --captions data/captions.txt --bpe data/bpe.txt --vq runs/vq.bin --out runs/lm.bin --minutes 20
./build/king_generate --prompt "dragão" --n 4 --steps 16 --cfg 4.0 --colors 32 --out runs/sample.png
```

## Layout

```
include/king/nn.hpp     Linear, LayerNorm, Attention, MLP, Block, Conv2d, ConvT2d
include/king/gemm.hpp   blocked OpenMP GEMM kernels
include/king/vq.hpp     VQ-VAE model
include/king/lm.hpp     MaskGIT transformer
include/king/bpe.hpp    byte-level BPE
include/king/ckpt.hpp   checkpoint save/load (weights + AdamW moments + step)
src/                    implementations + PNG I/O
apps/                   trainers, dump/generate tools, benchmarks, gradcheck
scripts/fetch_data.py   dataset download + packing
```
