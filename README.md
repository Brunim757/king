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

## King v3 (treino contínuo, ativo)

O v3 é o modelo **pequeno** que rende mais por hora de CPU: mesmo tokenizer VQ
do v2 (8×8×64) e mesmo corpus limpo, mas um LM de ~2,6M (`d=192`, 4 camadas, 6
heads). O v2 de 12M aprendia um pouco mais por passo, porém rodava ~9× mais
devagar no runner (CPU, 4 threads); em tempo de parede o pequeno chega antes em
sprites bons. Release: [`ckpt-v3`](https://github.com/Brunim757/king/releases/tag/ckpt-v3).

- `lm.bin` — MaskGIT de **~2,6M de parâmetros** (`d=192`, 4 camadas, 6 heads, MLP 768)
- `vq.bin` — tokenizer VQ-VAE 8×8 (o mesmo do v1/v2)
- `bpe.txt` — BPE de 2048 tokens

```bash
unzip king-v3-model.zip -d runs/v3
./build/king_generate --bpe runs/v3/bpe.txt --vq runs/v3/vq.bin \
  --lm runs/v3/lm.bin --prompt "dragão" --n 4 --steps 20 --cfg 5.0 \
  --top-k 64 --colors 32 --out runs/v3/sample.png
```

O v3 reaproveita o cache de dados e os códigos VQ congelados do v2, então cada
run começa a treinar o LM quase imediatamente. O v2 12M está **pausado** (só
`workflow_dispatch`).

## King v2 (12M, pausado)

A segunda geração está na release [`ckpt-v2`](https://github.com/Brunim757/king/releases/tag/ckpt-v2):

- [`king-v2-model.zip`](https://github.com/Brunim757/king/releases/download/ckpt-v2/king-v2-model.zip) — modelo completo
- `lm.bin` — MaskGIT com **12,1M de parâmetros** (`d=384`, 6 camadas, 8 heads, MLP 1536)
- `vq.bin` — tokenizer VQ-VAE 8×8 (o mesmo tokenizer do v1)
- `bpe.txt` — BPE de 2048 tokens

```bash
unzip king-v2-model.zip -d runs/v2
./build/king_generate --bpe runs/v2/bpe.txt --vq runs/v2/vq.bin \
  --lm runs/v2/lm.bin --prompt "dragão" --n 4 --steps 20 --cfg 5.0 \
  --top-k 64 --colors 32 --out runs/v2/sample.png
```

O sampler lê a arquitetura do próprio checkpoint; não é preciso passar `--d`,
`--layers` nem `--t-txt`. O v2 treinava em paralelo ao v1
(`.github/workflows/train_v2.yml`) sem misturar caches nem checkpoints, mas foi
pausado em favor do v3: num runner CPU o ganho de CE por passo não compensava o
throughput ~9× menor.

## Modelo v1 (download)

Os checkpoints do v1 ficam na release [`ckpt`](https://github.com/Brunim757/king/releases/tag/ckpt),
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
  --prompt "dragão" --n 4 --steps 16 --cfg 4.0 --top-k 64 --colors 32 \
  --out runs/sample.png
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

**Stage 2 — MaskGIT generator.** A bidirectional transformer over a text prefix
followed by 64 image tokens. Training masks a random number of image tokens and
predicts them with cross-entropy. Classifier-free guidance: the text prefix is
dropped for 10% of examples, and sampling mixes conditional/unconditional
logits. Sampling starts fully masked and unmasks the most confident positions
over ~20 steps with a cosine schedule.

| version | text | transformer | params | release |
| --- | --- | --- | --- | --- |
| v1 | 24 tokens | `d=128`, 4 layers, 4 heads, MLP 512 | 1.5M | `ckpt` |
| v2 | 32 tokens | `d=384`, 6 layers, 8 heads, MLP 1536 | 12.1M | `ckpt-v2` |
| v3 | 24 tokens | `d=192`, 4 layers, 6 heads, MLP 768 | 2.6M | `ckpt-v3` |

The sampler restricts each step to the top-k most likely codes (`--top-k 64`
by default), which removes low-probability colour noise. The confidence score
is a real probability, so mask ordering is also less noisy than in v1.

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

`scripts/fetch_data_v2.py` uses a wider Angais cap and **all 172k native 32×32
azygod icons**, and strips the `"pixel art icon of a …"` boilerplate from their
captions. That gives the larger LM cleaner prompts such as `"mint green
computer monitor"` and `"golden sword"`. The result is packed once and cached
by CI (`data/` for v1, `data_v2/` for v2 and v3):

- `data/images.raw` — `32*32*4` bytes per sprite
- `data/captions.txt` — one caption per line, same order
- `data/val.raw`, `data/val.txt` — held-out split
- `data/codes.u16` — 64 `uint16` VQ codes per sprite (frozen tokenizer output)

## Training

Everything runs on GitHub Actions. Independent pipelines share the same C++ code:

| workflow | model | cache dir | release |
| --- | --- | --- | --- |
| `train.yml` | v1, 1.5M | `runs/` | `ckpt` |
| `train_v3.yml` | v3, 2.6M (ativo) | `runs/v3/` | `ckpt-v3` |
| `train_v2.yml` | v2, 12.1M (pausado) | `runs/v2/` | `ckpt-v2` |

Each run:

1. restores dataset + checkpoint caches, builds, runs gradient checks;
2. trains or freezes the VQ tokenizer;
3. recomputes `codes.u16` only when the VQ checkpoint changed;
4. trains the MaskGIT LM for the rest of the job budget, resuming the
   checkpoint and refusing to start from scratch if it exists but is corrupt;
5. samples a fixed prompt grid, uploads previews + weights as an artifact, and
   backs the model up to the matching release.

Checkpoints and the dataset are stored in the Actions cache and mirrored to the
matching release (`ckpt` / `ckpt-v2` / `ckpt-v3`). Training never restarts from scratch: if
a checkpoint exists but cannot be loaded, the trainer refuses to run instead of
silently reinitialising.

Manual runs:

```bash
gh workflow run train.yml -f vq_minutes=60 -f fresh_codes=1
gh workflow run train_v3.yml -f job_minutes=330
gh workflow run train_v2.yml -f job_minutes=330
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
./build/king_generate --prompt "dragão" --n 4 --steps 16 --cfg 4.0 --top-k 64 --colors 32 --out runs/sample.png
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
scripts/fetch_data.py   dataset download + packing (v1)
scripts/fetch_data_v2.py dataset v2: full native 32x32 azygod + clean captions
```
