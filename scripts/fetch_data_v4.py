#!/usr/bin/env python3
"""King v4 dataset: native 32x32 only + fantasy tiles.

v3's corpus was 74% Angais 16x16 sprites stretched 2x with NEAREST, so the
model learned 2x2 blocks, and azygod has no dragons.  v4 keeps only sprites
that are already 32x32:

* azygod/pixelart-172k (MIT)  - crisp 32x32 icons, colour-rich captions.
* crawl-ref rltiles (public domain RLTiles) - native 32x32 fantasy tiles
  (dragons, weapons, potions, armour, monsters), captioned from file names.
  The tiles are small in number, so they are repeated `--dcss-repeat` times in
  the training stream: fantasy prompts are the point of the model.

Alpha is thresholded at 128 in both sources so the training target matches
what the generator emits (binary alpha); DCSS's semi-transparent drop shadows
are dropped instead of being learned as grey blobs.  Output format matches
fetch_data.py: images.raw, captions.txt, val.raw, val.txt, .manifest.
"""
import argparse
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_data as v1  # noqa: E402
import fetch_data_v2 as v2  # noqa: E402

SIZE = v1.SIZE
STRIDE = v1.STRIDE

RLTILES_REPO = "https://github.com/crawl-ref/crawl-ref.git"
RLTILES_PATH = "crawl-ref/source/rltiles"
DCSS_TOP = ("mon", "item")
DCSS_SKIP = ("mon/tentacles",)
DCSS_MAX_PER_CAPTION = 4
DCSS_VAL_MOD = 20  # 1/20 of the tiles go to val

AZY_MAX_PER_CAPTION = 12
AZY_MIN_OPAQUE = 32
AZY_VAL_LIMIT = 256

COLOR_WORDS = set("""
black white red blue green yellow orange purple pink brown grey gray cyan teal
gold golden silver bronze brass copper iron steel glass crystal clay agate
coral diamond emerald ruby sapphire amethyst beryl bone granite ivory jade
marble obsidian pearl porcelain amber azure crimson scarlet violet indigo
turquoise magenta dark light pale bright deep clear cloudy bubbly fizzy
effervescent brilliant fluorescent smoky murky sparkling shining
""".split())

LEAF_NOUN = {
    "ring": "ring", "amulet": "amulet", "potion": "potion", "wand": "wand",
    "staff": "staff", "scroll": "scroll", "book": "book", "gem": "gem",
    "food": "food", "talisman": "talisman", "rod": "rod", "gizmo": "gizmo",
    "gold": "gold",
}


def binarize(im):
    """RGBA image -> 32x32 binary-alpha raw bytes.  Returns (bytes, opaque)."""
    import numpy as np
    from PIL import Image

    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.NEAREST)
    arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
    mask = arr[:, :, 3] >= 128
    arr[~mask] = 0
    arr[:, :, 3] = np.where(mask, 255, 0)
    return arr.tobytes(), int(mask.sum())


class Sink:
    def __init__(self, out, raw_name, cap_name):
        self.raw = open(os.path.join(out, raw_name), "ab")
        self.caps = open(os.path.join(out, cap_name), "a", encoding="utf-8")
        self.n = 0

    def add(self, raw, caption, repeat=1):
        for _ in range(repeat):
            self.raw.write(raw)
            self.caps.write(caption + "\n")
            self.n += 1

    def close(self):
        self.raw.close()
        self.caps.close()


def dcss_caption(rel):
    parts = rel.split("/")
    stem = os.path.splitext(parts[-1])[0]
    stem = re.sub(r"\d+$", "", stem)
    stem = stem.replace("_", " ").replace("-", " ").strip()
    stem = re.sub(r"^(urand|i) ", "", stem)
    stem = " ".join(stem.split())
    leaf = parts[1] if len(parts) > 2 else ""
    noun = LEAF_NOUN.get(leaf)
    if noun and stem and all(w in COLOR_WORDS for w in stem.split()):
        stem = f"{stem} {noun}"
    return stem


def fetch_rltiles(out):
    root = os.path.join(out, "src", "crawl-ref")
    tiles = os.path.join(root, RLTILES_PATH)
    if not os.path.isdir(tiles):
        v1.log("cloning crawl-ref rltiles (sparse)")
        os.makedirs(os.path.dirname(root), exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             RLTILES_REPO, root],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        subprocess.run(
            ["git", "-C", root, "sparse-checkout", "set", RLTILES_PATH],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return tiles


def dcss_split(tiles, out, repeat):
    from PIL import Image

    train = Sink(out, "images.raw", "captions.txt")
    val = Sink(out, "val.raw", "val.txt")
    seen = set()
    caps_seen = {}
    kept = skipped = 0
    rows = []
    for top in DCSS_TOP:
        base = os.path.join(tiles, top)
        if not os.path.isdir(base):
            continue
        for dirpath, _, files in os.walk(base):
            for name in sorted(files):
                if not name.endswith(".png"):
                    continue
                full = os.path.join(dirpath, name)
                rel = os.path.relpath(full, tiles).replace(os.sep, "/")
                if any(rel.startswith(p + "/") for p in DCSS_SKIP):
                    continue
                rows.append((rel, full))
    rows.sort()
    for rel, full in rows:
        try:
            im = Image.open(full)
        except Exception:
            continue
        if im.size != (SIZE, SIZE):
            skipped += 1
            continue
        cap = dcss_caption(rel)
        if not cap:
            skipped += 1
            continue
        try:
            raw, opaque = binarize(im)
        except Exception:
            continue
        if opaque < 16:
            skipped += 1
            continue
        h = hashlib.md5(raw).digest()
        if h in seen:
            skipped += 1
            continue
        seen.add(h)
        if zlib.crc32(rel.encode()) % DCSS_VAL_MOD == 0:
            if val.n < 400:
                val.add(raw, cap)
            continue
        n = caps_seen.get(cap, 0)
        if n >= DCSS_MAX_PER_CAPTION:
            skipped += 1
            continue
        caps_seen[cap] = n + 1
        train.add(raw, cap, repeat=repeat)
        kept += 1
    v1.log(f"dcss: kept {kept} unique train x{repeat} = {train.n}, {val.n} val, skipped {skipped}")
    train.close()
    val.close()
    return train.n, val.n


def azygod_split(out, max_shards=0):
    import pyarrow.parquet as pq
    from PIL import Image

    src = os.path.join(out, "src")
    train = Sink(out, "images.raw", "captions.txt")
    val = Sink(out, "val.raw", "val.txt")
    seen = set()
    caps_seen = {}
    kept = skipped = 0
    files = v1.azygod_files("train")
    if max_shards > 0:
        files = files[:max_shards]
    for f in files:
        p = v1.download(f"{v1.AZY_BASE}/{f}", os.path.join(src, f))
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=512, columns=["image", "text", "caption"]):
            d = batch.to_pydict()
            for i in range(len(d["image"])):
                cap = v2.clean_caption(d["text"][i] or d["caption"][i] or "")
                if not cap:
                    continue
                cell = d["image"][i]
                b = cell.get("bytes") if isinstance(cell, dict) else cell
                if not b:
                    continue
                try:
                    im = Image.open(io.BytesIO(b)).convert("RGBA")
                except Exception:
                    continue
                raw, opaque = binarize(im)
                if opaque < AZY_MIN_OPAQUE:
                    skipped += 1
                    continue
                h = hashlib.md5(raw).digest()
                if h in seen:
                    skipped += 1
                    continue
                seen.add(h)
                n = caps_seen.get(cap, 0)
                if n >= AZY_MAX_PER_CAPTION:
                    skipped += 1
                    continue
                caps_seen[cap] = n + 1
                train.add(raw, cap)
                kept += 1
        v1.log(f"azygod-v4: {f} -> {kept} rows so far")
        os.remove(p)
    # val split
    p = v1.download(f"{v1.AZY_BASE}/val-00000-of-00001.parquet",
                    os.path.join(src, "azygod-val.parquet"))
    pf = pq.ParquetFile(p)
    for batch in pf.iter_batches(batch_size=256, columns=["image", "text", "caption"]):
        d = batch.to_pydict()
        for i in range(len(d["image"])):
            if val.n >= AZY_VAL_LIMIT:
                break
            cap = v2.clean_caption(d["text"][i] or d["caption"][i] or "")
            cell = d["image"][i]
            b = cell.get("bytes") if isinstance(cell, dict) else cell
            if not cap or not b:
                continue
            try:
                im = Image.open(io.BytesIO(b)).convert("RGBA")
            except Exception:
                continue
            raw, opaque = binarize(im)
            if opaque < AZY_MIN_OPAQUE:
                continue
            h = hashlib.md5(raw).digest()
            if h in seen:
                continue
            seen.add(h)
            val.add(raw, cap)
        if val.n >= AZY_VAL_LIMIT:
            break
    os.remove(p)
    v1.log(f"azygod-v4: kept {kept} train, {val.n} val (with dcss), skipped {skipped}")
    train.close()
    val.close()
    return kept, val.n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_v4")
    ap.add_argument("--dcss-repeat", type=int, default=8)
    ap.add_argument("--max-shards", type=int, default=0,
                    help="debug: only this many azygod shards (0 = all)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    params = {"v": 4, "dcss_repeat": args.dcss_repeat,
              "azy_cap": AZY_MAX_PER_CAPTION, "dcss_cap": DCSS_MAX_PER_CAPTION,
              "alpha": 128, "sources": "azygod+dcss"}
    man_path = os.path.join(args.out, ".manifest")
    need = ["images.raw", "captions.txt", "val.raw", "val.txt"]
    if not args.force and os.path.exists(man_path) and all(
            os.path.exists(os.path.join(args.out, f)) for f in need):
        try:
            old = json.load(open(man_path))
        except Exception:
            old = {}
        if old.get("params") == params:
            v1.log(f"data v4 ready: {old.get('images')} train, {old.get('val')} val")
            return 0

    for f in need:
        try:
            os.remove(os.path.join(args.out, f))
        except OSError:
            pass

    # DCSS first (it fills val up to 400), then azygod val after.
    tiles = fetch_rltiles(args.out)
    nd, nvd = dcss_split(tiles, args.out, args.dcss_repeat)
    nz, nvz = azygod_split(args.out, args.max_shards)
    n = nd + nz
    nv = nvd + nvz

    ncaps = sum(1 for _ in open(os.path.join(args.out, "captions.txt"), encoding="utf-8"))
    if ncaps != n:
        raise SystemExit(f"captions ({ncaps}) != images ({n})")
    nval = sum(1 for _ in open(os.path.join(args.out, "val.txt"), encoding="utf-8"))
    if nval != nv:
        raise SystemExit(f"val captions ({nval}) != val images ({nv})")
    json.dump({"params": params, "images": n, "val": nv}, open(man_path, "w"))
    v1.log(f"done v4: {n} train ({n * STRIDE / 1e6:.0f} MB), {nv} val")
    return 0


if __name__ == "__main__":
    sys.exit(main())
