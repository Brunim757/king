#!/usr/bin/env python3
"""Download captioned pixel-art datasets and dump raw 32x32 RGBA + captions.

    python3 scripts/fetch_data.py --out data

Sources
-------
* Angais/pixel-art-atlas-1.4m  (CC0)  native 16x16 sprites, 6194 subjects.
  Download is a single 259 MB zip of palette tokens (`tokens.npy`), so decoding
  1.4M sprites costs no PNG work.  Training rows are balanced per subject and
  fantasy/game subjects get a larger cap so prompts like "dragon" or "sword"
  have real support.
* azygod/pixelart-172k (MIT)  native 32x32 icons with short captions.  A fixed
  hash fraction is mixed in for sharp, high-colour detail.

Outputs
-------
data/images.raw  32*32*4 bytes per sprite, source order (trainer shuffles)
data/captions.txt  one caption per line
data/val.raw      held-out split
data/val.txt
data/.manifest    params + counts; matching manifest makes the script a no-op
"""
import argparse
import io
import json
import os
import sys
import urllib.request
import zipfile
import zlib

import numpy as np

ANG_ZIP = "pixel-art-16x16-1.4m.zip"
ANG_BASE = "https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m/resolve/main"
AZY_BASE = "https://huggingface.co/datasets/azygod/pixelart-172k/resolve/main/data"

SIZE = 32
NATIVE = 16
STRIDE = SIZE * SIZE * 4

# Subjects matching these words get the bigger per-subject cap.  Fair support
# for game/fantasy prompts matters more than perfectly uniform furniture.
BOOST_WORDS = """
dragon wyrm drake sword blade knife dagger axe hammer mace spear lance halberd
bow arrow quiver shield armor armour helmet helm boots gloves gauntlet ring
amulet necklace staff wand potion elixir brew scroll spell rune gem crystal
jewel crown tiara coin gold money chest key lock gate door castle tower
fortress house hut tent bridge well fountain statue obelisk portal torch
campfire lantern candle bomb skull bone skeleton zombie ghost spirit demon
devil angel slime goblin orc troll ogre elf dwarf fairy vampire werewolf
knight wizard mage witch sorcerer sorceress warlock warrior archer rogue thief
paladin cleric monk bard king queen princess prince jester merchant blacksmith
monster beast creature golem elemental titan minotaur cyclops gnome imp
bat rat spider snake serpent worm wolf fox bear boar horse unicorn pegasus
fish shark whale octopus crab turtle frog lizard bird owl raven chicken cat
dog cow pig sheep goat rabbit mouse deer mushroom flower tree plant cactus
leaf seed fruit apple potion rock stone crystal lava fire ice water poison
star moon sun cloud heart flag shield banner map compass telescope hourglass
""".split()
BOOST = frozenset(BOOST_WORDS)


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def download(url, dest):
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    log(f"download {url}")
    tmp = dest + ".part"
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("content-length") or 0)
        got = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            got += len(chunk)
            if total and got // (64 << 20) != (got - len(chunk)) // (64 << 20):
                log(f"  {got/1e6:.0f}/{total/1e6:.0f} MB")
    os.replace(tmp, dest)
    return dest


def subject_cap(subject, cap, boost_cap):
    words = subject.replace("-", " ").replace("/", " ").split()
    return boost_cap if any(w in BOOST for w in words) else cap


def ang_rows(caps, subjects, split, cap, boost_cap):
    """Select balanced train rows and a deterministic val sample."""
    train_counts = {}
    pick_train = []
    for i in range(len(caps)):
        if split[i] != 0:
            continue
        s = subjects[i]
        lim = subject_cap(s, cap, boost_cap)
        c = train_counts.get(s, 0)
        if c < lim:
            train_counts[s] = c + 1
            pick_train.append(i)
    val_idx = [i for i in range(len(caps)) if split[i] == 1]
    return pick_train, val_idx, train_counts


def write_rgba(rows, tokens, palette, raw, caps, size_name):
    """Decode palette tokens for `rows` in chunks and append to raw."""
    n = 0
    chunk = 2048
    for b in range(0, len(rows), chunk):
        idx = rows[b:b + chunk]
        t = np.asarray(tokens[idx])  # [m,256]
        rgb = palette[t]             # [m,256,3]
        rgba = np.concatenate(
            [rgb, ((t != 0).astype(np.uint8) * 255)[..., None]], axis=2)
        rgba[t == 0] = 0
        img = rgba.reshape(-1, NATIVE, NATIVE, 4)
        img = np.repeat(np.repeat(img, SIZE // NATIVE, axis=1), SIZE // NATIVE, axis=2)
        raw.write(np.ascontiguousarray(img).tobytes())
        n += len(idx)
        if n % 20000 == 0:
            log(f"  {size_name}: {n} sprites")
    return n


def do_angais(out, cap, boost_cap, limit, val_limit):
    src = os.path.join(out, "src")
    zpath = download(f"{ANG_BASE}/{ANG_ZIP}", os.path.join(src, ANG_ZIP))
    with zipfile.ZipFile(zpath) as z:
        z.extractall(src)
    tokens = np.load(os.path.join(src, "tokens.npy"), mmap_mode="r")
    palette = np.load(os.path.join(src, "palette.npy"))
    with open(os.path.join(src, "captions.json"), encoding="utf-8") as f:
        caps = json.load(f)
    with open(os.path.join(src, "objects.json"), encoding="utf-8") as f:
        subjects = json.load(f)
    split = np.load(os.path.join(src, "split.npy"))
    if len(caps) != len(tokens) or len(subjects) != len(caps):
        raise SystemExit(f"angais length mismatch: {len(tokens)} {len(caps)} {len(subjects)}")
    log(f"angais: {len(caps)} rows, {len(set(subjects))} subjects")

    train_idx, val_idx, counts = ang_rows(caps, subjects, split, cap, boost_cap)
    log(f"angais: selected {len(train_idx)} train rows "
        f"({sum(1 for c in counts.values() if c >= boost_cap)} boosted subjects)")
    if limit:
        train_idx = train_idx[:limit]
    if val_limit:
        step = max(1, len(val_idx) // val_limit)
        val_idx = val_idx[::step][:val_limit]

    raw = open(os.path.join(out, "images.raw"), "ab")
    n = write_rgba(train_idx, tokens, palette, raw, caps, "angais")
    raw.close()
    with open(os.path.join(out, "captions.txt"), "a", encoding="utf-8") as f:
        for i in train_idx:
            f.write(" ".join(caps[i].strip().split()) + "\n")

    vraw = open(os.path.join(out, "val.raw"), "ab")
    nv = write_rgba(val_idx, tokens, palette, vraw, caps, "angais-val")
    vraw.close()
    with open(os.path.join(out, "val.txt"), "a", encoding="utf-8") as f:
        for i in val_idx:
            f.write(" ".join(caps[i].strip().split()) + "\n")

    for name in ("tokens.npy", "captions.json", "objects.json", "split.npy"):
        try:
            os.remove(os.path.join(src, name))
        except OSError:
            pass
    return n, nv


def parquet_rows(zpath, frac, with_image, limit=0, row_no=0):
    import pyarrow.parquet as pq
    from PIL import Image
    pf = pq.ParquetFile(zpath)
    cols = ["image", "text", "caption"] if with_image else ["text", "caption"]
    out = []
    for batch in pf.iter_batches(batch_size=256, columns=cols):
        d = batch.to_pydict()
        for i in range(len(d[cols[0]])):
            row_no += 1
            txt = (d["text"][i] or d["caption"][i] or "").strip()
            txt = " ".join(txt.split())
            # Hash the row index too: identical captions (e.g. "steel sword")
            # must not be selected or dropped as a block.
            if not txt or zlib.crc32(f"{row_no}:{txt}".encode()) % 1000 >= frac:
                continue
            rec = [txt]
            if with_image:
                cell = d["image"][i]
                b = cell.get("bytes") if isinstance(cell, dict) else cell
                if not b:
                    continue
                try:
                    im = Image.open(io.BytesIO(b)).convert("RGBA")
                except Exception:
                    continue
                if im.size != (SIZE, SIZE):
                    im = im.resize((SIZE, SIZE), Image.NEAREST)
                rec.insert(0, im.tobytes())
            else:
                rec.insert(0, None)
            out.append(rec)
            if limit and len(out) >= limit:
                return out, row_no
    return out, row_no


def azygod_files(split):
    if split == "train":
        return [f"train-0000{i}-of-00004.parquet" for i in range(4)]
    return ["val-00000-of-00001.parquet"]


def do_azygod(out, frac, limit):
    src = os.path.join(out, "src")
    train = []
    row_no = 0
    for f in azygod_files("train"):
        p = download(f"{AZY_BASE}/{f}", os.path.join(src, f))
        part, row_no = parquet_rows(
            p, frac, True, limit=(limit - len(train)) if limit else 0, row_no=row_no)
        log(f"azygod: {f} -> {len(part)} rows")
        train.extend(part)
        os.remove(p)
        if limit and len(train) >= limit:
            break
    if not train:
        return 0, 0
    raw = open(os.path.join(out, "images.raw"), "ab")
    for b, t in train:
        raw.write(b)
    raw.close()
    with open(os.path.join(out, "captions.txt"), "a", encoding="utf-8") as f:
        for _, t in train:
            f.write(t + "\n")

    p = download(f"{AZY_BASE}/val-00000-of-00001.parquet", os.path.join(src, "azygod-val.parquet"))
    val, _ = parquet_rows(p, 400, True, limit=192)
    os.remove(p)
    vraw = open(os.path.join(out, "val.raw"), "ab")
    for b, _ in val:
        vraw.write(b)
    vraw.close()
    with open(os.path.join(out, "val.txt"), "a", encoding="utf-8") as f:
        for _, t in val:
            f.write(t + "\n")
    log(f"azygod: {len(train)} train, {len(val)} val")
    return len(train), len(val)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--cap", type=int, default=15, help="max rows per ordinary subject")
    ap.add_argument("--boost-cap", type=int, default=150, help="max rows for game/fantasy subjects")
    ap.add_argument("--azygod-frac", type=int, default=500, help="per-mille of azygod rows to keep (0 = skip)")
    ap.add_argument("--limit", type=int, default=0, help="debug: cap train rows")
    ap.add_argument("--val-limit", type=int, default=512, help="debug: cap val rows per source")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    params = {"v": 3, "cap": args.cap, "boost": args.boost_cap,
              "azy": args.azygod_frac, "limit": args.limit}
    man_path = os.path.join(args.out, ".manifest")
    need = ["images.raw", "captions.txt", "val.raw", "val.txt"]
    if not args.force and os.path.exists(man_path) and all(
            os.path.exists(os.path.join(args.out, f)) for f in need):
        try:
            old = json.load(open(man_path))
        except Exception:
            old = {}
        if old.get("params") == params:
            log(f"data ready: {old.get('images')} train, {old.get('val')} val")
            return 0

    for f in need:
        try:
            os.remove(os.path.join(args.out, f))
        except OSError:
            pass

    n = nv = 0
    na, nva = do_angais(args.out, args.cap, args.boost_cap,
                        args.limit, args.val_limit)
    n += na
    nv += nva
    if args.azygod_frac > 0:
        nz, nvz = do_azygod(args.out, args.azygod_frac, args.limit)
        n += nz
        nv += nvz

    # Captions must line up with images; trim silently if a source failed.
    ncaps = sum(1 for _ in open(os.path.join(args.out, "captions.txt"), encoding="utf-8"))
    if ncaps != n:
        if ncaps < n:
            log(f"warning: {n - ncaps} images without captions, truncating")
            with open(os.path.join(args.out, "images.raw"), "r+b") as f:
                f.truncate(ncaps * STRIDE)
            n = ncaps
        else:
            raise SystemExit(f"more captions ({ncaps}) than images ({n})")

    json.dump({"params": params, "images": n, "val": nv}, open(man_path, "w"))
    log(f"done: {n} train ({n*STRIDE/1e6:.0f} MB), {nv} val")
    return 0


if __name__ == "__main__":
    sys.exit(main())
