#!/usr/bin/env python3
"""Download a captioned pixel-art dataset and dump raw RGBA + captions.

The model never invents data: every sprite is streamed from a real HF dataset.
Output format (consumed by the C++ trainer):

    <out>/images.raw     packed RGBA, 32*32*4 bytes per sprite, dataset order
    <out>/captions.txt   one caption per sprite, same order
    <out>/val.raw        held-out images (optional)
    <out>/val.txt        held-out captions (optional)

Examples:
    python3 scripts/fetch_data.py --repo azygod/pixelart-172k --out data
    python3 scripts/fetch_data.py --repo Angais/pixel-art-atlas-1.4m --limit 300000
"""
import argparse
import os
import sys


def norm_caption(ex):
    for key in ("text", "caption", "generic_prompt", "short_prompt", "description", "title"):
        v = ex.get(key)
        if isinstance(v, str) and v.strip():
            return " ".join(v.strip().split())
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="azygod/pixelart-172k")
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", default="data")
    ap.add_argument("--size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="0 = all")
    ap.add_argument("--val-frac", type=float, default=0.01)
    args = ap.parse_args()

    from datasets import load_dataset  # imported late for a clean --help

    os.makedirs(args.out, exist_ok=True)
    ds = load_dataset(args.repo, split=args.split, streaming=True)

    size = args.size
    n_val = max(1, int(args.limit * args.val_frac)) if args.limit else 0

    f_train = open(os.path.join(args.out, "images.raw"), "wb")
    f_cap = open(os.path.join(args.out, "captions.txt"), "w", encoding="utf-8")
    f_vraw = open(os.path.join(args.out, "val.raw"), "wb")
    f_vcap = open(os.path.join(args.out, "val.txt"), "w", encoding="utf-8")

    n = 0
    nv = 0
    skipped = 0
    for ex in ds:
        img = ex.get("image")
        cap = norm_caption(ex)
        if img is None or not cap:
            skipped += 1
            continue  # no text -> cannot teach text conditioning
        if img.size != (size, size):
            img = img.resize((size, size))
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        raw = img.tobytes()
        if len(raw) != size * size * 4:
            skipped += 1
            continue
        if n < n_val:
            f_vraw.write(raw)
            f_vcap.write(cap + "\n")
            nv += 1
        else:
            f_train.write(raw)
            f_cap.write(cap + "\n")
        n += 1
        if n % 5000 == 0:
            print(f"  ... {n} sprites", file=sys.stderr)
        if args.limit and n >= args.limit:
            break

    for f in (f_train, f_cap, f_vraw, f_vcap):
        f.close()
    mb = os.path.getsize(os.path.join(args.out, "images.raw")) / 1048576
    print(f"wrote {n - nv} train ({mb:.0f} MB) + {nv} val, {skipped} skipped",
          file=sys.stderr)


if __name__ == "__main__":
    main()
