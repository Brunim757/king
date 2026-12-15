#!/usr/bin/env python3
"""King v2 dataset: more native 32x32 data + cleaner captions.

The v1 loader deliberately kept the corpus small so the first model could
converge on free CI.  v2 has ~10x the LM capacity, so it can use a larger and
sharper corpus:

* Angais/pixel-art-atlas-1.4m (CC0) - balanced fantasy/game subjects.
* azygod/pixelart-172k (MIT) - every native 32x32 icon, with the short
  `text` caption ("mint green computer monitor") instead of the long
  "pixel art icon of a ..." boilerplate.

Outputs match fetch_data.py so the existing C++ trainers work unchanged:
images.raw, captions.txt, val.raw, val.txt, .manifest.
"""
import argparse
import io
import json
import os
import sys
import zlib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fetch_data as v1  # noqa: E402  (shared download / Angais decoding)


def clean_caption(text):
    text = " ".join((text or "").split())
    low = text.lower()
    for prefix in (
        "pixel art icon of a ",
        "pixel art icon of an ",
        "pixel art icon of ",
        "pixel art of a ",
        "pixel art of an ",
        "pixel art of ",
        "pixel art ",
        "pixelart ",
        "pixel-art ",
    ):
        if low.startswith(prefix):
            text = text[len(prefix):]
            break
    return text.strip()


def azygod_train(out, frac):
    """Stream the parquet shards straight to disk (172k rows is ~700 MB)."""
    import pyarrow.parquet as pq
    from PIL import Image

    src = os.path.join(out, "src")
    raw = open(os.path.join(out, "images.raw"), "ab")
    caps = open(os.path.join(out, "captions.txt"), "a", encoding="utf-8")
    kept = 0
    row_no = 0
    for f in v1.azygod_files("train"):
        p = v1.download(f"{v1.AZY_BASE}/{f}", os.path.join(src, f))
        pf = pq.ParquetFile(p)
        for batch in pf.iter_batches(batch_size=512, columns=["image", "text", "caption"]):
            d = batch.to_pydict()
            for i in range(len(d["image"])):
                row_no += 1
                txt = clean_caption(d["text"][i] or d["caption"][i] or "")
                if not txt:
                    continue
                # Keep every row when frac=1000; the hash still de-duplicates
                # blocks deterministically if a smaller fraction is requested.
                if frac < 1000 and zlib.crc32(f"{row_no}:{txt}".encode()) % 1000 >= frac:
                    continue
                cell = d["image"][i]
                b = cell.get("bytes") if isinstance(cell, dict) else cell
                if not b:
                    continue
                try:
                    im = Image.open(io.BytesIO(b)).convert("RGBA")
                except Exception:
                    continue
                if im.size != (v1.SIZE, v1.SIZE):
                    im = im.resize((v1.SIZE, v1.SIZE), Image.NEAREST)
                raw.write(im.tobytes())
                caps.write(txt + "\n")
                kept += 1
        v1.log(f"azygod-v2: {f} -> {kept} rows so far")
        os.remove(p)
    raw.close()
    caps.close()
    v1.log(f"azygod-v2: {kept} train rows")
    return kept


def azygod_val(out, limit=256):
    import pyarrow.parquet as pq
    from PIL import Image

    src = os.path.join(out, "src")
    p = v1.download(f"{v1.AZY_BASE}/val-00000-of-00001.parquet",
                    os.path.join(src, "azygod-val.parquet"))
    pf = pq.ParquetFile(p)
    raw = open(os.path.join(out, "val.raw"), "ab")
    caps = open(os.path.join(out, "val.txt"), "a", encoding="utf-8")
    kept = 0
    for batch in pf.iter_batches(batch_size=256, columns=["image", "text", "caption"]):
        d = batch.to_pydict()
        for i in range(len(d["image"])):
            txt = clean_caption(d["text"][i] or d["caption"][i] or "")
            cell = d["image"][i]
            b = cell.get("bytes") if isinstance(cell, dict) else cell
            if not txt or not b:
                continue
            try:
                im = Image.open(io.BytesIO(b)).convert("RGBA")
            except Exception:
                continue
            if im.size != (v1.SIZE, v1.SIZE):
                im = im.resize((v1.SIZE, v1.SIZE), Image.NEAREST)
            raw.write(im.tobytes())
            caps.write(txt + "\n")
            kept += 1
            if kept >= limit:
                break
        if kept >= limit:
            break
    raw.close()
    caps.close()
    os.remove(p)
    v1.log(f"azygod-v2: {kept} val rows")
    return kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_v2")
    ap.add_argument("--cap", type=int, default=25)
    ap.add_argument("--boost-cap", type=int, default=250)
    ap.add_argument("--azygod-frac", type=int, default=1000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=768)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    params = {"v": 1, "cap": args.cap, "boost": args.boost_cap,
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
            v1.log(f"data v2 ready: {old.get('images')} train, {old.get('val')} val")
            return 0

    for f in need:
        try:
            os.remove(os.path.join(args.out, f))
        except OSError:
            pass

    n = nv = 0
    na, nva = v1.do_angais(args.out, args.cap, args.boost_cap,
                           args.limit, args.val_limit)
    n += na
    nv += nva
    if args.azygod_frac > 0:
        nz = azygod_train(args.out, args.azygod_frac)
        nvz = azygod_val(args.out)
        n += nz
        nv += nvz

    ncaps = sum(1 for _ in open(os.path.join(args.out, "captions.txt"), encoding="utf-8"))
    if ncaps != n:
        if ncaps < n:
            v1.log(f"warning: truncating {n - ncaps} images without captions")
            with open(os.path.join(args.out, "images.raw"), "r+b") as f:
                f.truncate(ncaps * v1.STRIDE)
            n = ncaps
        else:
            raise SystemExit(f"more captions ({ncaps}) than images ({n})")
    json.dump({"params": params, "images": n, "val": nv}, open(man_path, "w"))
    v1.log(f"done v2: {n} train ({n * v1.STRIDE / 1e6:.0f} MB), {nv} val")
    return 0


if __name__ == "__main__":
    sys.exit(main())
