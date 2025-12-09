"""
inspect_and_resize_tif.py

Usage examples:
  python inspect_and_resize_tif.py inspect input.tif
  python inspect_and_resize_tif.py resize input.tif output_299.png --mode crop
"""

import sys
from pathlib import Path
import numpy as np
import tifffile
from PIL import Image
import cv2  # for high-quality resizing (optional but recommended)
import argparse

def inspect_tif(path: Path, save_thumbnail: bool = True, thumb_max_size: int = 512):
    """
    Inspect a TIFF file and print useful info about pages, shapes, dtypes and basic stats.
    Saves a thumbnail of the first page if save_thumbnail True.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    print(f"Inspecting: {path}")
    with tifffile.TiffFile(str(path)) as tif:
        pages = tif.pages
        n_pages = len(pages)
        print(f"Number of pages: {n_pages}")

        # Print page-level info (first few pages)
        for i, page in enumerate(pages[:5]):
            shape = page.shape  # may be (H, W) or (H, W, C)
            dtype = page.dtype
            tags = {t.name: t.value for t in page.tags.values()}
            print(f"\nPage {i}: shape={shape}, dtype={dtype}")
            # optionally print some common tags
            for tagname in ("ImageWidth", "ImageLength", "BitsPerSample", "SamplesPerPixel", "Compression"):
                if tagname in tags:
                    print(f"  {tagname}: {tags[tagname]}")

        # Load first page as numpy array
        arr = tif.pages[0].asarray()
        print("\nFirst page array shape:", arr.shape)
        print("dtype:", arr.dtype)
        # Normalize shape to (H, W, C)
        if arr.ndim == 2:
            H, W = arr.shape
            C = 1
            arr3 = arr[..., None]
        elif arr.ndim == 3:
            H, W, C = arr.shape
            arr3 = arr
        else:
            print("Unexpected number of dims:", arr.ndim)
            arr3 = arr.reshape(arr.shape[0], -1)  # fallback

        print(f"Height: {H}, Width: {W}, Channels: {C}")
        print("Pixel min/max/mean/std: ", np.min(arr), np.max(arr), np.mean(arr), np.std(arr))

        # Save a thumbnail for quick visual check
        if save_thumbnail:
            # convert to uint8 image for thumbnail
            def to_uint8(x):
                # scale numeric range to 0-255
                x = np.asarray(x)
                if x.dtype == np.uint8:
                    return x
                mi, ma = np.min(x), np.max(x)
                if ma == mi:
                    return np.zeros(x.shape, dtype=np.uint8)
                scaled = (x - mi) / (ma - mi) * 255.0
                return scaled.astype(np.uint8)
            img8 = to_uint8(arr3.squeeze())
            if img8.ndim == 2:
                pil = Image.fromarray(img8, mode="L")
            elif img8.shape[2] == 3:
                pil = Image.fromarray(img8, mode="RGB")
            elif img8.shape[2] == 4:
                pil = Image.fromarray(img8, mode="RGBA")
            else:
                # if >4 channels, take first 3 as RGB
                pil = Image.fromarray(img8[..., :3])
            pil.thumbnail((thumb_max_size, thumb_max_size))
            out_thumb = path.with_suffix(".thumb.png")
            pil.save(out_thumb)
            print(f"Saved thumbnail: {out_thumb}")

    return

def resize_to_299(src_path: Path, dst_path: Path, mode: str = "crop"):
    """
    Resize the first page of a TIFF to 299x299.

    Modes:
      - 'stretch' : directly resize to 299x299 (aspect ratio lost)
      - 'crop'    : resize preserving aspect ratio then center-crop to 299x299
      - 'pad'     : resize preserving aspect ratio then pad (zeros/black) to 299x299

    Saves the output as PNG (or ext inferred from dst_path).
    """
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    assert mode in ("stretch", "crop", "pad"), "mode must be one of: stretch, crop, pad"

    with tifffile.TiffFile(str(src_path)) as tif:
        arr = tif.pages[0].asarray()

    # normalize dims
    if arr.ndim == 2:
        arr = arr[..., None]

    # convert to uint8 0-255 for saving/visualizing
    def to_uint8(x):
        x = np.asarray(x)
        if x.dtype == np.uint8:
            return x
        mi, ma = np.min(x), np.max(x)
        if ma == mi:
            return np.zeros(x.shape, dtype=np.uint8)
        scaled = (x - mi) / (ma - mi) * 255.0
        return scaled.astype(np.uint8)

    im = to_uint8(arr.squeeze())  # H,W or H,W,C
    if im.ndim == 2:
        # convert to 3-channel RGB by repeating
        im = np.stack([im]*3, axis=-1)
    elif im.shape[2] == 1:
        im = np.concatenate([im]*3, axis=2)
    elif im.shape[2] >= 3:
        im = im[..., :3]

    H, W, _ = im.shape
    target = 299

    if mode == "stretch":
        resized = cv2.resize(im, (target, target), interpolation=cv2.INTER_AREA)

    else:
        # compute scale to fit one side to target
        scale = target / min(H, W) if mode == "crop" else target / max(H, W)
        new_h = int(round(H * scale))
        new_w = int(round(W * scale))
        resized_tmp = cv2.resize(im, (new_w, new_h), interpolation=cv2.INTER_AREA)

        if mode == "crop":
            # center crop to target x target
            top = max(0, (new_h - target) // 2)
            left = max(0, (new_w - target) // 2)
            resized = resized_tmp[top:top+target, left:left+target]
            # if crop produced smaller (edge cases), pad as needed
            if resized.shape[0] != target or resized.shape[1] != target:
                canvas = np.zeros((target, target, 3), dtype=np.uint8)
                th, tw = resized.shape[:2]
                start_h = (target - th) // 2
                start_w = (target - tw) // 2
                canvas[start_h:start_h+th, start_w:start_w+tw] = resized
                resized = canvas

        elif mode == "pad":
            # pad to target x target
            canvas = np.zeros((target, target, 3), dtype=np.uint8)
            start_h = (target - new_h) // 2
            start_w = (target - new_w) // 2
            if start_h < 0 or start_w < 0 or new_h > target or new_w > target:
                # fallback: center-crop resized_tmp to target
                top = max(0, (new_h - target) // 2)
                left = max(0, (new_w - target) // 2)
                cropped = resized_tmp[top:top+target, left:left+target]
                canvas = cropped
                resized = canvas
            else:
                canvas[start_h:start_h+new_h, start_w:start_w+new_w] = resized_tmp
                resized = canvas

    # save
    im_out = Image.fromarray(resized)
    im_out.save(str(dst_path))
    print(f"Saved 299x299 image to: {dst_path}")

def main():
    parser = argparse.ArgumentParser(description="Inspect and resize TIFF to 299x299")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_inspect = sub.add_parser("inspect", help="Inspect a TIFF and save thumbnail")
    p_inspect.add_argument("input", help="Input .tif file")

    p_resize = sub.add_parser("resize", help="Resize first page of TIFF to 299x299")
    p_resize.add_argument("input", help="Input .tif file")
    p_resize.add_argument("output", help="Output image path (png/jpg)")
    p_resize.add_argument("--mode", choices=("stretch","crop","pad"), default="crop",
                          help="Resize mode (default: crop)")

    args = parser.parse_args()
    if args.cmd == "inspect":
        inspect_tif(Path(args.input))
    elif args.cmd == "resize":
        resize_to_299(Path(args.input), Path(args.output), mode=args.mode)

if __name__ == "__main__":
    main()