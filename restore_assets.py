#!/usr/bin/env python3
"""
restore_assets.py — Optional local satellite ground-map restorer for Shanghai 3D.

Because satellite imagery tiles (Esri World Imagery) cannot be redistributed inside
the open-source .blend file, the public release ships with a 100% procedural urban
ground fallback shader.

Run this script locally with Blender to fetch the exact aligned Zoom-15 (core) and
Zoom-13 (outer) satellite tiles directly from Esri World Imagery for personal /
non-redistribution rendering, stitch them using Blender + NumPy (zero extra pip
packages required), pack them into a local copy of the .blend, and reconnect the
original `Mat_Shanghai_Satellite_Ground` image nodes.

Usage:
  blender --background shanghai_lujiazui_bund.blend --python restore_assets.py
  blender --background shanghai_lujiazui_bund.blend --python restore_assets.py -- \
    --output shanghai_lujiazui_bund_restored.blend
"""

from __future__ import annotations

import argparse
import concurrent.futures
import math
import shutil
import sys
import tempfile
import urllib.request
from pathlib import Path

import bpy
import numpy as np

ESRI_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/"
    "World_Imagery/MapServer/tile/{z}/{y}/{x}"
)

# Exact tile grids matching the pre-configured UV MapRange bounds inside
# `Mat_Shanghai_Satellite_Ground` (7x7 tiles = 1792x1792 px each):
SAT_GRIDS = {
    "core": {
        "image_name": "Tex_Shanghai_Sat_Core",
        "node_name": "Sat_Tex_Core",
        "mix_input": "A",
        "zoom": 15,
        "lon_min": 121.453857,
        "lat_max": 31.269161,
        "grid_n": 7,
    },
    "outer": {
        "image_name": "Tex_Shanghai_Sat_Outer",
        "node_name": "Sat_Tex_Outer",
        "mix_input": "B",
        "zoom": 13,
        "lon_min": 121.333008,
        "lat_max": 31.353637,
        "grid_n": 7,
    },
}


def lonlat_to_tile(lon: float, lat: float, zoom: int) -> tuple[int, int]:
    n = 1 << zoom
    tx = int(math.floor((lon + 180.0) / 360.0 * n))
    lat_rad = math.radians(lat)
    ty = int(
        math.floor(
            (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) * 0.5 * n
        )
    )
    return tx, ty


def _download_tile(args: tuple[int, int, int, Path]) -> tuple[int, int, Path]:
    z, tx, ty, dest = args
    url = ESRI_TILE_URL.format(z=z, y=ty, x=tx)
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0 (Shanghai3D-RestoreScript)"},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        dest.write_bytes(resp.read())
    return tx, ty, dest


def fetch_and_stitch_grid(spec: dict, work_dir: Path) -> bpy.types.Image:
    z = spec["zoom"]
    n = spec["grid_n"]
    # Sample slightly inside the NW corner to avoid floating-point boundary rounding
    tx0, ty0 = lonlat_to_tile(spec["lon_min"] + 1e-4, spec["lat_max"] - 1e-4, z)
    tile_px = 256
    full_px = n * tile_px

    jobs = []
    for dy in range(n):
        for dx in range(n):
            tx, ty = tx0 + dx, ty0 + dy
            jobs.append((z, tx, ty, work_dir / f"t_{z}_{tx}_{ty}.jpg"))

    print(
        f"[restore_assets] Downloading {len(jobs)} Esri World Imagery tiles "
        f"(z={z}, tx={tx0}..{tx0+n-1}, ty={ty0}..{ty0+n-1})...",
        flush=True,
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_download_tile, jobs))

    # Blender images are stored bottom-up (row 0 = South, row H-1 = North).
    # Web Mercator tile dy=0 is North, so place dy=0 at the top of the canvas.
    canvas = np.ones((full_px, full_px, 4), dtype=np.float32)
    for tx, ty, fpath in results:
        dx = tx - tx0
        dy = ty - ty0
        tmp_img = bpy.data.images.load(str(fpath), check_existing=False)
        w, h = tmp_img.size
        arr = np.empty(w * h * 4, dtype=np.float32)
        tmp_img.pixels.foreach_get(arr)
        arr = arr.reshape((h, w, 4))
        bpy.data.images.remove(tmp_img, do_unlink=True)

        y_bottom = (n - 1 - dy) * tile_px
        x_left = dx * tile_px
        canvas[y_bottom : y_bottom + h, x_left : x_left + w, :] = arr

    img_name = spec["image_name"]
    old = bpy.data.images.get(img_name)
    if old is not None:
        bpy.data.images.remove(old, do_unlink=True)

    out_jpg = work_dir / f"{img_name}.jpg"
    stitched = bpy.data.images.new(img_name, width=full_px, height=full_px, alpha=False)
    stitched.colorspace_settings.name = "sRGB"
    stitched.pixels.foreach_set(canvas.ravel())
    stitched.filepath_raw = str(out_jpg)
    stitched.file_format = "JPEG"
    stitched.save()

    # Reload JPEG bytes and pack cleanly so the .blend stays compact (~1.2 MB per map)
    bpy.data.images.remove(stitched, do_unlink=True)
    packed_img = bpy.data.images.load(str(out_jpg), check_existing=False)
    packed_img.name = img_name
    packed_img.colorspace_settings.name = "sRGB"
    packed_img.pack()
    packed_img.filepath = f"//{img_name}.jpg"
    packed_img.filepath_raw = f"//{img_name}.jpg"
    return packed_img


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    p = argparse.ArgumentParser(
        description="Download & restore local satellite ground maps into Shanghai 3D .blend"
    )
    p.add_argument(
        "--output",
        default=None,
        help="Output .blend path (default: shanghai_lujiazui_bund_restored.blend next to input)",
    )
    p.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the currently opened .blend file in place",
    )
    return p.parse_args(argv)


def main():
    args = parse_args()
    src_blend = Path(bpy.data.filepath).resolve()
    if args.in_place:
        out_blend = src_blend
    elif args.output:
        out_blend = Path(args.output).resolve()
    else:
        out_blend = src_blend.with_name(f"{src_blend.stem}_restored.blend")

    mat = bpy.data.materials.get("Mat_Shanghai_Satellite_Ground")
    if mat is None or not mat.use_nodes:
        raise RuntimeError("Material 'Mat_Shanghai_Satellite_Ground' not found in .blend")

    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    mix_sat = nodes.get("Mix")
    if mix_sat is None:
        raise RuntimeError("Expected 'Mix' node not found in Mat_Shanghai_Satellite_Ground")

    work_dir = Path(tempfile.mkdtemp(prefix="shanghai_sat_restore_"))
    try:
        for key in ("core", "outer"):
            spec = SAT_GRIDS[key]
            img = fetch_and_stitch_grid(spec, work_dir)
            tex_node = nodes.get(spec["node_name"])
            if tex_node is None:
                raise RuntimeError(f"Expected node '{spec['node_name']}' not found")
            tex_node.image = img

            # Reconnect satellite image output back into Mix.A / Mix.B
            sock_name = spec["mix_input"]
            for l in list(links):
                if l.to_node == mix_sat and l.to_socket.name == sock_name:
                    links.remove(l)
            links.new(tex_node.outputs["Color"], mix_sat.inputs[sock_name])
            print(f"[restore_assets] Reconnected {tex_node.name}.Color -> Mix.{sock_name}", flush=True)

        bpy.ops.wm.save_as_mainfile(filepath=str(out_blend), compress=True, relative_remap=False)
        print(f"[restore_assets] Done! Saved restored scene -> {out_blend}", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
