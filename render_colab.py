#!/usr/bin/env python3
"""
render_colab.py — Self-contained Production Headless GPU Renderer for Google Colab
(Blender 5.2.0 LTS on Linux NVIDIA T4 / L4 / A100, with automatic OPTIX -> CUDA -> METAL -> CPU fallback).

Requires ONLY `shanghai_lujiazui_bund.blend` and this script on Colab (zero external repo imports needed!).

Examples:
  # Dry-run health & GPU check:
  blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- --dry-run

  # Render all 5 hero cameras in 4K Blue Hour at 256 samples:
  blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
    --preset blue_hour --res 4k --samples 256 --cameras all --output ./outputs

  # Render both Blue Hour & Daylight presets at 2K:
  blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
    --preset both --res 2k --samples 192 --cameras all --output ./outputs

  # Render 180-frame aerial river flythrough MP4 video:
  blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
    --preset blue_hour --res 1080p --samples 96 --animation --output ./outputs

  # Render 672-frame (28.0s) V9 4K Scored Cinema FPV Day-to-Night Drone MP4 video:
  blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
    --fpv --res 4k --fps 24 --samples 40 --audio ./shanghai_fpv_soundtrack_beauty_v9.wav --output ./outputs

  # Render Standalone Alabaster Clay + Dark-Ink Wireframe Interwoven Breakdown MP4:
  blender --background shanghai_lujiazui_bund.blend --python render_colab.py -- \
    --fpv-breakdown --res 1080p --fps 24 --clay-samples 10 --output ./outputs
"""

import argparse
import math
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import bpy
import numpy as np

RES_PRESETS = {
    "4k": (3840, 2160),
    "2k": (2560, 1440),
    "1080p": (1920, 1080),
    "720p": (1280, 720),
}

HERO_CAMERAS = [
    "Cam_01_Bund_Classic_Hero",
    "Cam_02_Aerial_Dual_River",
    "Cam_03_Pudong_To_Bund",
    "Cam_04_Lujiazui_Canyon",
    "Cam_05_Waibaidu_Sunset",
    "Cam_06_Lujiazui_BirdsEye_Night",
    "Cam_07_ThreeGiants_BirdsEye_Night",
]


def parse_args():
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []

    parser = argparse.ArgumentParser(
        description="Production Google Colab Cycles GPU renderer for Shanghai Lujiazui + The Bund (Blender 5.2.0 LTS)"
    )
    parser.add_argument(
        "--preset",
        default="blue_hour",
        choices=["blue_hour", "daylight", "both"],
        help="Lighting preset to render (default: blue_hour)",
    )
    parser.add_argument(
        "--res",
        default="4k",
        help="Output resolution: 4k (3840x2160), 2k (2560x1440), 1080p (1920x1080), 720p, or WxH",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Cycles render samples per pixel (default: 40 for --fpv, 96 for --animation, 256 for stills)",
    )
    parser.add_argument(
        "--cameras",
        default="all",
        help="'all' for all 5 hero cameras, or comma-separated names e.g. Cam_01_Bund_Classic_Hero,Cam_02_Aerial_Dual_River",
    )
    parser.add_argument(
        "--format",
        default="PNG",
        choices=["PNG", "OPEN_EXR"],
        help="Output file format: lossless 16-bit PNG or 32-bit OPEN_EXR (default: PNG)",
    )
    parser.add_argument(
        "--output",
        default="./renders",
        help="Output directory for rendered images/video",
    )
    parser.add_argument(
        "--animation",
        action="store_true",
        help="Render Cam_Flythrough animation frames and encode MP4 via ffmpeg",
    )
    parser.add_argument(
        "--fpv",
        action="store_true",
        help="Render One-Take FPV Day-to-Night drone video (Cam_FPV_DayToNight + World_DayToNight_FPV) and encode MP4",
    )
    parser.add_argument(
        "--pass-mode",
        default="beauty",
        choices=["beauty", "clay", "wireframe", "nort"],
        help="FPV render pass mode for --fpv: 'beauty' (Cycles OptiX RT), 'clay' (Pure White-Clay AO), 'wireframe' (Technical Blueprint Wireframe), or 'nort' (Un-Raytraced Base Shaded No-RT)",
    )
    parser.add_argument(
        "--fpv-breakdown",
        action="store_true",
        help="Render Standalone Alabaster Clay + Dark-Ink Wireframe Interwoven VFX Breakdown MP4 (reuses existing Beauty frames if present)",
    )
    parser.add_argument("--clay-samples", type=int, default=12, help="Samples per pixel for Clay AO pass (default: 12)")
    parser.add_argument("--wire-samples", type=int, default=8, help="Samples per pixel for Wireframe pass (default: 8)")
    parser.add_argument("--nort-samples", type=int, default=6, help="Samples per pixel for No-RT Base pass (default: 6)")
    parser.add_argument("--min-samples", type=int, default=16, help="Adaptive sampling minimum samples floor for temporal stability (default: 16)")
    parser.add_argument("--frame-start", type=int, default=1, help="Animation/FPV start frame (default: 1)")
    parser.add_argument("--frame-end", type=int, default=None, help="Animation/FPV end frame (default: 552 for V11 --fpv at 24fps, 180 for --animation)")
    parser.add_argument("--fps", type=int, default=None, help="Video FPS (default: 24 for --fpv/--fpv-breakdown [supports 24 or 60], 30 for --animation)")
    parser.add_argument("--audio", default=None, help="Optional 48kHz stereo WAV soundtrack to mux as 256kbps AAC into the final MP4")
    parser.add_argument("--resume", action="store_true", help="Skip already-rendered PNG frames during video rendering")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify GPU detection, packed assets, cameras & presets without rendering",
    )
    return parser.parse_args(argv)


def parse_resolution(res_str):
    key = res_str.lower().strip()
    if key in RES_PRESETS:
        return RES_PRESETS[key]
    if "x" in key:
        parts = key.split("x", 1)
        return (int(parts[0]), int(parts[1]))
    raise ValueError(f"Unsupported resolution '{res_str}'. Use 4k, 2k, 1080p, 720p, or WxH.")


def configure_cycles_gpu(scene, samples, adaptive_threshold=0.015, min_samples=16, fast_aerial=False):
    """Auto-detect optimal Cycles backend: OPTIX (G4/L4/H100/A100/T4) -> CUDA -> METAL -> CPU."""
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences

    selected_backend = "CPU"
    selected_devices = []

    for backend in ("OPTIX", "CUDA", "METAL"):
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            matching = [d for d in prefs.devices if d.type == backend]
            if matching:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                selected_backend = backend
                selected_devices = [d.name for d in matching]
                break
        except Exception:
            continue

    if selected_backend == "CPU":
        try:
            prefs.compute_device_type = "NONE"
        except Exception:
            pass
        scene.cycles.device = "CPU"
        selected_devices = ["CPU"]

    scene.cycles.samples = samples
    # Temporal anti-flicker lock across multi-light architectural sequences (zero Bund shimmer!)
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42
    if hasattr(scene.cycles, "use_light_tree"):
        scene.cycles.use_light_tree = True
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = adaptive_threshold
    scene.cycles.adaptive_min_samples = min(int(samples), max(1, int(min_samples)))

    # Fast 4K exterior aerials use native NVIDIA OPTIX hardware Tensor Core denoiser (<0.4s @ 4K!)
    # when on OPTIX backend, falling back cleanly to GPU OIDN FAST/ACCURATE otherwise.
    scene.cycles.use_denoising = True
    denoiser_label = "OPENIMAGEDENOISE (RGB_ALBEDO_NORMAL+ACCURATE)"
    if fast_aerial and selected_backend == "OPTIX":
        try:
            scene.cycles.denoiser = "OPTIX"
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            denoiser_label = "OPTIX_HARDWARE (RGB_ALBEDO_NORMAL)"
        except Exception:
            scene.cycles.denoiser = "OPENIMAGEDENOISE"
            scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
            if hasattr(scene.cycles, "denoising_prefilter"):
                scene.cycles.denoising_prefilter = "FAST"
            if hasattr(scene.cycles, "denoising_use_gpu"):
                scene.cycles.denoising_use_gpu = True
            denoiser_label = "OPENIMAGEDENOISE (RGB_ALBEDO_NORMAL+FAST)"
    else:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        if hasattr(scene.cycles, "denoising_prefilter"):
            scene.cycles.denoising_prefilter = "FAST" if fast_aerial else "ACCURATE"
        if hasattr(scene.cycles, "denoising_use_gpu"):
            scene.cycles.denoising_use_gpu = (selected_backend in ("OPTIX", "CUDA", "METAL"))
        if fast_aerial:
            denoiser_label = "OPENIMAGEDENOISE (RGB_ALBEDO_NORMAL+FAST)"

    # Disable 4K auto-tiling on >=20GB GPUs (G4/L4/A100/H100) for single-pass full-SM saturation!
    dev_str = " ".join(selected_devices).upper()
    high_vram = any(k in dev_str for k in ("G4", "RTX PRO", "L4", "A100", "H100", "H200", "B200", "4090", "5090", "6000"))
    if hasattr(scene.cycles, "use_auto_tile"):
        if fast_aerial and high_vram:
            scene.cycles.use_auto_tile = False
        else:
            scene.cycles.use_auto_tile = True
            scene.cycles.tile_size = 2048

    if fast_aerial:
        scene.cycles.max_bounces = 4
        scene.cycles.diffuse_bounces = 2
        scene.cycles.glossy_bounces = 2
        scene.cycles.transmission_bounces = 2
        scene.cycles.volume_bounces = 0
        scene.cycles.transparent_max_bounces = 12
        scene.cycles.caustics_reflective = False
        scene.cycles.caustics_refractive = False
    else:
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = 3
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 6
        scene.cycles.volume_bounces = 0
        scene.cycles.transparent_max_bounces = 12
    scene.cycles.sample_clamp_direct = 10.0
    scene.cycles.sample_clamp_indirect = 4.0

    # Keep BVH/textures resident across cameras for faster multi-camera batches
    if hasattr(scene.render, "use_persistent_data"):
        scene.render.use_persistent_data = True

    print(f"[render_colab] Cycles Backend : {selected_backend} ({selected_devices})")
    print(
        f"[render_colab] Denoiser       : {denoiser_label}, "
        f"Adaptive={adaptive_threshold}, min_samples={scene.cycles.adaptive_min_samples}, "
        f"bounces={scene.cycles.max_bounces}/{scene.cycles.diffuse_bounces}/{scene.cycles.glossy_bounces}, "
        f"auto_tile={getattr(scene.cycles, 'use_auto_tile', True)}, anim_seed=False"
    )
    return selected_backend, selected_devices


def _classify_daylight_factor(mat):
    cat = mat.get("_night_category", "")
    nm = mat.name.lower()
    if cat == "horizon_skirt" or "horizon_mist_skirt" in nm:
        return 1.0
    if cat == "traffic_trail" or "trail" in nm:
        return 0.0
    if cat in ("streetlamp", "traffic") or any(k in nm for k in ("lamp", "bollard", "headlight", "taillight", "floodlight", "uplight")):
        return 0.04
    if any(k in nm for k in ("led", "aurora", "citigroup", "media", "screen", "clock")):
        return 0.22
    if any(k in nm for k in ("beacon", "aviation", "nav_light")):
        return 0.35
    if cat == "vessel" or any(k in nm for k in ("cruise", "cabin", "pearl", "crown", "spire")):
        return 0.12
    return 0.06


def iter_action_fcurves(action):
    """Yield all FCurves from a Blender 5.2 slotted Action (with legacy fallback)."""
    if action is None:
        return
    layers = getattr(action, "layers", None)
    if layers is not None:
        for layer in layers:
            for strip in getattr(layer, "strips", []):
                for bag in getattr(strip, "channelbags", []):
                    for fc in getattr(bag, "fcurves", []):
                        yield fc
    elif hasattr(action, "fcurves"):
        for fc in action.fcurves:
            yield fc


def _set_fpv_d2n_mute(mute: bool):
    """Mute or unmute all `_fpv_d2n` Day-to-Night lighting/exposure/compositor F-Curves."""
    count = 0
    for act in bpy.data.actions:
        if act.get("_fpv_d2n"):
            for fc in iter_action_fcurves(act):
                fc.mute = bool(mute)
                count += 1
    return count


def apply_scene_preset(scene, preset):
    """Self-contained preset switcher operating directly on packed worlds, lights,
    materials, AgX color management, and Blender 5.2 CompositorNodeTree."""
    preset = preset.lower().strip()
    is_blue = (preset == "blue_hour")

    # 0. Mute all FPV Day-to-Night animation curves & disable motion blur so static presets have 0.0% interference!
    _set_fpv_d2n_mute(True)
    scene.render.use_motion_blur = False
    scene.render.frame_map_old = 100
    scene.render.frame_map_new = 100

    # 1. Switch World
    target_world = bpy.data.worlds.get("World_BlueHour" if is_blue else "World_Daylight")
    if target_world is not None:
        scene.world = target_world
    else:
        print(f"[render_colab] WARNING: World for '{preset}' not found in .blend; keeping active world.")

    # 2. Update ALL Shanghai_Lighting_Control node groups (unified materials_lib switch!)
    # Upgraded curtain walls & LEDs are AgX-calibrated -> 0.92 preserves lush warm/cool depth!
    nf_val = 0.92 if is_blue else 0.06
    for ng in bpy.data.node_groups:
        if ng.bl_idname == "ShaderNodeTree" and ng.name.startswith("Shanghai_Lighting_Control"):
            v = ng.nodes.get("Night_Factor")
            if v is not None and len(v.outputs) > 0:
                v.outputs[0].default_value = nf_val

    # 2b. Keep Urban_Backdrop glass softly balanced (~0.68x relative to Hero/District) in blue_hour
    for mat in bpy.data.materials:
        if mat.name.startswith("Glass_Urban_Backdrop") and getattr(mat, "node_tree", None):
            for node in mat.node_tree.nodes:
                if node.type == "MATH" and node.operation == "MULTIPLY":
                    if node.inputs[0].is_linked and not node.inputs[1].is_linked and node.inputs[1].default_value > 0.5:
                        key = f"_base_bd_em_{node.name}"
                        if key not in mat:
                            mat[key] = float(node.inputs[1].default_value)
                        node.inputs[1].default_value = float(mat[key]) * (0.68 if is_blue else 1.0)

    # 3. Record base emissions if not already recorded (safe guard)
    for mat in bpy.data.materials:
        nt = getattr(mat, "node_tree", None)
        if not nt:
            continue
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED" and "Emission Strength" in node.inputs:
                inp = node.inputs["Emission Strength"]
                key = f"_base_em_{node.name}"
                if key not in mat and not inp.is_linked and inp.default_value > 0.0:
                    mat[key] = float(inp.default_value)
            elif node.type == "EMISSION" and "Strength" in node.inputs:
                inp = node.inputs["Strength"]
                key = f"_base_em_{node.name}"
                if key not in mat and not inp.is_linked and inp.default_value > 0.0:
                    mat[key] = float(inp.default_value)
            elif node.type == "VALUE" and any(k in node.name.lower() for k in ("emiss", "glow", "night")):
                key = f"_base_val_{node.name}"
                if key not in mat:
                    mat[key] = float(node.outputs[0].default_value)

    # 4. Scale direct-value material emissions
    for mat in bpy.data.materials:
        nt = getattr(mat, "node_tree", None)
        if not nt:
            continue
        mult = 1.0 if is_blue else _classify_daylight_factor(mat)
        for node in nt.nodes:
            if node.type == "BSDF_PRINCIPLED" and "Emission Strength" in node.inputs:
                key = f"_base_em_{node.name}"
                if key in mat and not node.inputs["Emission Strength"].is_linked:
                    node.inputs["Emission Strength"].default_value = float(mat[key]) * mult
            elif node.type == "EMISSION" and "Strength" in node.inputs:
                key = f"_base_em_{node.name}"
                if key in mat and not node.inputs["Strength"].is_linked:
                    node.inputs["Strength"].default_value = float(mat[key]) * mult
            elif node.type == "VALUE":
                key = f"_base_val_{node.name}"
                if key in mat:
                    node.outputs[0].default_value = float(mat[key]) * mult
            elif node.type == "MATH" and node.operation == "MULTIPLY":
                key = f"_base_math_{node.name}"
                if key in mat and not node.inputs[1].is_linked:
                    node.inputs[1].default_value = float(mat[key]) * mult

    # 4. Toggle lights, FPV-only 3D SHANGHAI wordmark & night-only geometry
    rev_ng = bpy.data.node_groups.get("SHANGHAI_Reveal_Control")
    if rev_ng is not None:
        rv = rev_ng.nodes.get("Reveal_Alpha")
        if rv is not None:
            rv.outputs[0].default_value = 0.0
    for obj in bpy.data.objects:
        if obj.get("_fpv_only_wordmark") or obj.name.startswith("SHANGHAI_Wordmark"):
            obj.hide_render = True
            obj.hide_viewport = True
            continue
        if obj.get("_night_only") or "LightTrails" in obj.name:
            obj.hide_render = not is_blue
        if obj.type == "LIGHT" and obj.data:
            if obj.get("_preset_role") == "fpv_sunset_only" or obj.name == "Sun_FPV_Sunset":
                obj.hide_render = True
                obj.hide_viewport = True
            elif obj.get("_preset_role") == "blue_hour_only" or obj.name == "Sun_BlueHour_Rim":
                base_e = float(obj.data.get("_base_energy", obj.data.energy))
                if "_base_energy" not in obj.data:
                    obj.data["_base_energy"] = base_e
                obj.data.energy = base_e if is_blue else 0.0
                obj.hide_render = not is_blue
            elif obj.data.type != "SUN":
                base_e = float(obj.data.get("_base_energy", obj.data.energy))
                if "_base_energy" not in obj.data:
                    obj.data["_base_energy"] = base_e
                obj.data.energy = base_e if is_blue else 0.0
                obj.hide_render = not is_blue

    # 5. AgX Color Management, Zero-Seam Alpha+Env Mist Pass, & Shanghai_Compositor updates
    scene.render.use_compositing = True
    scene.render.film_transparent = True
    for vl in scene.view_layers:
        vl.use_pass_mist = True
        vl.use_pass_z = True
        vl.use_pass_environment = True

    m_start = float(scene.get("_v2_mist_start", 1400.0))
    m_depth = float(scene.get("_v2_mist_depth", 16000.0))
    m_falloff = str(scene.get("_v2_mist_falloff", "QUADRATIC"))
    for w in bpy.data.worlds:
        if w.name == "World_DayToNight_FPV":
            continue
        if hasattr(w, "mist_settings") and w.mist_settings is not None:
            w.mist_settings.start = m_start
            w.mist_settings.depth = m_depth
            try:
                w.mist_settings.falloff = m_falloff
            except Exception:
                pass

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy" if is_blue else "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    blue_exp = float(scene.get("_v2_bluehour_exposure", 0.05))
    day_exp = float(scene.get("_v2_daylight_exposure", -0.05))
    scene.view_settings.exposure = blue_exp if is_blue else day_exp

    ng = getattr(scene, "compositing_node_group", None)
    if ng is not None:
        rx = max(640, scene.render.resolution_x)
        ry = max(360, scene.render.resolution_y)
        blue_col = tuple(float(c) for c in scene.get("_v2_mist_blue_rgba", (0.095, 0.135, 0.275, 1.0)))
        day_col = tuple(float(c) for c in scene.get("_v2_mist_day_rgba", (0.54, 0.61, 0.72, 1.0)))
        mist_col = blue_col if is_blue else day_col
        mist_str = float(scene.get("_v2_mist_blue_str", 1.00)) if is_blue else float(scene.get("_v2_mist_day_str", 1.00))
        for node in ng.nodes:
            if node.name == "Mist_Atmosphere_Mix" and len(node.inputs) > 7:
                node.inputs[7].default_value = mist_col
            elif node.name == "Mist_Strength" and len(node.inputs) > 1:
                node.inputs[1].default_value = mist_str
            elif node.bl_idname == "CompositorNodeGlare":
                if node.name.startswith("Glare_Sun_"):
                    node.inputs["Strength"].default_value = 0.0
                else:
                    node.inputs["Threshold"].default_value = 1.35 if is_blue else 2.40
                    node.inputs["Strength"].default_value = 0.34 if is_blue else 0.16
                    node.inputs["Size"].default_value = 0.65 if is_blue else 0.55
            elif node.bl_idname == "CompositorNodeBlur":
                node.inputs["Size"].default_value = (rx * 0.16, ry * 0.16)
            elif node.bl_idname == "ShaderNodeMix" and node.data_type == "RGBA" and node.blend_type == "MULTIPLY":
                node.inputs[0].default_value = 0.12 if is_blue else 0.08
            elif node.bl_idname == "CompositorNodeColorBalance":
                node.inputs[4].default_value = (0.988, 0.994, 1.012, 1.0) if is_blue else (0.992, 0.996, 1.008, 1.0)
                node.inputs[6].default_value = (1.0, 1.0, 1.008, 1.0) if is_blue else (1.008, 1.004, 0.992, 1.0)
                node.inputs[8].default_value = (1.025, 1.010, 0.985, 1.0) if is_blue else (1.025, 1.010, 0.975, 1.0)

    scene["lighting_preset"] = preset
    print(f"[render_colab] Active Preset  : {preset}")


def configure_output_format(scene, fmt):
    img = scene.render.image_settings
    if fmt == "OPEN_EXR":
        img.file_format = "OPEN_EXR"
        img.color_mode = "RGBA"
        img.color_depth = "32"
        img.exr_codec = "ZIP"
        return ".exr"
    else:
        img.file_format = "PNG"
        img.color_mode = "RGB"
        img.color_depth = "16"
        img.compression = 15
        return ".png"


def activate_fpv_mode_colab(scene, fps=24):
    """Self-contained activation of packed FPV Day-to-Night rig (Cam_FPV_DayToNight +
    World_DayToNight_FPV + native slotted Action F-Curves) inside Google Colab."""
    unmuted = _set_fpv_d2n_mute(False)

    w_fpv = bpy.data.worlds.get("World_DayToNight_FPV")
    if w_fpv is None:
        raise RuntimeError("World_DayToNight_FPV not found in .blend!")
    scene.world = w_fpv

    cam = bpy.data.objects.get("Cam_FPV_DayToNight")
    if cam is None:
        raise RuntimeError("Cam_FPV_DayToNight not found in .blend!")
    scene.camera = cam

    # Unhide all architectural lights + Sun_FPV_Sunset + un-disable SHANGHAI wordmark viewport eval so native F-Curves drive them!
    for obj in bpy.data.objects:
        if obj.type == "LIGHT":
            obj.hide_render = False
            obj.hide_viewport = False
        elif obj.get("_fpv_only_wordmark") or obj.name.startswith("SHANGHAI_Wordmark"):
            obj.hide_viewport = False
            if obj.type == "EMPTY":
                obj.hide_render = False

    # Support 24fps native or 60fps silky time-remapping of all native F-Curves cleanly
    scene.render.fps = int(fps)
    if int(fps) != 24:
        scene.render.frame_map_old = 24
        scene.render.frame_map_new = int(fps)
    else:
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100

    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.30
    scene.render.use_compositing = True
    scene.render.film_transparent = True
    for vl in scene.view_layers:
        vl.use_pass_mist = True
        vl.use_pass_z = True
        vl.use_pass_environment = True

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"

    # Sync compositor vignette blur size to render resolution
    ng = getattr(scene, "compositing_node_group", None)
    if ng is not None:
        rx = max(640, scene.render.resolution_x)
        ry = max(360, scene.render.resolution_y)
        for node in ng.nodes:
            if node.bl_idname == "CompositorNodeBlur":
                node.inputs["Size"].default_value = (rx * 0.16, ry * 0.16)

    print(
        f"[render_colab] FPV Mode Active: cam={cam.name} | world={w_fpv.name} | "
        f"unmuted_fcurves={unmuted} | fps={fps} (map {scene.render.frame_map_old}->{scene.render.frame_map_new})"
    )
    return unmuted


def _relocate_mp4_faststart(mp4_path: Path):
    """Pure-Python ISO-BMFF +faststart relocator: moves `moov` before `mdat` and updates stco/co64 offsets."""
    raw = mp4_path.read_bytes()
    atoms = []
    pos, n = 0, len(raw)
    while pos + 8 <= n:
        sz, tp = struct.unpack(">I4s", raw[pos:pos + 8])
        if sz == 1:
            sz = struct.unpack(">Q", raw[pos + 8:pos + 16])[0]
        elif sz == 0:
            sz = n - pos
        atoms.append((tp.decode("latin1"), pos, sz))
        pos += sz
    names = [a[0] for a in atoms]
    if "moov" not in names or "mdat" not in names or names.index("moov") < names.index("mdat"):
        return
    moov_atom = [a for a in atoms if a[0] == "moov"][0]
    moov_bytes = bytearray(raw[moov_atom[1]:moov_atom[1] + moov_atom[2]])
    shift = len(moov_bytes)
    containers = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"edts", b"dinf", b"udta"}

    def _patch(buf, start, end, delta):
        p = start
        while p + 8 <= end:
            sz, tp = struct.unpack(">I4s", buf[p:p + 8])
            hdr = 8
            if sz == 1:
                sz = struct.unpack(">Q", buf[p + 8:p + 16])[0]
                hdr = 16
            elif sz == 0:
                sz = end - p
            if tp in containers:
                _patch(buf, p + hdr, p + sz, delta)
            elif tp == b"stco":
                cnt = struct.unpack(">I", buf[p + hdr + 4:p + hdr + 8])[0]
                for i in range(cnt):
                    off = p + hdr + 8 + i * 4
                    struct.pack_into(">I", buf, off, struct.unpack(">I", buf[off:off + 4])[0] + delta)
            elif tp == b"co64":
                cnt = struct.unpack(">I", buf[p + hdr + 4:p + hdr + 8])[0]
                for i in range(cnt):
                    off = p + hdr + 8 + i * 8
                    struct.pack_into(">Q", buf, off, struct.unpack(">Q", buf[off:off + 8])[0] + delta)
            p += sz

    _patch(moov_bytes, 0, len(moov_bytes), shift)
    out = bytearray()
    for t, p, s in atoms:
        if t == "ftyp":
            out.extend(raw[p:p + s])
            out.extend(moov_bytes)
        elif t == "moov":
            continue
        else:
            out.extend(raw[p:p + s])
    mp4_path.write_bytes(out)


def _is_alpha_foliage_material(mat):
    """Detect alpha-cutout botanical leaf-sprig shaders (`Foliage_Tree_Canopy`, `Mat_Binjiang_Tree_Foliage`,
    or any material tagged `_photoreal_alpha_foliage`) so Clay AO & Wireframe passes preserve crisp
    dappled leaf silhouettes instead of turning trees into solid opaque boxes!"""
    if mat is None:
        return False
    if mat.get("_photoreal_alpha_foliage"):
        return True
    if mat.name in ("Foliage_Tree_Canopy", "Mat_Binjiang_Tree_Foliage"):
        nt = getattr(mat, "node_tree", None)
        if nt is not None and any(n.type == "TEX_IMAGE" for n in nt.nodes):
            return True
    nt = getattr(mat, "node_tree", None)
    if nt is not None:
        has_leaf_img = any(
            n.type == "TEX_IMAGE" and n.image is not None and "leaf" in n.image.name.lower()
            for n in nt.nodes
        )
        has_transp = any(n.type == "BSDF_TRANSPARENT" for n in nt.nodes)
        if has_leaf_img and has_transp:
            return True
    return False


def _find_packed_leaf_image():
    for im in bpy.data.images:
        if "leaf_sprig" in im.name.lower() or "shanghai_plane_leaf" in im.name.lower():
            return im
    for im in bpy.data.images:
        if "leaf" in im.name.lower():
            return im
    return None


def _unmute_camera_and_wordmark_actions_only():
    """Mute Day-to-Night lighting/world/exposure F-Curves while keeping `Cam_FPV_DayToNight`,
    speed-warp lens, and `SHANGHAI_Wordmark_*` monolith animation 100% synced with Beauty!"""
    _set_fpv_d2n_mute(True)
    unmuted = 0
    for act in bpy.data.actions:
        nm = act.name
        if nm in ("Cam_FPV_DayToNight_Path", "FPV_D2N_Cam_SpeedWarp_Lens") or nm.startswith("FPV_D2N_SH_Monolith_"):
            for fc in iter_action_fcurves(act):
                fc.mute = False
                unmuted += 1
    return unmuted


def _swap_scene_materials_preserving_alpha_trees(base_mat, leaf_mat):
    """Replace every mesh material slot across scene objects AND Living_City prototypes,
    routing alpha-cutout foliage slots to `leaf_mat` and all solid geometry to `base_mat`.
    Never uses opaque `vl.material_override`, preserving crisp botanical leaf silhouettes!"""
    swapped_solid = 0
    swapped_leaf = 0
    visited_meshes = set()
    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data is None:
            continue
        me = obj.data
        if len(obj.material_slots) == 0:
            if me.name not in visited_meshes:
                me.materials.append(base_mat)
                visited_meshes.add(me.name)
                swapped_solid += 1
            continue
        for idx, slot in enumerate(obj.material_slots):
            orig = slot.material
            target = leaf_mat if _is_alpha_foliage_material(orig) else base_mat
            if slot.link == "OBJECT":
                slot.material = target
            elif me.name not in visited_meshes and idx < len(me.materials):
                me.materials[idx] = target
            if target == leaf_mat:
                swapped_leaf += 1
            else:
                swapped_solid += 1
        visited_meshes.add(me.name)
    # Also catch any mesh datablock referenced solely by Geometry Nodes CollectionInfo
    for me in bpy.data.meshes:
        if me.name in visited_meshes:
            continue
        if len(me.materials) == 0:
            me.materials.append(base_mat)
            swapped_solid += 1
        else:
            for idx in range(len(me.materials)):
                orig = me.materials[idx]
                target = leaf_mat if _is_alpha_foliage_material(orig) else base_mat
                me.materials[idx] = target
                if target == leaf_mat:
                    swapped_leaf += 1
                else:
                    swapped_solid += 1
    return swapped_solid, swapped_leaf


def _build_pure_clay_ao_materials():
    """V11 Studio Architectural White-Clay AO shader (`Mat_VFX_PureClay_AO`) + alpha-cutout
    botanical leaf companion (`Mat_VFX_PureClay_AO_LeafCutout`) — ZERO wireframe lines!"""
    def _build_clay_core(nt, out_bsdf_loc=(280, 0)):
        nodes, links = nt.nodes, nt.links
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = out_bsdf_loc
        bsdf.inputs["Metallic"].default_value = 0.0
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.28

        geom = nodes.new("ShaderNodeNewGeometry")
        sep = nodes.new("ShaderNodeSeparateXYZ")
        links.new(geom.outputs["Position"], sep.inputs["Vector"])

        land_mask = nodes.new("ShaderNodeMapRange")
        land_mask.clamp = True
        land_mask.inputs["From Min"].default_value = 0.12
        land_mask.inputs["From Max"].default_value = 0.45
        links.new(sep.outputs["Z"], land_mask.inputs["Value"])

        ao = nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = 18.0
        ao_ramp = nodes.new("ShaderNodeValToRGB")
        ao_ramp.color_ramp.elements[0].position = 0.10
        ao_ramp.color_ramp.elements[0].color = (0.30, 0.32, 0.36, 1.0)  # Crisp studio crevice AO
        ao_ramp.color_ramp.elements[1].position = 0.88
        ao_ramp.color_ramp.elements[1].color = (0.76, 0.77, 0.79, 1.0)  # Museum warm porcelain clay
        links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

        mix_water = nodes.new("ShaderNodeMix")
        mix_water.data_type = "RGBA"
        mix_water.inputs[6].default_value = (0.48, 0.54, 0.60, 1.0)
        links.new(land_mask.outputs["Result"], mix_water.inputs[0])
        links.new(ao_ramp.outputs["Color"], mix_water.inputs[7])
        links.new(mix_water.outputs[2], bsdf.inputs["Base Color"])

        r_map = nodes.new("ShaderNodeMapRange")
        r_map.clamp = True
        r_map.inputs["To Min"].default_value = 0.18
        r_map.inputs["To Max"].default_value = 0.68
        links.new(land_mask.outputs["Result"], r_map.inputs["Value"])
        links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
        return bsdf

    mat_solid = bpy.data.materials.get("Mat_VFX_PureClay_AO") or bpy.data.materials.new("Mat_VFX_PureClay_AO")
    if getattr(mat_solid, "node_tree", None) is None:
        mat_solid.use_nodes = True
    nt = mat_solid.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (580, 0)
    bsdf = _build_clay_core(nt)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mat_leaf = bpy.data.materials.get("Mat_VFX_PureClay_AO_LeafCutout") or bpy.data.materials.new("Mat_VFX_PureClay_AO_LeafCutout")
    if getattr(mat_leaf, "node_tree", None) is None:
        mat_leaf.use_nodes = True
    nt_l = mat_leaf.node_tree
    nt_l.nodes.clear()
    out_l = nt_l.nodes.new("ShaderNodeOutputMaterial")
    out_l.location = (860, 0)
    bsdf_l = _build_clay_core(nt_l, out_bsdf_loc=(220, 80))
    leaf_img = _find_packed_leaf_image()
    if leaf_img is not None:
        tc = nt_l.nodes.new("ShaderNodeTexCoord")
        tex = nt_l.nodes.new("ShaderNodeTexImage")
        tex.image = leaf_img
        tex.extension = "CLIP"
        nt_l.links.new(tc.outputs["UV"], tex.inputs["Vector"])
        amap = nt_l.nodes.new("ShaderNodeMapRange")
        amap.clamp = True
        amap.inputs["From Min"].default_value = 0.26
        amap.inputs["From Max"].default_value = 0.54
        nt_l.links.new(tex.outputs["Alpha"], amap.inputs["Value"])
        transp = nt_l.nodes.new("ShaderNodeBsdfTransparent")
        mix_a = nt_l.nodes.new("ShaderNodeMixShader")
        nt_l.links.new(amap.outputs["Result"], mix_a.inputs["Fac"])
        nt_l.links.new(transp.outputs["BSDF"], mix_a.inputs[1])
        nt_l.links.new(bsdf_l.outputs["BSDF"], mix_a.inputs[2])
        nt_l.links.new(mix_a.outputs["Shader"], out_l.inputs["Surface"])
    else:
        nt_l.links.new(bsdf_l.outputs["BSDF"], out_l.inputs["Surface"])
    mat_leaf["_photoreal_alpha_foliage"] = True
    return mat_solid, mat_leaf


def _build_tech_wireframe_materials():
    """V11 Technical Blueprint Wireframe shader (`Mat_VFX_Tech_Wireframe`) + glowing alpha-cutout
    leaf companion (`Mat_VFX_Tech_Wireframe_LeafCutout`) so trees render as crisp glowing botanical
    silhouettes instead of opaque boxes!"""
    def _build_wire_core(nt, edge_boost=2.4, wire_size=1.25):
        nodes, links = nt.nodes, nt.links
        bsdf = nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (220, 60)
        bsdf.inputs["Base Color"].default_value = (0.032, 0.046, 0.072, 1.0)
        bsdf.inputs["Metallic"].default_value = 0.0
        bsdf.inputs["Roughness"].default_value = 0.82
        if "Specular IOR Level" in bsdf.inputs:
            bsdf.inputs["Specular IOR Level"].default_value = 0.15

        geom = nodes.new("ShaderNodeNewGeometry")
        sep = nodes.new("ShaderNodeSeparateXYZ")
        links.new(geom.outputs["Position"], sep.inputs["Vector"])

        # Keep ground/water grid subtly softer (0.48x) so architectural towers, bridges & cars pop cleanly!
        arch_boost = nodes.new("ShaderNodeMapRange")
        arch_boost.clamp = True
        arch_boost.inputs["From Min"].default_value = 0.25
        arch_boost.inputs["From Max"].default_value = 3.80
        arch_boost.inputs["To Min"].default_value = 0.48
        arch_boost.inputs["To Max"].default_value = 1.00
        links.new(sep.outputs["Z"], arch_boost.inputs["Value"])

        wf = nodes.new("ShaderNodeWireframe")
        wf.use_pixel_size = True
        wf.inputs["Size"].default_value = float(wire_size)

        em_str = nodes.new("ShaderNodeMath")
        em_str.operation = "MULTIPLY"
        links.new(wf.outputs["Fac"], em_str.inputs[0])
        links.new(arch_boost.outputs["Result"], em_str.inputs[1])

        em_gain = nodes.new("ShaderNodeMath")
        em_gain.operation = "MULTIPLY"
        em_gain.inputs[1].default_value = float(edge_boost)
        links.new(em_str.outputs["Value"], em_gain.inputs[0])

        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (0.42, 0.88, 1.00, 1.0)
        if "Emission Strength" in bsdf.inputs:
            links.new(em_gain.outputs["Value"], bsdf.inputs["Emission Strength"])
        return bsdf

    mat_solid = bpy.data.materials.get("Mat_VFX_Tech_Wireframe") or bpy.data.materials.new("Mat_VFX_Tech_Wireframe")
    if getattr(mat_solid, "node_tree", None) is None:
        mat_solid.use_nodes = True
    nt = mat_solid.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (560, 0)
    bsdf = _build_wire_core(nt, edge_boost=2.4, wire_size=1.25)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    mat_leaf = bpy.data.materials.get("Mat_VFX_Tech_Wireframe_LeafCutout") or bpy.data.materials.new("Mat_VFX_Tech_Wireframe_LeafCutout")
    if getattr(mat_leaf, "node_tree", None) is None:
        mat_leaf.use_nodes = True
    nt_l = mat_leaf.node_tree
    nt_l.nodes.clear()
    out_l = nt_l.nodes.new("ShaderNodeOutputMaterial")
    out_l.location = (860, 0)
    bsdf_l = nt_l.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf_l.location = (220, 80)
    bsdf_l.inputs["Base Color"].default_value = (0.035, 0.068, 0.095, 1.0)
    bsdf_l.inputs["Roughness"].default_value = 0.85
    if "Emission Color" in bsdf_l.inputs:
        bsdf_l.inputs["Emission Color"].default_value = (0.36, 0.84, 0.96, 1.0)
    leaf_img = _find_packed_leaf_image()
    if leaf_img is not None:
        tc = nt_l.nodes.new("ShaderNodeTexCoord")
        tex = nt_l.nodes.new("ShaderNodeTexImage")
        tex.image = leaf_img
        tex.extension = "CLIP"
        nt_l.links.new(tc.outputs["UV"], tex.inputs["Vector"])

        # Delicate glowing cyan botanical edge + subtle leaf-vein luminance highlight (ZERO blocky quad lines!)
        amap = nt_l.nodes.new("ShaderNodeMapRange")
        amap.clamp = True
        amap.inputs["From Min"].default_value = 0.26
        amap.inputs["From Max"].default_value = 0.54
        nt_l.links.new(tex.outputs["Alpha"], amap.inputs["Value"])

        # Silhouette rim glow where alpha transitions 0.28..0.85 + subtle inner cyan trace
        rim_lo = nt_l.nodes.new("ShaderNodeMapRange")
        rim_lo.clamp = True
        rim_lo.inputs["From Min"].default_value = 0.26
        rim_lo.inputs["From Max"].default_value = 0.82
        rim_lo.inputs["To Min"].default_value = 1.65
        rim_lo.inputs["To Max"].default_value = 0.32
        nt_l.links.new(tex.outputs["Alpha"], rim_lo.inputs["Value"])
        if "Emission Strength" in bsdf_l.inputs:
            nt_l.links.new(rim_lo.outputs["Result"], bsdf_l.inputs["Emission Strength"])

        transp = nt_l.nodes.new("ShaderNodeBsdfTransparent")
        mix_a = nt_l.nodes.new("ShaderNodeMixShader")
        nt_l.links.new(amap.outputs["Result"], mix_a.inputs["Fac"])
        nt_l.links.new(transp.outputs["BSDF"], mix_a.inputs[1])
        nt_l.links.new(bsdf_l.outputs["BSDF"], mix_a.inputs[2])
        nt_l.links.new(mix_a.outputs["Shader"], out_l.inputs["Surface"])
    else:
        if "Emission Strength" in bsdf_l.inputs:
            bsdf_l.inputs["Emission Strength"].default_value = 0.6
        nt_l.links.new(bsdf_l.outputs["BSDF"], out_l.inputs["Surface"])
    mat_leaf["_photoreal_alpha_foliage"] = True
    return mat_solid, mat_leaf


def setup_v11_clay_ao_pass_colab(scene, w, h, samples=12, fps=24):
    """V11 Separate Pure Architectural White-Clay AO Pass (12 spp, 1 bounce, alpha-cutout leafy trees preserved!)."""
    unmuted = _unmute_camera_and_wordmark_actions_only()
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" or obj.get("_night_only") or "LightTrails" in obj.name or "Horizon_Mist_Skirt" in obj.name:
            obj.hide_render = True
        elif obj.get("_fpv_only_wordmark") or obj.name.startswith("SHANGHAI_Wordmark"):
            obj.hide_viewport = False
    scene.render.film_transparent = False

    sun_d = bpy.data.lights.new("V11_Clay_Studio_KeySun", type="SUN")
    sun_d.energy = 3.0
    sun_d.color = (1.0, 0.985, 0.95)
    sun_d.angle = math.radians(5.5)
    sun_o = bpy.data.objects.new("V11_Clay_Studio_KeySun", sun_d)
    sun_o.rotation_euler = (math.radians(46.0), math.radians(14.0), math.radians(-38.0))
    scene.collection.objects.link(sun_o)

    w_clay = bpy.data.worlds.new("World_V11_PureClay_Studio")
    if getattr(w_clay, "node_tree", None) is None:
        w_clay.use_nodes = True
    wnt = w_clay.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Strength"].default_value = 1.15
    wtc = wnt.nodes.new("ShaderNodeTexCoord")
    wsep = wnt.nodes.new("ShaderNodeSeparateXYZ")
    wramp = wnt.nodes.new("ShaderNodeValToRGB")
    wramp.color_ramp.elements[0].position = 0.0
    wramp.color_ramp.elements[0].color = (0.76, 0.80, 0.86, 1.0)
    wramp.color_ramp.elements[1].position = 0.45
    wramp.color_ramp.elements[1].color = (0.92, 0.94, 0.97, 1.0)
    wnt.links.new(wtc.outputs["Generated"], wsep.inputs["Vector"])
    wnt.links.new(wsep.outputs["Z"], wramp.inputs["Fac"])
    wnt.links.new(wramp.outputs["Color"], wbg.inputs["Color"])
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])
    scene.world = w_clay

    mat_solid, mat_leaf = _build_pure_clay_ao_materials()
    n_sol, n_lf = _swap_scene_materials_preserving_alpha_trees(mat_solid, mat_leaf)
    for vl in scene.view_layers:
        vl.material_override = None
        vl.use_pass_mist = False

    cam = bpy.data.objects.get("Cam_FPV_DayToNight")
    if cam is None:
        raise RuntimeError("Cam_FPV_DayToNight not found in .blend!")
    scene.camera = cam

    scene.cycles.samples = int(samples)
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 16

    scene.render.fps = int(fps)
    if int(fps) != 24:
        scene.render.frame_map_old = 24
        scene.render.frame_map_new = int(fps)
    else:
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.14
    scene.render.use_compositing = False
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.10
    print(
        f"[render_colab] V11 Pure Clay AO Pass ready ({w}x{h} @ {samples} spp, 1 bounce, transp=16, "
        f"swapped solid={n_sol} leaf_cutout={n_lf}, cam_wordmark_fcurves={unmuted})"
    )
    return unmuted


def setup_v11_wireframe_pass_colab(scene, w, h, samples=8, fps=24):
    """V11 Separate Technical Blueprint Glowing Wireframe Pass (8 spp, 1 bounce, alpha-cutout leafy trees preserved!)."""
    unmuted = _unmute_camera_and_wordmark_actions_only()
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" or obj.get("_night_only") or "LightTrails" in obj.name or "Horizon_Mist_Skirt" in obj.name:
            obj.hide_render = True
        elif obj.get("_fpv_only_wordmark") or obj.name.startswith("SHANGHAI_Wordmark"):
            obj.hide_viewport = False
    scene.render.film_transparent = False

    sun_d = bpy.data.lights.new("V11_Wire_RimSun", type="SUN")
    sun_d.energy = 1.2
    sun_d.color = (0.55, 0.78, 1.0)
    sun_d.angle = math.radians(8.0)
    sun_o = bpy.data.objects.new("V11_Wire_RimSun", sun_d)
    sun_o.rotation_euler = (math.radians(42.0), math.radians(16.0), math.radians(-42.0))
    scene.collection.objects.link(sun_o)

    w_wire = bpy.data.worlds.new("World_V11_TechWire_Studio")
    if getattr(w_wire, "node_tree", None) is None:
        w_wire.use_nodes = True
    wnt = w_wire.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (0.018, 0.026, 0.042, 1.0)
    wbg.inputs["Strength"].default_value = 1.0
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])
    scene.world = w_wire

    mat_solid, mat_leaf = _build_tech_wireframe_materials()
    n_sol, n_lf = _swap_scene_materials_preserving_alpha_trees(mat_solid, mat_leaf)
    for vl in scene.view_layers:
        vl.material_override = None
        vl.use_pass_mist = False

    cam = bpy.data.objects.get("Cam_FPV_DayToNight")
    if cam is None:
        raise RuntimeError("Cam_FPV_DayToNight not found in .blend!")
    scene.camera = cam

    scene.cycles.samples = int(samples)
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 16

    scene.render.fps = int(fps)
    if int(fps) != 24:
        scene.render.frame_map_old = 24
        scene.render.frame_map_new = int(fps)
    else:
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.12
    scene.render.use_compositing = False
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Punchy"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.0
    print(
        f"[render_colab] V11 Tech Wireframe Pass ready ({w}x{h} @ {samples} spp, 1 bounce, transp=16, "
        f"swapped solid={n_sol} leaf_cutout={n_lf}, cam_wordmark_fcurves={unmuted})"
    )
    return unmuted


def setup_v11_nort_base_pass_colab(scene, w, h, samples=6, fps=24):
    """V11 Pass 4: Authentic Un-Raytraced Base-Shaded / Viewport-Style Look (`NO-RT BASE` / `不打光追`):
    Preserves ALL procedural building textures, glass blue tints, red Waibaidu Bridge paint, road lane
    markings, green alpha-cutout leafy trees, and `SHANGHAI` wordmark while stripping EVERY ray-traced
    phenomenon (0 cast shadows, 0 GI diffuse/glossy/transmission bounces, 0 reflections, 0 neon glow,
    0 sunset sky, 0 mist/glare) so wiping No-RT -> Cycles OptiX RT explodes with RT realism!"""
    unmuted = _unmute_camera_and_wordmark_actions_only()

    # Keep daylight base albedo (Night_Factor = 0.05, zero neon glow!)
    for ng in bpy.data.node_groups:
        if ng.bl_idname == "ShaderNodeTree" and ng.name.startswith("Shanghai_Lighting_Control"):
            v = ng.nodes.get("Night_Factor")
            if v is not None and len(v.outputs) > 0:
                v.outputs[0].default_value = 0.05
    sp_ng = bpy.data.node_groups.get("Shanghai_Finale_Sparkle")
    if sp_ng is not None:
        sv = sp_ng.nodes.get("Sparkle_Mult")
        if sv is not None and len(sv.outputs) > 0:
            sv.outputs[0].default_value = 1.00

    # Hide ALL existing lights, night-only trails, and Horizon_Mist_Skirt (which would render black when unlit!)
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" or obj.get("_night_only") or "LightTrails" in obj.name or "Horizon_Mist_Skirt" in obj.name:
            obj.hide_render = True
        elif obj.get("_fpv_only_wordmark") or obj.name.startswith("SHANGHAI_Wordmark"):
            obj.hide_viewport = False
    scene.render.film_transparent = False

    # Single clean SHADOWLESS neutral directional key sun (ZERO cast shadows!)
    sun_d = bpy.data.lights.new("V11_NoRT_Shadowless_KeySun", type="SUN")
    sun_d.energy = 1.8
    sun_d.color = (0.96, 0.98, 1.0)
    sun_d.angle = math.radians(2.0)
    if hasattr(sun_d, "use_shadow"):
        sun_d.use_shadow = False
    sun_o = bpy.data.objects.new("V11_NoRT_Shadowless_KeySun", sun_d)
    sun_o.rotation_euler = (math.radians(48.0), math.radians(12.0), math.radians(-36.0))
    scene.collection.objects.link(sun_o)

    # Flat neutral overcast viewport world (ZERO sunrise/sunset sky or reflections!)
    w_nort = bpy.data.worlds.new("World_V11_NoRT_Viewport")
    if getattr(w_nort, "node_tree", None) is None:
        w_nort.use_nodes = True
    wnt = w_nort.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Color"].default_value = (0.58, 0.64, 0.72, 1.0)
    wbg.inputs["Strength"].default_value = 0.85
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])
    scene.world = w_nort

    # Convert reflective/metallic/emissive materials to flat matte un-raytraced viewport albedo
    # (prevents mirror water & metallic curtain glass from going black with 0 glossy bounces!)
    # while keeping ALL textures, lane markings, bridge paint, and alpha-cutout leafy trees 100% intact!
    flattened = 0
    for mat in bpy.data.materials:
        nt = getattr(mat, "node_tree", None)
        if nt is None:
            continue
        nm_l = mat.name.lower()

        # Blend outer horizon skirt seamlessly into the flat overcast No-RT viewport sky (ZERO dark horizon band!)
        if "horizon_mist_skirt" in nm_l or mat.get("_night_category") == "horizon_skirt":
            nt.nodes.clear()
            mo = nt.nodes.new("ShaderNodeOutputMaterial")
            em = nt.nodes.new("ShaderNodeEmission")
            em.inputs["Color"].default_value = (0.58, 0.64, 0.72, 1.0)
            em.inputs["Strength"].default_value = 0.85
            nt.links.new(em.outputs["Emission"], mo.inputs["Surface"])
            flattened += 1
            continue

        # Replace mirror river water with flat matte viewport river blue-grey (ZERO reflections!)
        if "river_water" in nm_l or nm_l == "huangpu_river_water":
            nt.nodes.clear()
            mo = nt.nodes.new("ShaderNodeOutputMaterial")
            mb = nt.nodes.new("ShaderNodeBsdfPrincipled")
            mb.inputs["Base Color"].default_value = (0.13, 0.21, 0.29, 1.0)
            mb.inputs["Metallic"].default_value = 0.0
            mb.inputs["Roughness"].default_value = 0.90
            if "Specular IOR Level" in mb.inputs:
                mb.inputs["Specular IOR Level"].default_value = 0.05
            nt.links.new(mb.outputs["BSDF"], mo.inputs["Surface"])
            flattened += 1
            continue

        # Preserve alpha-cutout leafy trees (just flatten specular/translucency so leaves look un-raytraced matte green!)
        if _is_alpha_foliage_material(mat):
            for n in nt.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    if not n.inputs["Roughness"].is_linked:
                        n.inputs["Roughness"].default_value = 0.88
                    if "Specular IOR Level" in n.inputs:
                        n.inputs["Specular IOR Level"].default_value = 0.05
                    if "Subsurface Weight" in n.inputs:
                        n.inputs["Subsurface Weight"].default_value = 0.0
            flattened += 1
            continue

        # Keep SHANGHAI wordmark clean matte architectural ivory (zero neon bloom)
        if mat.name.startswith("Mat_SHANGHAI_"):
            for n in nt.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    n.inputs["Metallic"].default_value = 0.0
                    n.inputs["Roughness"].default_value = 0.80
                    if "Coat Weight" in n.inputs:
                        n.inputs["Coat Weight"].default_value = 0.0
                    if "Emission Strength" in n.inputs:
                        for lk in list(n.inputs["Emission Strength"].links):
                            nt.links.remove(lk)
                        n.inputs["Emission Strength"].default_value = 0.0
            flattened += 1
            continue

        # Flatten dark mirror glass & metallic curtain walls to recognizable matte slate-blue viewport albedo
        is_glass = any(k in nm_l for k in ("glass", "curtain", "window", "facade_glaz"))
        for n in list(nt.nodes):
            if n.type == "BSDF_PRINCIPLED":
                if "Metallic" in n.inputs:
                    for lk in list(n.inputs["Metallic"].links):
                        nt.links.remove(lk)
                    n.inputs["Metallic"].default_value = 0.0
                if "Roughness" in n.inputs:
                    for lk in list(n.inputs["Roughness"].links):
                        nt.links.remove(lk)
                    n.inputs["Roughness"].default_value = 0.86
                if "Specular IOR Level" in n.inputs:
                    for lk in list(n.inputs["Specular IOR Level"].links):
                        nt.links.remove(lk)
                    n.inputs["Specular IOR Level"].default_value = 0.06
                if "Coat Weight" in n.inputs:
                    for lk in list(n.inputs["Coat Weight"].links):
                        nt.links.remove(lk)
                    n.inputs["Coat Weight"].default_value = 0.0
                if "Transmission Weight" in n.inputs:
                    for lk in list(n.inputs["Transmission Weight"].links):
                        nt.links.remove(lk)
                    n.inputs["Transmission Weight"].default_value = 0.0
                if "Emission Strength" in n.inputs:
                    for lk in list(n.inputs["Emission Strength"].links):
                        nt.links.remove(lk)
                    n.inputs["Emission Strength"].default_value = 0.0
                if is_glass and "Base Color" in n.inputs and not n.inputs["Base Color"].is_linked:
                    c = n.inputs["Base Color"].default_value
                    lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                    if lum < 0.14:
                        n.inputs["Base Color"].default_value = (0.16, 0.26, 0.36, 1.0)
                elif is_glass and "Base Color" in n.inputs and n.inputs["Base Color"].is_linked:
                    # Mix softly toward visible viewport glass blue so dark reflective curtain walls read clearly without RT!
                    src_c = n.inputs["Base Color"].links[0].from_socket
                    for lk in list(n.inputs["Base Color"].links):
                        nt.links.remove(lk)
                    mx = nt.nodes.new("ShaderNodeMix")
                    mx.data_type = "RGBA"
                    mx.inputs["Factor"].default_value = 0.42
                    mx.inputs[7].default_value = (0.17, 0.27, 0.38, 1.0)
                    nt.links.new(src_c, mx.inputs[6])
                    nt.links.new(mx.outputs[2], n.inputs["Base Color"])
                flattened += 1
            elif n.type == "EMISSION":
                if "Strength" in n.inputs:
                    for lk in list(n.inputs["Strength"].links):
                        nt.links.remove(lk)
                    n.inputs["Strength"].default_value = 0.0
            elif n.type == "BSDF_GLASS":
                # Swap glass BSDF cleanly to matte viewport blue diffuse so zero black refraction holes appear!
                out_lks = list(n.outputs["BSDF"].links)
                if out_lks:
                    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
                    diff.inputs["Color"].default_value = (0.18, 0.29, 0.40, 1.0)
                    for lk in out_lks:
                        to_sock = lk.to_socket
                        nt.links.remove(lk)
                        nt.links.new(diff.outputs["BSDF"], to_sock)

    for vl in scene.view_layers:
        vl.material_override = None
        vl.use_pass_mist = False

    cam = bpy.data.objects.get("Cam_FPV_DayToNight")
    if cam is None:
        raise RuntimeError("Cam_FPV_DayToNight not found in .blend!")
    scene.camera = cam

    # Zero RT bounces (0 diffuse, 0 glossy, 0 transmission, 0 volume) + transparent_max_bounces=16 for leafy trees!
    scene.cycles.samples = int(samples)
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 0
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 16

    scene.render.fps = int(fps)
    if int(fps) != 24:
        scene.render.frame_map_old = 24
        scene.render.frame_map_new = int(fps)
    else:
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.14
    scene.render.use_compositing = False
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.15
    print(
        f"[render_colab] V11 No-RT Base Pass ready ({w}x{h} @ {samples} spp, 0 diff/glossy/trans bounces, "
        f"shadowless key sun, transp=16, flattened_mats={flattened}, cam_wordmark_fcurves={unmuted})"
    )
    return unmuted


def _build_clay_wireframe_override_material_colab():
    mat = bpy.data.materials.get("Mat_VFX_Alabaster_Clay_Wireframe")
    if mat is None:
        mat = bpy.data.materials.new("Mat_VFX_Alabaster_Clay_Wireframe")
    mat.use_nodes = True
    nt = mat.node_tree
    nodes, links = nt.nodes, nt.links
    nodes.clear()

    out = nodes.new("ShaderNodeOutputMaterial")
    bsdf = nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Specular IOR Level"].default_value = 0.35
    links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    geom = nodes.new("ShaderNodeNewGeometry")
    sep = nodes.new("ShaderNodeSeparateXYZ")
    links.new(geom.outputs["Position"], sep.inputs["Vector"])

    land_mask = nodes.new("ShaderNodeMapRange")
    land_mask.clamp = True
    land_mask.inputs["From Min"].default_value = 0.15
    land_mask.inputs["From Max"].default_value = 0.55
    links.new(sep.outputs["Z"], land_mask.inputs["Value"])

    arch_mask = nodes.new("ShaderNodeMapRange")
    arch_mask.clamp = True
    arch_mask.inputs["From Min"].default_value = 4.2
    arch_mask.inputs["From Max"].default_value = 5.2
    links.new(sep.outputs["Z"], arch_mask.inputs["Value"])

    ao = nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 22.0
    ao_ramp = nodes.new("ShaderNodeValToRGB")
    ao_ramp.color_ramp.elements[0].position = 0.12
    ao_ramp.color_ramp.elements[0].color = (0.34, 0.37, 0.43, 1.0)
    ao_ramp.color_ramp.elements[1].position = 0.88
    ao_ramp.color_ramp.elements[1].color = (0.93, 0.92, 0.89, 1.0)
    links.new(ao.outputs["AO"], ao_ramp.inputs["Fac"])

    mix_land_arch = nodes.new("ShaderNodeMix")
    mix_land_arch.data_type = "RGBA"
    mix_land_arch.inputs[6].default_value = (0.64, 0.67, 0.71, 1.0)
    links.new(arch_mask.outputs["Result"], mix_land_arch.inputs[0])
    links.new(ao_ramp.outputs["Color"], mix_land_arch.inputs[7])

    wf = nodes.new("ShaderNodeWireframe")
    wf.use_pixel_size = True
    wf.inputs["Size"].default_value = 1.15
    wf_scale = nodes.new("ShaderNodeMapRange")
    wf_scale.clamp = True
    wf_scale.inputs["To Min"].default_value = 0.22
    wf_scale.inputs["To Max"].default_value = 0.88
    links.new(arch_mask.outputs["Result"], wf_scale.inputs["Value"])

    wf_masked = nodes.new("ShaderNodeMath")
    wf_masked.operation = "MULTIPLY"
    links.new(wf.outputs["Fac"], wf_masked.inputs[0])
    links.new(wf_scale.outputs["Result"], wf_masked.inputs[1])

    mix_ink = nodes.new("ShaderNodeMix")
    mix_ink.data_type = "RGBA"
    mix_ink.inputs[7].default_value = (0.045, 0.068, 0.115, 1.0)
    links.new(wf_masked.outputs["Value"], mix_ink.inputs[0])
    links.new(mix_land_arch.outputs[2], mix_ink.inputs[6])

    mix_water = nodes.new("ShaderNodeMix")
    mix_water.data_type = "RGBA"
    mix_water.inputs[6].default_value = (0.42, 0.50, 0.58, 1.0)
    links.new(land_mask.outputs["Result"], mix_water.inputs[0])
    links.new(mix_ink.outputs[2], mix_water.inputs[7])
    links.new(mix_water.outputs[2], bsdf.inputs["Base Color"])

    r_map = nodes.new("ShaderNodeMapRange")
    r_map.clamp = True
    r_map.inputs["To Min"].default_value = 0.22
    r_map.inputs["To Max"].default_value = 0.78
    links.new(land_mask.outputs["Result"], r_map.inputs["Value"])
    links.new(r_map.outputs["Result"], bsdf.inputs["Roughness"])
    return mat


def setup_clay_studio_colab(scene, w, h, clay_samples=10, fps=24):
    _set_fpv_d2n_mute(True)
    for obj in bpy.data.objects:
        if obj.type == "LIGHT" or obj.get("_night_only") or "LightTrails" in obj.name or obj.get("_fpv_only_wordmark") or obj.name.startswith("SHANGHAI_Wordmark"):
            obj.hide_render = True
    scene.render.film_transparent = False

    sun_d = bpy.data.lights.new("Clay_Studio_KeySun", type="SUN")
    sun_d.energy = 3.2
    sun_d.color = (1.0, 0.98, 0.94)
    sun_d.angle = math.radians(4.5)
    sun_o = bpy.data.objects.new("Clay_Studio_KeySun", sun_d)
    sun_o.rotation_euler = (math.radians(48.0), math.radians(14.0), math.radians(-38.0))
    scene.collection.objects.link(sun_o)

    w_clay = bpy.data.worlds.new("World_VFX_Clay_Studio")
    w_clay.use_nodes = True
    wnt = w_clay.node_tree
    wnt.nodes.clear()
    wout = wnt.nodes.new("ShaderNodeOutputWorld")
    wbg = wnt.nodes.new("ShaderNodeBackground")
    wbg.inputs["Strength"].default_value = 1.15
    wtc = wnt.nodes.new("ShaderNodeTexCoord")
    wsep = wnt.nodes.new("ShaderNodeSeparateXYZ")
    wramp = wnt.nodes.new("ShaderNodeValToRGB")
    wramp.color_ramp.elements[0].position = 0.0
    wramp.color_ramp.elements[0].color = (0.72, 0.77, 0.84, 1.0)
    wramp.color_ramp.elements[1].position = 0.45
    wramp.color_ramp.elements[1].color = (0.90, 0.93, 0.97, 1.0)
    wnt.links.new(wtc.outputs["Generated"], wsep.inputs["Vector"])
    wnt.links.new(wsep.outputs["Z"], wramp.inputs["Fac"])
    wnt.links.new(wramp.outputs["Color"], wbg.inputs["Color"])
    wnt.links.new(wbg.outputs["Background"], wout.inputs["Surface"])
    scene.world = w_clay

    clay_mat = _build_clay_wireframe_override_material_colab()
    for vl in scene.view_layers:
        vl.material_override = clay_mat
        vl.use_pass_mist = False

    cam = bpy.data.objects.get("Cam_FPV_DayToNight")
    if cam is None:
        raise RuntimeError("Cam_FPV_DayToNight not found in .blend!")
    scene.camera = cam

    scene.cycles.samples = int(clay_samples)
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 42
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.max_bounces = 1
    scene.cycles.diffuse_bounces = 1
    scene.cycles.glossy_bounces = 0
    scene.cycles.transmission_bounces = 0
    scene.cycles.volume_bounces = 0
    scene.cycles.transparent_max_bounces = 1

    scene.render.fps = int(fps)
    if int(fps) != 24:
        scene.render.frame_map_old = 24
        scene.render.frame_map_new = int(fps)
    else:
        scene.render.frame_map_old = 100
        scene.render.frame_map_new = 100
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.14
    scene.render.use_compositing = False
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 15
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.15
    print(f"[render_colab] Clay+Wireframe Studio ready ({w}x{h} @ {clay_samples} spp, 1 bounce, fps={fps})")


def _smoothstep(a: float, b: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - a) / max(1e-6, b - a)))
    return t * t * (3.0 - 2.0 * t)


def _compute_wipe_field_colab(frame: float, uu: np.ndarray, vv: np.ndarray, fps: int = 24):
    f = float(frame) * (24.0 / max(1.0, float(fps)))
    diag_lr = 0.80 * uu + 0.20 * (1.0 - vv)
    cyan_rgb = np.array([0.16, 0.92, 1.00], dtype=np.float32)
    gold_rgb = np.array([1.00, 0.74, 0.24], dtype=np.float32)
    gold_cyan_rgb = np.array([0.62, 0.92, 0.88], dtype=np.float32)

    def _edge(sdist, col):
        b_mask = np.clip((sdist + 0.004) / 0.008, 0.0, 1.0)
        core = np.exp(-((sdist / 0.0032) ** 2))
        halo = np.exp(-((sdist / 0.018) ** 2)) * 0.55
        return b_mask, core, halo, col

    # Unidirectional full-pass Left->Right sweeps (0% -> 100%) with pure Clay holds & following restore lines
    if f <= 22:
        return np.zeros_like(uu), np.zeros_like(uu), np.zeros_like(uu), cyan_rgb
    elif f < 44:
        return _edge((-0.08 + 1.16 * _smoothstep(22, 44, f)) - diag_lr, cyan_rgb)
    elif f <= 98:
        return np.ones_like(uu), np.zeros_like(uu), np.zeros_like(uu), gold_rgb
    elif f < 120:
        return _edge(diag_lr - (-0.08 + 1.16 * _smoothstep(98, 120, f)), gold_rgb)
    elif f <= 142:
        return np.zeros_like(uu), np.zeros_like(uu), np.zeros_like(uu), gold_rgb
    elif f < 164:
        return _edge((-0.08 + 1.16 * _smoothstep(142, 164, f)) - diag_lr, gold_rgb)
    elif f <= 248:
        return np.ones_like(uu), np.zeros_like(uu), np.zeros_like(uu), cyan_rgb
    elif f < 268:
        return _edge(diag_lr - (-0.08 + 1.16 * _smoothstep(248, 268, f)), cyan_rgb)
    elif f <= 294:
        return np.zeros_like(uu), np.zeros_like(uu), np.zeros_like(uu), gold_cyan_rgb
    elif f < 316:
        return _edge((-0.08 + 1.16 * _smoothstep(294, 316, f)) - diag_lr, gold_cyan_rgb)
    return np.ones_like(uu), np.zeros_like(uu), np.zeros_like(uu), gold_cyan_rgb


def _composite_breakdown_frame_colab(fr: int, beauty_p: Path, clay_p: Path, out_p: Path, uu, vv, fps: int):
    def _load(p):
        im = bpy.data.images.load(str(p), check_existing=False)
        iw, ih = im.size[0], im.size[1]
        buf = np.empty(iw * ih * 4, dtype=np.float32)
        im.pixels.foreach_get(buf)
        bpy.data.images.remove(im)
        return buf.reshape((ih, iw, 4))[..., :3]

    beauty = _load(beauty_p)
    clay = _load(clay_p)
    b_mask, core, halo, col_rgb = _compute_wipe_field_colab(fr, uu, vv, fps=fps)
    comp = clay * (1.0 - b_mask[..., None]) + beauty * b_mask[..., None]
    comp = comp + halo[..., None] * col_rgb[None, None, :] + core[..., None] * (0.45 * col_rgb + 0.55)[None, None, :]
    h, w, _ = comp.shape
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[..., :3] = np.clip(comp, 0.0, 1.0)
    out_im = bpy.data.images.new(name="_tmp_brk", width=w, height=h, alpha=False)
    out_im.colorspace_settings.name = "sRGB"
    out_im.pixels.foreach_set(rgba.ravel())
    out_im.filepath_raw = str(out_p)
    out_im.file_format = "PNG"
    out_im.save()
    bpy.data.images.remove(out_im)


def encode_mp4(frames_dir: Path, output_mp4: Path, fps: int, prefix="frame_", f_start=1, f_end=180, w=1920, h=1080, audio_path: Path | None = None):
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    has_audio = audio_path is not None and Path(audio_path).exists()
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [
            ffmpeg,
            "-y",
            "-framerate", str(fps),
            "-start_number", str(f_start),
            "-i", str(frames_dir / f"{prefix}%04d.png"),
        ]
        if has_audio:
            cmd.extend(["-i", str(audio_path)])
        cmd.extend([
            "-c:v", "libx264",
            "-preset", "slow",
            "-crf", "16",
            "-pix_fmt", "yuv420p",
        ])
        if has_audio:
            cmd.extend([
                "-c:a", "aac",
                "-b:a", "256k",
                "-ar", "48000",
                "-ac", "2",
                "-shortest",
            ])
        cmd.extend([
            "-movflags", "+faststart",
            str(output_mp4),
        ])
        print(f"[render_colab] Encoding MP4 via ffmpeg (audio={has_audio}): {' '.join(cmd)}")
        subprocess.run(cmd, check=True)
        print(f"[render_colab] Saved video -> {output_mp4} ({output_mp4.stat().st_size / (1024*1024):.2f} MB)")
        return True

    # Built-in Blender 5.2 VSE FFmpeg H.264 (+ AAC when --audio given) fallback
    pngs = sorted(frames_dir.glob(f"{prefix}*.png"))
    if not pngs:
        print(f"[render_colab] WARNING: No {prefix}*.png frames found in {frames_dir}; skipping MP4 encoding.")
        return False

    vse_scene = bpy.data.scenes.new("Colab_VSE_Encode")
    vse_scene.render.resolution_x = w
    vse_scene.render.resolution_y = h
    vse_scene.render.resolution_percentage = 100
    vse_scene.render.fps = int(fps)
    vse_scene.frame_start = f_start
    vse_scene.frame_end = f_end
    vse_scene.render.use_sequencer = True
    vse_scene.render.use_compositing = False
    vse_scene.view_settings.view_transform = "Standard"
    vse_scene.view_settings.look = "None"
    vse_scene.view_settings.exposure = 0.0
    if hasattr(vse_scene.render.image_settings, "media_type"):
        vse_scene.render.image_settings.media_type = "VIDEO"
    else:
        vse_scene.render.image_settings.file_format = "FFMPEG"
    vse_scene.render.image_settings.color_mode = "RGB"
    vse_scene.render.ffmpeg.format = "MPEG4"
    vse_scene.render.ffmpeg.codec = "H264"
    vse_scene.render.ffmpeg.constant_rate_factor = "HIGH"
    vse_scene.render.ffmpeg.ffmpeg_preset = "GOOD"
    vse_scene.render.ffmpeg.gopsize = max(12, int(fps // 2))
    if has_audio:
        vse_scene.render.ffmpeg.audio_codec = "AAC"
        vse_scene.render.ffmpeg.audio_bitrate = 256
        vse_scene.render.ffmpeg.audio_mixrate = 48000
        vse_scene.render.ffmpeg.audio_channels = "STEREO"
        vse_scene.render.ffmpeg.audio_volume = 1.0
    else:
        vse_scene.render.ffmpeg.audio_codec = "NONE"
    vse_scene.render.use_file_extension = False
    vse_scene.render.filepath = str(output_mp4)

    vse_scene.sequence_editor_create()
    se = vse_scene.sequence_editor
    strips_coll = se.strips if hasattr(se, "strips") else se.sequences
    img_strip = strips_coll.new_image(name="Frames", filepath=str(pngs[0]), channel=1, frame_start=f_start)
    for pf in pngs[1:]:
        img_strip.elements.append(pf.name)
    if has_audio:
        snd_strip = strips_coll.new_sound(name="Soundtrack_48k", filepath=str(audio_path), channel=2, frame_start=f_start)
        snd_strip.volume = 1.0

    bpy.context.window.scene = vse_scene
    bpy.ops.render.render(animation=True, scene=vse_scene.name)
    bpy.data.scenes.remove(vse_scene)
    if not output_mp4.exists():
        cands = sorted(output_mp4.parent.glob(f"{output_mp4.stem}*.mp4"))
        if cands:
            cands[-1].rename(output_mp4)
    _relocate_mp4_faststart(output_mp4)
    print(f"[render_colab] Saved video (Blender VSE H.264 +faststart, audio={has_audio}) -> {output_mp4} ({output_mp4.stat().st_size / (1024*1024):.2f} MB)")
    return True


def main():
    args = parse_args()
    w, h = parse_resolution(args.res)
    scene = bpy.context.scene
    scene.render.resolution_x = w
    scene.render.resolution_y = h
    scene.render.resolution_percentage = 100

    # Resolve mode-appropriate FPS, samples, and frame_end defaults (V11: 552f/23.00s @ 24fps!)
    is_fpv_any = bool(args.fpv or args.fpv_breakdown)
    pass_mode = args.pass_mode.lower().strip()
    eff_fps = args.fps if args.fps is not None else (24 if is_fpv_any else 30)
    if args.frame_end is not None:
        eff_end = int(args.frame_end)
    elif is_fpv_any:
        eff_end = int(round(552 * (eff_fps / 24.0)))
    else:
        eff_end = 180
    eff_start = int(args.frame_start)
    if args.samples is not None:
        eff_samples = int(args.samples)
    elif args.fpv:
        eff_samples = (
            int(args.clay_samples) if pass_mode == "clay"
            else (int(args.wire_samples) if pass_mode == "wireframe"
                  else (int(args.nort_samples) if pass_mode == "nort" else 40))
        )
    else:
        eff_samples = 96 if args.animation else 256
    audio_path = Path(args.audio).resolve() if args.audio else None

    adaptive = 0.03 if (args.fpv and w >= 3840) else (0.02 if args.fpv else (0.025 if (args.fpv_breakdown or args.animation) else 0.015))
    backend, devices = configure_cycles_gpu(
        scene, eff_samples, adaptive_threshold=adaptive, min_samples=args.min_samples, fast_aerial=bool(args.fpv)
    )
    ext = configure_output_format(scene, args.format)

    presets = ["blue_hour", "daylight"] if args.preset == "both" else [args.preset]
    if args.cameras.lower() == "all":
        cam_names = [c for c in HERO_CAMERAS if bpy.data.objects.get(c)]
        if not cam_names:
            cam_names = [o.name for o in bpy.data.objects if o.type == "CAMERA" and "Flythrough" not in o.name and "FPV" not in o.name]
    else:
        cam_names = [c.strip() for c in args.cameras.split(",") if c.strip()]

    # Verify scene integrity
    libs = [lib.filepath for lib in bpy.data.libraries]
    unpacked = [img.name for img in bpy.data.images if img.packed_file is None and img.source == "FILE"]
    mode_label = (
        "FPV_CLAY_WIREFRAME_BREAKDOWN"
        if args.fpv_breakdown
        else (f"FPV_{pass_mode.upper()}" if args.fpv else ("FLYTHROUGH_ANIM" if args.animation else "HERO_STILLS"))
    )
    print(f"[render_colab] Blender        : {bpy.app.version_string}")
    print(f"[render_colab] Mode           : {mode_label}")
    print(f"[render_colab] Resolution     : {w}x{h} | Samples: {eff_samples} | Format: {args.format}")
    if is_fpv_any:
        print(f"[render_colab] FPV Sequence   : frames {eff_start}..{eff_end} @ {eff_fps} fps | audio={audio_path} (exists={bool(audio_path and audio_path.exists())})")
    else:
        print(f"[render_colab] Presets        : {presets}")
        print(f"[render_colab] Cameras        : {cam_names}")
    print(f"[render_colab] Packed Check   : external_libs={len(libs)}, unpacked_images={len(unpacked)}")

    if args.dry_run:
        if args.fpv_breakdown:
            setup_clay_studio_colab(scene, w, h, clay_samples=args.clay_samples, fps=eff_fps)
            yy, xx = np.mgrid[0:16, 0:16]
            uu, vv = (xx / 15.0).astype(np.float32), (yy / 15.0).astype(np.float32)
            for chk_f in (eff_start, int(round(33 * eff_fps / 24.0)), int(round(130 * eff_fps / 24.0)), int(round(305 * eff_fps / 24.0)), eff_end):
                scene.frame_set(chk_f)
                bm, _, _, _ = _compute_wipe_field_colab(chk_f, uu, vv, fps=eff_fps)
                print(
                    f"[render_colab] Breakdown Probe F{chk_f:03d}: beauty_frac={float(bm.mean()):.2f} | "
                    f"override={scene.view_layers[0].material_override.name} | cam_z={scene.camera.location.z:.1f}m"
                )
            print("[render_colab] FPV BREAKDOWN DRY RUN PASSED — ready for Clay+Wireframe GPU rendering!")
            return
        if args.fpv:
            if pass_mode == "clay":
                n_unmuted = setup_v11_clay_ao_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            elif pass_mode == "wireframe":
                n_unmuted = setup_v11_wireframe_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            elif pass_mode == "nort":
                n_unmuted = setup_v11_nort_base_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            else:
                n_unmuted = activate_fpv_mode_colab(scene, fps=eff_fps)
            if n_unmuted <= 0:
                print("[render_colab] ERROR: No FPV F-Curves found in .blend!")
                sys.exit(1)
            # Sample V11 552f (+10% speed from F072) milestones!
            ng = bpy.data.node_groups.get("Shanghai_Lighting_Control")
            w_fpv = bpy.data.worlds.get("World_DayToNight_FPV")
            w_objs = sorted([o for o in bpy.data.objects if o.name.startswith("SHANGHAI_Wordmark")], key=lambda x: x.name)
            w_obj = w_objs[0] if w_objs else None
            probes = [
                eff_start,
                int(round(32 * eff_fps / 24.0)),
                int(round(72 * eff_fps / 24.0)),
                int(round(120 * eff_fps / 24.0)),
                int(round(165 * eff_fps / 24.0)),
                int(round(172 * eff_fps / 24.0)),
                int(round(178 * eff_fps / 24.0)),
                int(round(222 * eff_fps / 24.0)),
                int(round(280 * eff_fps / 24.0)),
                int(round(310 * eff_fps / 24.0)),
                int(round(406 * eff_fps / 24.0)),
                int(round(514 * eff_fps / 24.0)),
                int(round(534 * eff_fps / 24.0)),
                eff_end,
            ]
            for chk_f in probes:
                scene.frame_set(chk_f)
                nf_v = ng.nodes["Night_Factor"].outputs[0].default_value if ng and "Night_Factor" in ng.nodes else -1.0
                sp_v = w_fpv.node_tree.nodes["Sunset_Peak"].outputs[0].default_value if w_fpv and w_fpv.node_tree and "Sunset_Peak" in w_fpv.node_tree.nodes else -1.0
                sh_h = w_obj.hide_render if w_obj else None
                print(
                    f"[render_colab] FPV({pass_mode}) Probe F{chk_f:04d}: Sunset={sp_v:.3f} NF={nf_v:.3f} | "
                    f"SHANGHAI_hide={sh_h} | exp={scene.view_settings.exposure:+.3f} | "
                    f"lens={scene.camera.data.lens:.1f}mm | cam_z={scene.camera.location.z:.1f}m"
                )
            print(f"[render_colab] FPV ({pass_mode.upper()}) DRY RUN PASSED — ready for production 2K/4K GPU rendering!")
            return
        for p in presets:
            apply_scene_preset(scene, p)
        if not args.animation and not cam_names:
            print("[render_colab] ERROR: No cameras found in scene.")
            sys.exit(1)
        missing_cams = [c for c in cam_names if bpy.data.objects.get(c) is None]
        if missing_cams:
            print(f"[render_colab] ERROR: Missing requested cameras: {missing_cams}")
            sys.exit(1)
        if args.animation and bpy.data.objects.get("Cam_Flythrough") is None:
            print("[render_colab] ERROR: Cam_Flythrough not found for animation mode.")
            sys.exit(1)
        print("[render_colab] DRY RUN PASSED — ready for production Colab GPU rendering!")
        return

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    t_total = time.time()

    if args.fpv_breakdown:
        beauty_dir = out_dir / f"fpv_d2n_{w}x{h}_{eff_fps}fps_frames"
        clay_dir = out_dir / f"fpv_clay_{w}x{h}_{eff_fps}fps_frames"
        comp_dir = out_dir / f"fpv_breakdown_{w}x{h}_{eff_fps}fps_frames"
        beauty_dir.mkdir(parents=True, exist_ok=True)
        clay_dir.mkdir(parents=True, exist_ok=True)
        comp_dir.mkdir(parents=True, exist_ok=True)
        total = eff_end - eff_start + 1

        # Auto-render any missing Beauty frames first so --fpv-breakdown works 100% standalone!
        missing_beauty = [
            fnum for fnum in range(eff_start, eff_end + 1)
            if not (beauty_dir / f"fpv_{fnum:04d}.png").exists()
            or (beauty_dir / f"fpv_{fnum:04d}.png").stat().st_size <= 10_000
        ]
        if missing_beauty:
            print(f"[render_colab] [Breakdown] Rendering {len(missing_beauty)} missing Beauty frames first...")
            activate_fpv_mode_colab(scene, fps=eff_fps)
            scene.render.image_settings.file_format = "PNG"
            scene.render.image_settings.color_mode = "RGB"
            scene.render.image_settings.color_depth = "8"
            scene.render.image_settings.compression = 15
            for idx, fnum in enumerate(missing_beauty, start=1):
                scene.frame_set(fnum)
                scene.render.filepath = str(beauty_dir / f"fpv_{fnum:04d}.png")
                bpy.ops.render.render(write_still=True)
                if idx == 1 or idx % 20 == 0 or idx == len(missing_beauty):
                    print(f"[render_colab] [Breakdown Beauty] {idx}/{len(missing_beauty)} (F{fnum:04d})", flush=True)

        # Render fast 1-bounce Alabaster Clay + Dark-Ink Wireframe pass
        setup_clay_studio_colab(scene, w, h, clay_samples=args.clay_samples, fps=eff_fps)
        for idx, fnum in enumerate(range(eff_start, eff_end + 1), start=1):
            clay_p = clay_dir / f"clay_{fnum:04d}.png"
            if args.resume and clay_p.exists() and clay_p.stat().st_size > 8_000:
                continue
            scene.frame_set(fnum)
            scene.render.filepath = str(clay_p)
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            if idx == 1 or idx % 20 == 0 or idx == total:
                print(
                    f"[render_colab] [Breakdown Clay] Frame {fnum}/{eff_end} ({idx}/{total}) | {time.time()-t0:.2f}s/fr",
                    flush=True,
                )

        # Vectorized NumPy Glowing Architectural Scanner Wipe Compositing
        yy, xx = np.mgrid[0:h, 0:w]
        uu = (xx / float(max(1, w - 1))).astype(np.float32)
        vv = (yy / float(max(1, h - 1))).astype(np.float32)
        for idx, fnum in enumerate(range(eff_start, eff_end + 1), start=1):
            _composite_breakdown_frame_colab(
                fnum,
                beauty_dir / f"fpv_{fnum:04d}.png",
                clay_dir / f"clay_{fnum:04d}.png",
                comp_dir / f"brk_{fnum:04d}.png",
                uu,
                vv,
                fps=eff_fps,
            )
            if idx == 1 or idx % 50 == 0 or idx == total:
                print(f"[render_colab] [Breakdown Comp] Frame {fnum}/{eff_end} ({idx}/{total})", flush=True)

        res_tag = args.res.lower().strip()
        mp4_path = out_dir / f"shanghai_fpv_clay_wireframe_breakdown_{res_tag}_{eff_fps}fps.mp4"
        encode_mp4(comp_dir, mp4_path, eff_fps, prefix="brk_", f_start=eff_start, f_end=eff_end, w=w, h=h)
        print(f"[render_colab] FPV BREAKDOWN ALL DONE in {time.time() - t_total:.1f}s -> {mp4_path}")
    elif args.fpv:
        if pass_mode == "clay":
            setup_v11_clay_ao_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            sub_dir_name = f"fpv_clay_{w}x{h}_{eff_fps}fps_frames"
            prefix = "clay_"
            min_ok_bytes = 6_000
        elif pass_mode == "wireframe":
            setup_v11_wireframe_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            sub_dir_name = f"fpv_wire_{w}x{h}_{eff_fps}fps_frames"
            prefix = "wire_"
            min_ok_bytes = 4_000
        elif pass_mode == "nort":
            setup_v11_nort_base_pass_colab(scene, w, h, samples=eff_samples, fps=eff_fps)
            sub_dir_name = f"fpv_nort_{w}x{h}_{eff_fps}fps_frames"
            prefix = "nort_"
            min_ok_bytes = 6_000
        else:
            activate_fpv_mode_colab(scene, fps=eff_fps)
            sub_dir_name = f"fpv_d2n_{w}x{h}_{eff_fps}fps_frames"
            prefix = "fpv_"
            min_ok_bytes = 10_000

        # Force fast 8-bit RGB PNG for video sequence
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"
        scene.render.image_settings.compression = 15

        frames_dir = out_dir / sub_dir_name
        frames_dir.mkdir(parents=True, exist_ok=True)
        total = eff_end - eff_start + 1
        for idx, fnum in enumerate(range(eff_start, eff_end + 1), start=1):
            frame_path = frames_dir / f"{prefix}{fnum:04d}.png"
            if args.resume and frame_path.exists() and frame_path.stat().st_size > min_ok_bytes:
                if idx == 1 or idx % 20 == 0 or idx == total:
                    print(f"[render_colab] [FPV-{pass_mode}] Resume skip frame {fnum}/{eff_end} ({idx}/{total})", flush=True)
                continue
            scene.frame_set(fnum)
            scene.render.filepath = str(frame_path)
            t0 = time.time()
            bpy.ops.render.render(write_still=True)
            dt = time.time() - t0
            elapsed = time.time() - t_total
            eta = (elapsed / idx) * (total - idx)
            print(
                f"[render_colab] [FPV-{pass_mode}] Frame {fnum}/{eff_end} ({idx}/{total}) | {dt:.1f}s/fr | ETA={eta:.0f}s",
                flush=True,
            )
        res_tag = args.res.lower().strip()
        if pass_mode == "beauty":
            mp4_path = out_dir / f"shanghai_fpv_day_to_night_{res_tag}_{eff_fps}fps.mp4"
            encode_mp4(frames_dir, mp4_path, eff_fps, prefix=prefix, f_start=eff_start, f_end=eff_end, w=w, h=h, audio_path=audio_path)
            print(f"[render_colab] FPV ALL DONE in {time.time() - t_total:.1f}s -> {mp4_path}")
        else:
            print(f"[render_colab] FPV-{pass_mode.upper()} FRAMES ALL DONE in {time.time() - t_total:.1f}s -> {frames_dir}")
    elif args.animation:
        fly_cam = bpy.data.objects.get("Cam_Flythrough")
        if fly_cam is None:
            raise RuntimeError("Cam_Flythrough not found in scene!")
        scene.camera = fly_cam
        # Force 8-bit PNG for video frame pipeline
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "8"

        for preset in presets:
            apply_scene_preset(scene, preset)
            frames_dir = out_dir / f"flythrough_{preset}_frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            for fnum in range(eff_start, eff_end + 1):
                frame_path = frames_dir / f"frame_{fnum:04d}.png"
                if args.resume and frame_path.exists() and frame_path.stat().st_size > 10_000:
                    continue
                scene.frame_set(fnum)
                scene.render.filepath = str(frame_path)
                t0 = time.time()
                bpy.ops.render.render(write_still=True)
                print(
                    f"[render_colab] [{preset}] Frame {fnum}/{eff_end} done in {time.time() - t0:.1f}s",
                    flush=True,
                )
            mp4_path = out_dir / f"shanghai_flythrough_{preset}_{w}x{h}.mp4"
            encode_mp4(frames_dir, mp4_path, eff_fps, prefix="frame_", f_start=eff_start, f_end=eff_end, w=w, h=h)
    else:
        rendered = []
        for preset in presets:
            apply_scene_preset(scene, preset)
            for cam_name in cam_names:
                cam_obj = bpy.data.objects.get(cam_name)
                if cam_obj is None or cam_obj.type != "CAMERA":
                    print(f"[render_colab] WARNING: Camera '{cam_name}' not found, skipping.")
                    continue
                scene.camera = cam_obj
                out_file = out_dir / f"{cam_name}_{preset}_{w}x{h}{ext}"
                scene.render.filepath = str(out_file)
                t0 = time.time()
                print(
                    f"\n[render_colab] >>> Rendering {cam_name} | preset={preset} | {w}x{h} @ {eff_samples} spp ...",
                    flush=True,
                )
                bpy.ops.render.render(write_still=True)
                elapsed = time.time() - t0
                print(f"[render_colab] <<< Finished {out_file.name} in {elapsed:.1f}s", flush=True)
                rendered.append(str(out_file))

        print(f"\n[render_colab] ALL DONE: {len(rendered)} image(s) rendered in {time.time() - t_total:.1f}s")
        for r in rendered:
            print(f"  - {r}")


if __name__ == "__main__":
    main()
