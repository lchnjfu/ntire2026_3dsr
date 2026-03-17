#!/usr/bin/env python3
"""
AutoResearch: Editable training script for 3DGS Super-Resolution.

This is the ONLY file the agent should modify.
The editable section is between EDITABLE START and EDITABLE END.

Usage:
    python train.py --scene WestResearchAreas --track 1 --device cuda:0
    python train.py --scene EastResearchAreas --track 1 --device cuda:0 --test

Output format (MUST be present in stdout):
    FINAL_METRICS: train_psnr=XX.XX val_psnr=XX.XX num_gs=XXXXXX memory_gb=XX.X
"""

import argparse
import gc
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# Add project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.gaussian_splatting import GaussianModel, GaussianRenderer
from models.pipeline import SR3DLoss
from models.sr_module import load_pretrained_sr
from utils.camera import load_cameras
from utils.metrics import psnr_torch

# Fixed constants (DO NOT MODIFY)
VALID_INDICES = [6, 16, 22, 25, 39, 50, 51, 52, 66, 71]
OUTPUT_W = 1368
OUTPUT_H = 912
TIME_BUDGET = 600  # 10 minutes max


# === EDITABLE START === (Agent: modify ONLY this section) ==================

# Per-scene hyperparameter presets
SCENE_PRESETS = {
    "WestResearchAreas": {
        "total_iters": 2000,
        "lr_xyz": 8e-5,
        "lr_features": 2.5e-3,
        "lr_opacity": 5e-2,
        "lr_scaling": 3e-3,
        "lr_rotation": 8e-4,
        "lr_decay_ratio": 0.01,
        "train_scale": 2,        # Train at 2x LR resolution
        "densify_from": 100,
        "densify_until": 1200,
        "densify_every": 100,
        "grad_threshold": 0.0001,
        "max_num_gaussians": 10_000_000,
        "l1_weight": 1.0,
        "ssim_weight": 0.2,
        "early_stop_patience": 1000,
        # Ghost pruning: remove 73-81% ghost Gaussians
        "prune_ghosts": True,
        "prune_threshold": 0.1,
        # Pre-splitting: expand large Gaussians
        "pre_split": True,
        "split_scale_factor": 2.0,
    },
    "WestAccommodationAreas": {
        "total_iters": 5000,
        "lr_xyz": 1.6e-4,
        "lr_features": 2.5e-3,
        "lr_opacity": 5e-2,
        "lr_scaling": 5e-3,
        "lr_rotation": 1e-3,
        "lr_decay_ratio": 0.01,
        "train_scale": 2,
        "densify_from": 300,
        "densify_until": 2500,
        "densify_every": 100,
        "grad_threshold": 0.00015,
        "max_num_gaussians": 4_000_000,
        "l1_weight": 1.0,
        "ssim_weight": 0.2,
        "early_stop_patience": 2000,
        "prune_ghosts": False,
        "prune_threshold": 0.1,
        "pre_split": False,
        "split_scale_factor": 2.0,
    },
    "WestTeachingAreas": {
        "total_iters": 4000,
        "lr_xyz": 1.2e-4,
        "lr_features": 2.5e-3,
        "lr_opacity": 5e-2,
        "lr_scaling": 4e-3,
        "lr_rotation": 8e-4,
        "lr_decay_ratio": 0.01,
        "train_scale": 2,
        "densify_from": 200,
        "densify_until": 1500,
        "densify_every": 150,
        "grad_threshold": 0.0002,
        "max_num_gaussians": 4_500_000,
        "l1_weight": 0.8,
        "ssim_weight": 0.2,
        "perceptual_weight": 0.1,
        "early_stop_patience": 1200,
        "prune_ghosts": False,
        "prune_threshold": 0.1,
        "pre_split": False,
        "split_scale_factor": 2.0,
    },
    # Default preset for test scenes
    "default": {
        "total_iters": 2000,
        "lr_xyz": 1e-4,
        "lr_features": 2.5e-3,
        "lr_opacity": 5e-2,
        "lr_scaling": 5e-3,
        "lr_rotation": 1e-3,
        "lr_decay_ratio": 0.01,
        "train_scale": 2,
        "densify_from": 200,
        "densify_until": 1200,
        "densify_every": 150,
        "grad_threshold": 0.0002,
        "max_num_gaussians": 5_000_000,
        "l1_weight": 1.0,
        "ssim_weight": 0.2,
        "early_stop_patience": 1500,
        "prune_ghosts": False,
        "prune_threshold": 0.1,
        "pre_split": False,
        "split_scale_factor": 2.0,
    },
}


def get_preset(scene_name):
    """Get hyperparameter preset for a scene."""
    if scene_name in SCENE_PRESETS:
        return dict(SCENE_PRESETS[scene_name])
    return dict(SCENE_PRESETS["default"])


def preprocess_gaussians(gaussians, preset, device):
    """Optional Gaussian preprocessing before training.

    Modify this function to implement ghost pruning, pre-splitting,
    opacity manipulation, etc.
    """
    if preset["prune_ghosts"]:
        with torch.no_grad():
            opacities = torch.sigmoid(gaussians.opacity).squeeze()
            keep_mask = opacities > preset["prune_threshold"]
            n_before = gaussians.num_gaussians
            gaussians._prune_gaussians(keep_mask)
            n_after = gaussians.num_gaussians
            print(f"  Ghost pruning: {n_before:,} -> {n_after:,} "
                  f"(removed {n_before - n_after:,}, {100*(n_before-n_after)/n_before:.0f}%)")

    if preset.get("opacity_boost", False):
        with torch.no_grad():
            # Boost all opacities to at least target value
            target_opacity = preset.get("boost_target", 0.5)
            target_logit = torch.log(torch.tensor(target_opacity / (1 - target_opacity)))
            low_mask = gaussians.opacity.squeeze() < target_logit
            n_boosted = low_mask.sum().item()
            gaussians.opacity.data[low_mask] = target_logit
            print(f"  Opacity boost: {n_boosted:,} Gaussians boosted to {target_opacity}")

    if preset["pre_split"]:
        with torch.no_grad():
            scene_extent = gaussians.xyz.max(0).values - gaussians.xyz.min(0).values
            hr_pixel_size = scene_extent.max().item() / 5000.0  # approximate
            scales = torch.exp(gaussians.scaling).max(dim=1).values
            large_mask = scales > hr_pixel_size * preset["split_scale_factor"]
            n_large = large_mask.sum().item()
            if 0 < n_large < gaussians.num_gaussians * 0.8:
                gaussians._split_gaussians(large_mask, n_splits=2)
                print(f"  Pre-split: {n_large:,} large -> {gaussians.num_gaussians:,} total")

    print(f"  After preprocessing: {gaussians.num_gaussians:,} Gaussians")
    return gaussians


def build_loss_fn(preset):
    """Build loss function based on preset."""
    return SR3DLoss(
        l1_weight=preset["l1_weight"],
        ssim_weight=preset["ssim_weight"],
        perceptual_weight=preset.get("perceptual_weight", 0.0),
        depth_tv_weight=0.0,
    )


def build_lr_schedule(preset):
    """Build learning rate schedule."""
    lr_init = preset["lr_xyz"]
    lr_final = lr_init * preset["lr_decay_ratio"]
    max_steps = preset["total_iters"]

    def schedule(step):
        if lr_init == lr_final or max_steps == 0:
            return 1.0
        t = np.clip(step / max_steps, 0, 1)
        log_lerp = np.exp(np.log(lr_init) * (1 - t) + np.log(max(lr_final, 1e-10)) * t)
        return log_lerp / lr_init

    return schedule

# === EDITABLE END === ======================================================


# Fixed infrastructure below (DO NOT MODIFY)

def tiled_sr_forward(sr_model, image, upscale, tile_size=256, overlap=32):
    _, c, h, w = image.shape
    out_h, out_w = h * upscale, w * upscale
    output = torch.zeros(1, c, out_h, out_w, device=image.device)
    weight = torch.zeros(1, 1, out_h, out_w, device=image.device)
    stride = tile_size - overlap
    for y in range(0, h, stride):
        for x in range(0, w, stride):
            y_end = min(y + tile_size, h)
            x_end = min(x + tile_size, w)
            y_start = max(y_end - tile_size, 0)
            x_start = max(x_end - tile_size, 0)
            tile = image[:, :, y_start:y_end, x_start:x_end]
            _, _, th, tw = tile.shape
            pad_h = (16 - th % 16) % 16
            pad_w = (16 - tw % 16) % 16
            if pad_h > 0 or pad_w > 0:
                tile = F.pad(tile, (0, pad_w, 0, pad_h), mode="reflect")
            sr_tile = sr_model(tile).clamp(0, 1)
            sr_tile = sr_tile[:, :, :th * upscale, :tw * upscale]
            oy_s = y_start * upscale
            ox_s = x_start * upscale
            output[:, :, oy_s:oy_s + sr_tile.shape[2], ox_s:ox_s + sr_tile.shape[3]] += sr_tile
            weight[:, :, oy_s:oy_s + sr_tile.shape[2], ox_s:ox_s + sr_tile.shape[3]] += 1.0
    return output / weight.clamp(min=1.0)


@torch.no_grad()
def load_cached_sr_targets(scene, track, target_h, target_w):
    """Try to load cached SR targets from prepare.py cache."""
    cache_file = PROJECT_ROOT / "autoresearch" / ".cache" / f"sr_targets_{scene}_track{track}.pt"
    if not cache_file.exists():
        return None

    print(f"[SRTargets] Loading cached targets from {cache_file}")
    cache_data = torch.load(cache_file, map_location="cpu", weights_only=False)
    cached_targets = cache_data["targets"]
    meta = cache_data["metadata"]
    cached_h, cached_w = meta["target_h"], meta["target_w"]

    # Resize if needed
    if cached_h != target_h or cached_w != target_w:
        print(f"[SRTargets] Resizing cached {cached_h}x{cached_w} -> {target_h}x{target_w}")
        targets = {}
        for k, v in cached_targets.items():
            targets[k] = F.interpolate(v, size=(target_h, target_w),
                                       mode="bilinear", align_corners=False)
        return targets
    return cached_targets


@torch.no_grad()
def generate_sr_targets(cameras, renderer, gaussians, lr_h, lr_w,
                        target_h, target_w, device, scene=None, track=None):
    """Generate SR targets. Uses cache from prepare.py if available."""
    # Try cache first (much faster)
    if scene and track:
        cached = load_cached_sr_targets(scene, track, target_h, target_w)
        if cached is not None:
            print(f"[SRTargets] Using {len(cached)} cached targets ({target_h}x{target_w})")
            return cached

    print(f"[SRTargets] LR({lr_h}x{lr_w}) -> HAT 4x -> resize({target_h}x{target_w})")
    print(f"[SRTargets] No cache found, generating inline (slow)...")

    lr_images = {}
    for i, cam in enumerate(cameras):
        lr_result = renderer.render(gaussians, cam, lr_h, lr_w)
        lr_images[i] = lr_result["image"].cpu()
        if (i + 1) % 50 == 0 or (i + 1) == len(cameras):
            print(f"[SRTargets]   LR render {i+1}/{len(cameras)}")

    gaussians.cpu()
    torch.cuda.empty_cache()

    sr_model = load_pretrained_sr("hat", upscale=4, device=device)
    sr_model.eval()

    targets = {}
    for i in range(len(cameras)):
        lr_img = lr_images[i].unsqueeze(0).to(device)
        sr_img = tiled_sr_forward(sr_model, lr_img, 4).clamp(0, 1)
        if sr_img.shape[2] != target_h or sr_img.shape[3] != target_w:
            sr_img = F.interpolate(sr_img, size=(target_h, target_w),
                                   mode="bilinear", align_corners=False)
        targets[i] = sr_img.cpu()
        del lr_img, sr_img
        if (i + 1) % 20 == 0 or (i + 1) == len(cameras):
            print(f"[SRTargets]   SR {i+1}/{len(cameras)}")

    del lr_images, sr_model
    gaussians.to(device)
    torch.cuda.empty_cache()

    # Save to cache for next run
    if scene and track:
        cache_dir = PROJECT_ROOT / "autoresearch" / ".cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir / f"sr_targets_{scene}_track{track}.pt"
        cache_data = {
            "targets": targets,
            "metadata": {"scene": scene, "track": track,
                         "lr_h": lr_h, "lr_w": lr_w,
                         "target_h": target_h, "target_w": target_w,
                         "n_cameras": len(cameras)},
        }
        torch.save(cache_data, cache_file)
        print(f"[SRTargets] Saved cache to {cache_file}")

    return targets


def train(args):
    device = torch.device(args.device)
    start_time = time.time()

    # Get preset
    preset = get_preset(args.scene)
    print(f"Scene: {args.scene}, Track: {args.track}")
    print(f"Preset: {json.dumps(preset, indent=2)}")

    # Data paths
    is_test = args.test
    if is_test:
        ply_path = f"test_data/track{args.track}/track{args.track}/{args.scene}/point_cloud/iteration_30000/point_cloud.ply"
        cam_path = f"test_data/track{args.track}/test_camera_poses/{args.scene}"
    else:
        ply_path = f"valid_data/track{args.track}/{args.scene}/point_cloud/iteration_30000/point_cloud.ply"
        cam_path = f"valid_data/track{args.track}_validation_camera_poses/{args.scene}"

    # Load
    cameras = load_cameras(cam_path)
    print(f"Loaded {len(cameras)} cameras")

    gaussians = GaussianModel()
    gaussians.load_ply(ply_path)
    gaussians.to(device)
    renderer = GaussianRenderer()
    print(f"Loaded {gaussians.num_gaussians:,} Gaussians")

    # Preprocess (from editable section)
    gaussians = preprocess_gaussians(gaussians, preset, device)

    # Resolution
    cam0 = cameras[0]
    lr_h = cam0.height // 4 if cam0.height > 1000 else cam0.height
    lr_w = cam0.width // 4 if cam0.width > 1000 else cam0.width
    train_h = lr_h * preset["train_scale"]
    train_w = lr_w * preset["train_scale"]
    print(f"Resolution: LR={lr_h}x{lr_w}, Train={train_h}x{train_w}")

    # Generate SR targets (uses cache from prepare.py if available)
    targets = generate_sr_targets(cameras, renderer, gaussians,
                                  lr_h, lr_w, train_h, train_w, device,
                                  scene=args.scene, track=args.track)

    # Setup training
    total_iters = preset["total_iters"]
    lr_sched = build_lr_schedule(preset)
    loss_fn = build_loss_fn(preset)

    param_groups = [
        {"params": [gaussians.xyz], "lr": preset["lr_xyz"], "name": "xyz"},
        {"params": [gaussians.features_dc], "lr": preset["lr_features"], "name": "features_dc"},
        {"params": [gaussians.features_rest], "lr": preset["lr_features"] / 20.0, "name": "features_rest"},
        {"params": [gaussians.opacity], "lr": preset["lr_opacity"], "name": "opacity"},
        {"params": [gaussians.scaling], "lr": preset["lr_scaling"], "name": "scaling"},
        {"params": [gaussians.rotation], "lr": preset["lr_rotation"], "name": "rotation"},
    ]
    optimizer = torch.optim.Adam(param_groups, eps=1e-15)

    scene_extent = (gaussians.xyz.max(0).values - gaussians.xyz.min(0).values).max().item()
    gaussians.setup_densification()

    cam_indices = list(range(len(cameras)))
    best_psnr = -float('inf')
    best_iter = 0

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_ply_path = str(output_dir / "gaussians_best.ply")

    # Training loop
    print(f"\nTraining {total_iters} iterations...")
    for iteration in range(1, total_iters + 1):
        # Time budget check
        elapsed = time.time() - start_time
        if elapsed > TIME_BUDGET:
            print(f"  TIME BUDGET exceeded ({elapsed:.0f}s > {TIME_BUDGET}s)")
            break

        # LR schedule
        for pg in optimizer.param_groups:
            if pg["name"] == "xyz":
                pg["lr"] = preset["lr_xyz"] * lr_sched(iteration)

        # Random camera
        idx = random.choice(cam_indices)
        target = targets[idx].to(device)

        # Render
        result = renderer.render(gaussians, cameras[idx], train_h, train_w)
        rendered = result["image"].unsqueeze(0)

        # Loss
        losses = loss_fn(rendered, target)
        loss = losses["total"]

        optimizer.zero_grad()
        loss.backward()

        # Densification
        if preset["densify_from"] <= iteration <= preset["densify_until"]:
            gaussians.update_densification_stats()
            if iteration % preset["densify_every"] == 0:
                n_before = gaussians.num_gaussians
                gaussians.densify_and_prune(
                    grad_threshold=preset["grad_threshold"],
                    min_opacity=0.005,
                    max_screen_size=20.0,
                    scene_extent=scene_extent,
                    max_num_gaussians=preset["max_num_gaussians"],
                )
                n_after = gaussians.num_gaussians
                if n_before != n_after:
                    param_groups = [
                        {"params": [gaussians.xyz], "lr": preset["lr_xyz"] * lr_sched(iteration), "name": "xyz"},
                        {"params": [gaussians.features_dc], "lr": preset["lr_features"], "name": "features_dc"},
                        {"params": [gaussians.features_rest], "lr": preset["lr_features"] / 20.0, "name": "features_rest"},
                        {"params": [gaussians.opacity], "lr": preset["lr_opacity"], "name": "opacity"},
                        {"params": [gaussians.scaling], "lr": preset["lr_scaling"], "name": "scaling"},
                        {"params": [gaussians.rotation], "lr": preset["lr_rotation"], "name": "rotation"},
                    ]
                    optimizer = torch.optim.Adam(param_groups, eps=1e-15)
                    gaussians.setup_densification()

        optimizer.step()

        # Logging
        with torch.no_grad():
            cur_psnr = psnr_torch(rendered.clamp(0, 1), target).item()

        if cur_psnr > best_psnr:
            best_psnr = cur_psnr
            best_iter = iteration
            gaussians.save_ply(best_ply_path)

        if iteration % 200 == 0 or iteration == total_iters:
            elapsed = time.time() - start_time
            it_s = iteration / elapsed if elapsed > 0 else 0
            mem_gb = torch.cuda.max_memory_allocated(device) / 1e9
            print(f"  [{iteration}/{total_iters}] loss={loss.item():.4f} "
                  f"psnr={cur_psnr:.2f} best={best_psnr:.2f}@{best_iter} "
                  f"GS={gaussians.num_gaussians:,} mem={mem_gb:.1f}GB ({it_s:.1f} it/s)")

        # Early stopping
        if iteration - best_iter > preset["early_stop_patience"]:
            print(f"  Early stop at {iteration}")
            break

    # Save final
    gaussians.save_ply(str(output_dir / "gaussians_final.ply"))

    # Compute final metrics
    mem_gb = torch.cuda.max_memory_allocated(device) / 1e9
    elapsed = time.time() - start_time

    # Validation PSNR on holdout views
    val_psnrs = []
    with torch.no_grad():
        # Reload best model
        best_gs = GaussianModel()
        best_gs.load_ply(best_ply_path)
        best_gs.to(device)

        for vi in VALID_INDICES:
            if vi < len(cameras):
                cam = cameras[vi]
                target = targets[vi].to(device)
                result = renderer.render(best_gs, cam, train_h, train_w)
                rendered = result["image"].unsqueeze(0).clamp(0, 1)
                p = psnr_torch(rendered, target).item()
                val_psnrs.append(p)

    val_psnr = np.mean(val_psnrs) if val_psnrs else best_psnr

    # MUST print this line (evaluated by the agent loop)
    print(f"\nFINAL_METRICS: train_psnr={best_psnr:.2f} val_psnr={val_psnr:.2f} "
          f"num_gs={gaussians.num_gaussians} memory_gb={mem_gb:.1f}")
    print(f"Total time: {elapsed:.0f}s ({elapsed/60:.1f}min)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", type=str, required=True)
    parser.add_argument("--track", type=int, required=True, choices=[1, 2])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--test", action="store_true", help="Use test data")
    args = parser.parse_args()

    if args.output_dir is None:
        prefix = "test" if args.test else "valid"
        args.output_dir = f"autoresearch/runs/{prefix}_track{args.track}/{args.scene}"

    train(args)


if __name__ == "__main__":
    main()
