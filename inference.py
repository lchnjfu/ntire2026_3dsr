#!/usr/bin/env python3
"""
train_final_0318.py — Generate final test submission using autoresearch-optimized HP.

Best HP from autoresearch (0318):
  T1: ssim=3.0, lr_xyz=5e-5, iters=1000, train_scale=1, warmup=100
  T2: no training (original PLY is optimal)

Usage:
    python train_final_0318.py --track 1 --device cuda:4
    python train_final_0318.py --track 2 --device cuda:5
"""
import argparse, gc, json, math, os, random, sys, time, zipfile
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from models.gaussian_splatting import GaussianModel, GaussianRenderer
from utils.camera import load_cameras
from utils.metrics import psnr_torch
import cv2

OUTPUT_W, OUTPUT_H, DEPTH_SCALE = 1368, 912, 256.0
TEST_SCENES = ["EastResearchAreas", "NorthAreas"]
EXP_DIR = PROJECT_ROOT / "experiments" / "autoresearch_0318"

# Autoresearch-optimized HP (from 60 experiments per scene)
BEST_HP_T1 = {
    "total_iters": 1000, "warmup_iters": 100,
    "lr_xyz": 5e-5, "lr_features": 1e-3, "lr_opacity": 5e-2,
    "lr_scaling": 5e-3, "lr_rotation": 1e-3, "lr_decay_ratio": 0.01,
    "l1_weight": 1.0, "ssim_weight": 3.0, "train_scale": 1,
    "densify_from": 200, "densify_until": 900, "densify_every": 150,
    "grad_threshold": 0.0002, "max_num_gaussians": 5_000_000,
}

def ssim_loss(p, t, win=11):
    C1,C2=0.01**2,0.03**2; C=p.shape[1]; d=p.device; s=1.5
    c=torch.arange(win,dtype=torch.float32,device=d)-win//2
    g=torch.exp(-c**2/(2*s**2)); g/=g.sum()
    w=(g.unsqueeze(1)*g.unsqueeze(0)).unsqueeze(0).unsqueeze(0).expand(C,1,-1,-1)
    pd=win//2
    m1=F.conv2d(p,w,padding=pd,groups=C);m2=F.conv2d(t,w,padding=pd,groups=C)
    s1=F.conv2d(p*p,w,padding=pd,groups=C)-m1*m1;s2=F.conv2d(t*t,w,padding=pd,groups=C)-m2*m2
    s12=F.conv2d(p*t,w,padding=pd,groups=C)-m1*m2
    return 1-((2*m1*m2+C1)*(2*s12+C2)/((m1**2+m2**2+C1)*(s1+s2+C2))).mean()

def train_scene(scene, track, hp, device):
    """Train one test scene with given HP."""
    ply = f"test_data/track{track}/track{track}/{scene}/point_cloud/iteration_30000/point_cloud.ply"
    cam = f"test_data/track{track}/test_camera_poses/{scene}"
    cameras = load_cameras(cam)
    gs = GaussianModel(sh_degree=3); gs.load_ply(ply); gs = gs.to(device)
    print(f"  {scene}: {gs.num_gaussians:,} GS, {len(cameras)} cams")

    cam0 = cameras[0]
    lr_h = cam0.height // 4 if cam0.height > 1000 else cam0.height
    lr_w = cam0.width // 4 if cam0.width > 1000 else cam0.width
    rh, rw = lr_h * hp["train_scale"], lr_w * hp["train_scale"]

    # Load SR targets
    cache = PROJECT_ROOT / "autoresearch" / ".cache" / f"sr_targets_{scene}_track{track}.pt"
    if not cache.exists():
        print(f"  WARNING: No SR targets, skipping training")
        return gs
    data = torch.load(cache, map_location="cpu", weights_only=False)
    targets = data["targets"]
    for k, v in targets.items():
        if v.shape[2] != rh or v.shape[3] != rw:
            targets[k] = F.interpolate(v, (rh, rw), mode="bilinear", align_corners=False)

    renderer = GaussianRenderer(bg_color=torch.ones(3))
    pgs = [
        {"params": [gs.xyz], "lr": hp["lr_xyz"], "name": "xyz"},
        {"params": [gs.features_dc], "lr": hp["lr_features"], "name": "dc"},
        {"params": [gs.features_rest], "lr": hp["lr_features"]/20, "name": "rest"},
        {"params": [gs.opacity], "lr": hp["lr_opacity"], "name": "opa"},
        {"params": [gs.scaling], "lr": hp["lr_scaling"], "name": "scl"},
        {"params": [gs.rotation], "lr": hp["lr_rotation"], "name": "rot"},
    ]
    optimizer = torch.optim.Adam(pgs, eps=1e-15)
    se = (gs.xyz.max(0).values - gs.xyz.min(0).values).max().item()
    gs.setup_densification()
    lr_i, lr_f = hp["lr_xyz"], hp["lr_xyz"] * hp["lr_decay_ratio"]
    total = hp["total_iters"]
    train_idx = list(range(len(cameras)))
    best_psnr, best_iter = -float("inf"), 0
    t0 = time.time()

    for it in range(1, total + 1):
        if it <= hp["warmup_iters"]:
            gs.xyz.requires_grad_(False); gs.scaling.requires_grad_(False); gs.rotation.requires_grad_(False)
        else:
            gs.xyz.requires_grad_(True); gs.scaling.requires_grad_(True); gs.rotation.requires_grad_(True)
        t = min(it/total, 1.0)
        cur = math.exp(math.log(lr_i)*(1-t)+math.log(max(lr_f,1e-10))*t)
        for pg in optimizer.param_groups:
            if pg["name"] == "xyz": pg["lr"] = cur
        ci = random.choice(train_idx)
        if ci not in targets: continue
        tgt = targets[ci].to(device)
        res = renderer.render(gs, cameras[ci], rh, rw)
        rend = res["image"].unsqueeze(0).clamp(0, 1)
        loss = hp["l1_weight"] * F.l1_loss(rend, tgt) + hp["ssim_weight"] * ssim_loss(rend, tgt)
        optimizer.zero_grad(); loss.backward()
        if hp["densify_from"] <= it <= hp["densify_until"]:
            gs.update_densification_stats()
            if it % hp["densify_every"] == 0:
                nb = gs.num_gaussians
                gs.densify_and_prune(grad_threshold=hp["grad_threshold"], min_opacity=0.005,
                    scene_extent=se, max_num_gaussians=hp["max_num_gaussians"])
                if gs.num_gaussians != nb:
                    pgs = [{"params": [gs.xyz], "lr": cur, "name": "xyz"},
                           {"params": [gs.features_dc], "lr": hp["lr_features"], "name": "dc"},
                           {"params": [gs.features_rest], "lr": hp["lr_features"]/20, "name": "rest"},
                           {"params": [gs.opacity], "lr": hp["lr_opacity"], "name": "opa"},
                           {"params": [gs.scaling], "lr": hp["lr_scaling"], "name": "scl"},
                           {"params": [gs.rotation], "lr": hp["lr_rotation"], "name": "rot"}]
                    optimizer = torch.optim.Adam(pgs, eps=1e-15); gs.setup_densification()
        optimizer.step()
        with torch.no_grad():
            cp = psnr_torch(rend, tgt).mean().item()
        if cp > best_psnr: best_psnr = cp; best_iter = it
        if it % 200 == 0:
            print(f"    [{it}/{total}] psnr={cp:.2f} best={best_psnr:.2f}@{best_iter} gs={gs.num_gaussians:,} t={time.time()-t0:.0f}s")

    print(f"  Done: best={best_psnr:.2f}@{best_iter}, gs={gs.num_gaussians:,}")
    return gs

@torch.no_grad()
def render_and_save(gs, cameras, scene, output_dir, device):
    """Render all test views and save."""
    renderer = GaussianRenderer(bg_color=torch.ones(3))
    out = Path(output_dir) / scene; out.mkdir(parents=True, exist_ok=True)
    for i, cam in enumerate(cameras):
        result = renderer.render(gs, cam, OUTPUT_H, OUTPUT_W)
        rgb = result["image"].clamp(0,1).cpu().permute(1,2,0).numpy()
        rgb_bgr = (rgb[:,:,::-1]*255).astype(np.uint8)
        name = cam.image_name
        cv2.imwrite(str(out/f"{name}.JPG"), rgb_bgr, [cv2.IMWRITE_JPEG_QUALITY, 100])
        depth = result["depth"][0].cpu().numpy()
        depth_u16 = (depth * DEPTH_SCALE).clip(0, 65535).astype(np.uint16)
        cv2.imwrite(str(out/f"{name}_depth.png"), depth_u16)
        if (i+1) % 20 == 0: print(f"    [{i+1}/{len(cameras)}]")
    print(f"  Saved {len(cameras)} views → {out}")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--track", type=int, required=True, choices=[1, 2])
    p.add_argument("--device", default="cuda:4")
    args = p.parse_args()

    out_dir = EXP_DIR / f"final_test_track{args.track}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Final Test Submission — Track {args.track}")
    print(f"{'='*60}")

    for scene in TEST_SCENES:
        print(f"\n--- {scene} ---")
        ply = f"test_data/track{args.track}/track{args.track}/{scene}/point_cloud/iteration_30000/point_cloud.ply"
        cam = f"test_data/track{args.track}/test_camera_poses/{scene}"
        cameras = load_cameras(cam)

        if args.track == 1:
            # T1: train with autoresearch-optimized HP
            gs = train_scene(scene, args.track, BEST_HP_T1, args.device)
        else:
            # T2: no training (autoresearch found it doesn't help)
            gs = GaussianModel(sh_degree=3); gs.load_ply(ply); gs = gs.to(args.device)
            print(f"  {scene}: {gs.num_gaussians:,} GS (no training — T2 optimal)")

        render_and_save(gs, cameras, scene, str(out_dir), args.device)
        del gs; torch.cuda.empty_cache(); gc.collect()

    # Package ZIP
    zip_path = str(out_dir) + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for sd in sorted(out_dir.iterdir()):
            if sd.is_dir():
                for f in sorted(sd.iterdir()):
                    zf.write(f, f"{sd.name}/{f.name}")
    size = Path(zip_path).stat().st_size / 1e6
    print(f"\nSubmission: {zip_path} ({size:.1f} MB)")

    # Validate
    zf = zipfile.ZipFile(zip_path)
    for scene in TEST_SCENES:
        imgs = [n for n in zf.namelist() if n.startswith(scene) and n.endswith(".JPG")]
        deps = [n for n in zf.namelist() if n.startswith(scene) and n.endswith("_depth.png")]
        print(f"  {scene}: {len(imgs)} images, {len(deps)} depths")

if __name__ == "__main__":
    main()
