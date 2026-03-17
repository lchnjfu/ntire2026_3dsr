# Direct Gaussian Refinement for 3D Content Super-Resolution

## NTIRE 2026 3D Content Super-Resolution Challenge

**Team**: wuming
**Leader**: Chenghua Li, Nanjing Forestry University (liuchenghua@njfu.edu.cn)

---

## Method Overview

We propose a direct 3D Gaussian Splatting (3DGS) parameter refinement method that optimizes Gaussian attributes using HAT super-resolution pseudo ground-truth as supervision. The method achieves strong performance through a carefully designed training strategy:

1. **LR-Resolution Training**: Train at native LR resolution instead of upscaled resolution, which prevents overfitting to SR artifacts
2. **High SSIM Loss Weight**: Use `L = L1 + 3.0 × D-SSIM` to encourage structural consistency over pixel-level matching
3. **Conservative Optimization**: Low position learning rate (5e-5), short training (1000 iters), and standard 3DGS densification

### Pipeline

```
Input: LR-degraded 3DGS PLY + Camera Poses
  ↓
Step 1: Precompute HAT SR pseudo-GT targets (cached)
  ↓
Step 2: Direct Gaussian parameter optimization
  - Render at LR resolution
  - Loss = L1 + 3.0 × D-SSIM (vs SR pseudo-GT)
  - Adam optimizer, 1000 iterations
  - Standard 3DGS densification & pruning
  ↓
Step 3: Render refined PLY at 1368×912 → RGB + Depth
```

### Track-Specific Strategy

- **Track 1 (Bicubic)**: Train with optimized hyperparameters (ssim=3.0, lr_xyz=5e-5, iters=1000)
- **Track 2 (Realistic)**: No training — original PLY is optimal for T2 (training degrades quality due to unreliable pseudo-GT under complex degradation)

---

## Requirements

```bash
pip install torch torchvision gsplat plyfile basicsr lpips opencv-python numpy
```

- Python 3.10+
- PyTorch 2.1+
- CUDA 12.1+
- gsplat (3DGS rasterizer)
- basicsr (for HAT SR model)

---

## File Structure

```
codes/
├── README.md                  # This file
├── train.py                   # Training script for Gaussian refinement
├── inference.py               # Inference: train + render test submission
├── models/
│   ├── gaussian_splatting.py  # GaussianModel + GaussianRenderer (gsplat)
│   └── sr_module.py           # HAT SR model loader (for pseudo-GT generation)
├── utils/
│   ├── camera.py              # Camera I/O (COLMAP binary/text, NeRF JSON)
│   └── metrics.py             # PSNR, EPE, SSIM, LPIPS evaluation
└── configs/
    └── best_hp_*.json         # Optimal hyperparameters per scene
```

---

## Training

### Step 1: Precompute SR Targets (one-time)

Render all views from LR PLY and apply HAT 4× SR to generate pseudo-GT:

```bash
python prepare.py --precompute --scene EastResearchAreas --track 1 --device cuda:0
```

### Step 2: Train Gaussian Refinement

```bash
python train.py \
    --scene EastResearchAreas --track 1 \
    --device cuda:0 --test
```

Key hyperparameters (Track 1):
- `ssim_weight`: 3.0
- `lr_xyz`: 5e-5
- `total_iters`: 1000
- `train_scale`: 1 (render at LR resolution)
- `warmup_iters`: 100

---

## Inference (Generate Test Submission)

```bash
# Track 1: Trains with optimized HP, then renders all test views
python inference.py --track 1 --device cuda:0

# Track 2: Uses original PLY directly (no training)
python inference.py --track 2 --device cuda:0
```

Output: `final_test_track{1,2}.zip` containing:
- `EastResearchAreas/DJI_xxx.JPG` (92 images, 1368×912, JPEG quality=100)
- `EastResearchAreas/DJI_xxx_depth.png` (92 depth maps, uint16, depth×256)
- `NorthAreas/DJI_xxx.JPG` (89 images)
- `NorthAreas/DJI_xxx_depth.png` (89 depth maps)

---

## Optimal Hyperparameters

### Track 1
```json
{
    "total_iters": 1000,
    "warmup_iters": 100,
    "lr_xyz": 5e-5,
    "lr_features": 1e-3,
    "ssim_weight": 3.0,
    "l1_weight": 1.0,
    "train_scale": 1,
    "densify_from": 200,
    "densify_until": 900,
    "densify_every": 150,
    "grad_threshold": 0.0002,
    "max_num_gaussians": 5000000
}
```

### Track 2
No training — original PLY renders directly produce optimal results.

---

## Code Repository

https://github.com/lchnjfu/ntire2026_3dsr

## Pretrained Models

Download from Google Drive: https://drive.google.com/drive/folders/1WIKTBbJPt46W1ZtXV91MYDORUKGNbK8L?usp=sharing

Contains refined PLY files for Track 1 and original PLY files for Track 2.
