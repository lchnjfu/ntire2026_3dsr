"""
Evaluation metrics for the NTIRE 2026 3D Content Super-Resolution Challenge.

Official metric: Score = PSNR - 0.1 * EPE

- PSNR: Peak Signal-to-Noise Ratio (higher is better).
- EPE: End-Point Error for depth maps (lower is better).
"""

import numpy as np
import torch


def compute_psnr(pred: np.ndarray, target: np.ndarray,
                 crop_border: int = 0, max_val: float = 1.0) -> float:
    """Compute PSNR between prediction and ground truth.

    Args:
        pred: Predicted image, (H, W, C) or (H, W), float in [0, max_val].
        target: Ground truth image, same shape and range.
        crop_border: Crop border pixels before computing.
        max_val: Maximum pixel value (1.0 for float, 255 for uint8).

    Returns:
        PSNR in dB.
    """
    if pred.dtype == np.uint8:
        pred = pred.astype(np.float64)
        target = target.astype(np.float64)
        max_val = 255.0

    if crop_border > 0:
        pred = pred[crop_border:-crop_border, crop_border:-crop_border]
        target = target[crop_border:-crop_border, crop_border:-crop_border]

    mse = np.mean((pred - target) ** 2)
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(max_val ** 2 / mse)


def compute_epe(pred_depth: np.ndarray, target_depth: np.ndarray,
                valid_mask: np.ndarray = None) -> float:
    """Compute End-Point Error (mean absolute error) for depth maps.

    Args:
        pred_depth: Predicted depth map, (H, W).
        target_depth: Ground truth depth map, (H, W).
        valid_mask: Optional boolean mask. Only valid pixels are evaluated.

    Returns:
        Mean EPE.
    """
    diff = np.abs(pred_depth.astype(np.float64) - target_depth.astype(np.float64))
    if valid_mask is not None:
        diff = diff[valid_mask]
    return float(np.mean(diff))


def compute_challenge_score(psnr: float, epe: float) -> float:
    """Compute the official challenge ranking score.

    Score = PSNR - 0.1 * EPE
    """
    return psnr - 10.0 * epe


# ============================================================
# Torch versions (for use during training)
# ============================================================

def psnr_torch(pred: torch.Tensor, target: torch.Tensor,
               max_val: float = 1.0) -> torch.Tensor:
    """Compute PSNR for torch tensors. (B, C, H, W) in [0, max_val]."""
    mse = torch.mean((pred - target) ** 2, dim=[1, 2, 3])
    return 10.0 * torch.log10(max_val ** 2 / (mse + 1e-10))


def epe_torch(pred_depth: torch.Tensor,
              target_depth: torch.Tensor) -> torch.Tensor:
    """Compute EPE for torch tensors. (B, 1, H, W) or (B, H, W)."""
    return torch.mean(torch.abs(pred_depth - target_depth))


# ============================================================
# Directory-level evaluation (for compare/evaluate commands)
# ============================================================

def compute_ssim(
    pred: np.ndarray, target: np.ndarray,
    window_size: int = 11, C1: float = 0.01**2, C2: float = 0.03**2,
) -> float:
    """Compute SSIM between two images.

    Args:
        pred: Predicted image (H, W, C) in [0, 1]
        target: Ground truth image (H, W, C) in [0, 1]
        window_size: Size of the Gaussian window
        C1, C2: SSIM constants

    Returns:
        Mean SSIM value
    """
    from scipy.ndimage import uniform_filter

    if pred.dtype == np.uint8:
        pred = pred.astype(np.float64) / 255.0
        target = target.astype(np.float64) / 255.0

    # Compute per channel and average
    ssim_vals = []
    for c in range(pred.shape[2] if pred.ndim == 3 else 1):
        if pred.ndim == 3:
            p, t = pred[:, :, c], target[:, :, c]
        else:
            p, t = pred, target

        mu1 = uniform_filter(p, size=window_size, mode='reflect')
        mu2 = uniform_filter(t, size=window_size, mode='reflect')

        mu1_sq = mu1 ** 2
        mu2_sq = mu2 ** 2
        mu1_mu2 = mu1 * mu2

        sigma1_sq = uniform_filter(p**2, size=window_size, mode='reflect') - mu1_sq
        sigma2_sq = uniform_filter(t**2, size=window_size, mode='reflect') - mu2_sq
        sigma12 = uniform_filter(p * t, size=window_size, mode='reflect') - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
        )
        ssim_vals.append(ssim_map.mean())

    return float(np.mean(ssim_vals))


def compute_lpips(pred: np.ndarray, target: np.ndarray, device: str = "cuda") -> float:
    """Compute LPIPS between two images.

    Args:
        pred: Predicted image (H, W, C) in [0, 1] or [0, 255]
        target: Ground truth image

    Returns:
        LPIPS value (lower is better)
    """
    try:
        import lpips
    except ImportError:
        print("[warn] lpips not installed, returning 0")
        return 0.0

    # Normalize to [0, 1] if needed
    if pred.dtype == np.uint8:
        pred = pred.astype(np.float32) / 255.0
        target = target.astype(np.float32) / 255.0

    # Convert to torch and normalize to [-1, 1]
    pred_t = torch.from_numpy(pred).permute(2, 0, 1).unsqueeze(0).float() * 2 - 1
    target_t = torch.from_numpy(target).permute(2, 0, 1).unsqueeze(0).float() * 2 - 1

    pred_t = pred_t.to(device)
    target_t = target_t.to(device)

    lpips_model = lpips.LPIPS(net="alex").to(device)
    lpips_model.eval()

    with torch.no_grad():
        val = lpips_model(pred_t, target_t).item()

    return val


def compute_metrics(
    pred_dir: str,
    gt_dir: str,
    depth_pred_dir: str = None,
    depth_gt_dir: str = None,
    device: str = "cuda",
) -> dict:
    """Compute all metrics for a directory of predictions.

    Args:
        pred_dir: Directory with predicted images (PNG)
        gt_dir: Directory with ground truth images
        depth_pred_dir: Optional directory with predicted depth
        depth_gt_dir: Optional directory with ground truth depth

    Returns:
        Dict with psnr, ssim, lpips, epe, score
    """
    import os
    import cv2
    from pathlib import Path

    pred_dir = Path(pred_dir)
    gt_dir = Path(gt_dir)

    # Get image files
    pred_files = sorted(pred_dir.glob("*.png"))
    if not pred_files:
        pred_files = sorted(pred_dir.glob("*.jpg"))

    psnr_vals = []
    ssim_vals = []
    lpips_vals = []
    epe_vals = []

    for pred_file in pred_files:
        gt_file = gt_dir / pred_file.name

        if not gt_file.exists():
            print(f"[warn] GT not found for {pred_file.name}")
            continue

        # Load images
        pred = cv2.imread(str(pred_file))
        pred = cv2.cvtColor(pred, cv2.COLOR_BGR2RGB)

        gt = cv2.imread(str(gt_file))
        gt = cv2.cvtColor(gt, cv2.COLOR_BGR2RGB)

        # Resize if needed
        if pred.shape != gt.shape:
            pred = cv2.resize(pred, (gt.shape[1], gt.shape[0]))

        # Normalize to float
        pred_f = pred.astype(np.float64) / 255.0
        gt_f = gt.astype(np.float64) / 255.0

        # PSNR
        psnr = compute_psnr(pred_f, gt_f, max_val=1.0)
        psnr_vals.append(psnr)

        # SSIM
        ssim = compute_ssim(pred_f, gt_f)
        ssim_vals.append(ssim)

        # LPIPS (less frequent to save compute)
        if len(lpips_vals) < 10 or len(pred_files) < 20:
            lp = compute_lpips(pred_f.astype(np.float32), gt_f.astype(np.float32), device)
            lpips_vals.append(lp)

    # Depth evaluation
    if depth_pred_dir and depth_gt_dir:
        depth_pred_dir = Path(depth_pred_dir)
        depth_gt_dir = Path(depth_gt_dir)

        for pred_file in pred_files:
            depth_pred_file = depth_pred_dir / pred_file.name
            depth_gt_file = depth_gt_dir / pred_file.name

            if not depth_pred_file.exists() or not depth_gt_file.exists():
                continue

            # Load depth (16-bit PNG)
            depth_pred = cv2.imread(str(depth_pred_file), cv2.IMREAD_UNCHANGED)
            depth_gt = cv2.imread(str(depth_gt_file), cv2.IMREAD_UNCHANGED)

            if depth_pred is None or depth_gt is None:
                continue

            # Convert to float
            depth_pred = depth_pred.astype(np.float64) / 1000.0  # mm to m
            depth_gt = depth_gt.astype(np.float64) / 1000.0

            # Valid mask (non-zero)
            valid = (depth_gt > 0) & (depth_pred > 0)

            if valid.sum() > 0:
                epe = compute_epe(depth_pred, depth_gt, valid)
                epe_vals.append(epe)

    # Aggregate
    mean_psnr = float(np.mean(psnr_vals)) if psnr_vals else 0.0
    mean_ssim = float(np.mean(ssim_vals)) if ssim_vals else 0.0
    mean_lpips = float(np.mean(lpips_vals)) if lpips_vals else 0.0
    mean_epe = float(np.mean(epe_vals)) if epe_vals else 0.0

    score = compute_challenge_score(mean_psnr, mean_epe)

    return {
        "psnr": mean_psnr,
        "ssim": mean_ssim,
        "lpips": mean_lpips,
        "epe": mean_epe,
        "score": score,
        "num_images": len(psnr_vals),
    }


# ============================================================
# Render quality metrics (no ground-truth needed)
# ============================================================

def compute_quality_metrics(image_rgb: np.ndarray) -> dict:
    """Compute quality metrics for a single rendered RGB image.

    These metrics characterize rendering quality without requiring
    ground-truth images (sharpness, edge density, entropy, etc.).

    Args:
        image_rgb: RGB uint8 image, shape (H, W, 3).

    Returns:
        Dict with sharpness, edge_density, brightness, contrast,
        color_std, coverage, entropy, resolution.
    """
    import cv2

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    edges = cv2.Canny(gray, 50, 150)
    edge_density = edges.sum() / (h * w * 255)
    brightness = gray.mean()
    contrast = gray.std()
    r, g, b = image_rgb[:, :, 0], image_rgb[:, :, 1], image_rgb[:, :, 2]
    color_std = np.mean([r.std(), g.std(), b.std()])
    non_black = np.any(image_rgb > 10, axis=2)
    coverage = non_black.sum() / (h * w)
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    hist = hist / hist.sum()
    hist = hist[hist > 0]
    entropy = -np.sum(hist * np.log2(hist))
    return {
        "sharpness": laplacian_var,
        "edge_density": edge_density,
        "brightness": brightness,
        "contrast": contrast,
        "color_std": color_std,
        "coverage": coverage,
        "entropy": entropy,
        "resolution": f"{w}x{h}",
    }
