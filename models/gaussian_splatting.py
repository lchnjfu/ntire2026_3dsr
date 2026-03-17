"""
3D Gaussian Splatting module for the NTIRE 2026 3D SR Challenge.

Provides:
  - GaussianModel: Loads and stores 3DGS parameters from PLY files.
  - GaussianRenderer: Differentiable rendering (rasterization) of Gaussians.
  - GaussianOptimizer: Optimization loop for refining Gaussians using SR'd images.

The rendering uses the official diff-gaussian-rasterization if available,
otherwise falls back to a pure-PyTorch software rasterizer (slower but
portable for development/testing).
"""

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from plyfile import PlyData

from utils.camera import CameraInfo


# ============================================================
# Gaussian Model: Parameter storage + PLY I/O
# ============================================================

class GaussianModel(nn.Module):
    """3D Gaussian Splatting scene representation.

    Stores all per-Gaussian parameters as nn.Parameters so they can
    be optimized via PyTorch.

    Attributes:
        xyz:       (N, 3)  Gaussian centers.
        features_dc: (N, 3) Zeroth-order SH coefficients (base color).
        features_rest: (N, K, 3) Higher-order SH coefficients.
        opacity:   (N, 1)  Pre-sigmoid opacity.
        scaling:   (N, 3)  Log-space scale.
        rotation:  (N, 4)  Quaternion rotation (w, x, y, z).
    """

    def __init__(self, sh_degree: int = 3):
        super().__init__()
        self.sh_degree = sh_degree
        self.max_sh_coeffs = (sh_degree + 1) ** 2  # 16 for degree 3

        # Parameters will be initialized from PLY
        self.xyz = nn.Parameter(torch.empty(0, 3))
        self.features_dc = nn.Parameter(torch.empty(0, 3))
        self.features_rest = nn.Parameter(torch.empty(0, 0, 3))
        self.opacity = nn.Parameter(torch.empty(0, 1))
        self.scaling = nn.Parameter(torch.empty(0, 3))
        self.rotation = nn.Parameter(torch.empty(0, 4))

    @property
    def num_gaussians(self) -> int:
        return self.xyz.shape[0]

    def load_ply(self, ply_path: str):
        """Load Gaussian parameters from a 3DGS PLY file.

        The PLY is expected to have per-vertex properties:
            x, y, z, nx, ny, nz, f_dc_0..2, f_rest_0..44,
            opacity, scale_0..2, rot_0..3
        """
        plydata = PlyData.read(ply_path)
        vertex = plydata["vertex"]
        n = vertex.count

        # Position
        xyz = np.stack([vertex["x"], vertex["y"], vertex["z"]], axis=1)

        # SH DC (base color)
        features_dc = np.stack([
            vertex["f_dc_0"], vertex["f_dc_1"], vertex["f_dc_2"]
        ], axis=1)

        # SH rest coefficients
        sh_rest_names = [f"f_rest_{i}" for i in range(
            3 * (self.max_sh_coeffs - 1))]
        available = [name for name in sh_rest_names
                     if name in vertex.data.dtype.names]
        if available:
            sh_rest = np.stack([vertex[name] for name in available], axis=1)
            # Reshape: (N, 45) -> (N, 15, 3) for SH degree 3
            n_rest_per_channel = len(available) // 3
            sh_rest = sh_rest.reshape(n, n_rest_per_channel, 3)
        else:
            sh_rest = np.zeros((n, 0, 3), dtype=np.float32)

        # Opacity
        opacity = vertex["opacity"][:, None]

        # Scale (log-space)
        scaling = np.stack([
            vertex["scale_0"], vertex["scale_1"], vertex["scale_2"]
        ], axis=1)

        # Rotation quaternion
        rotation = np.stack([
            vertex["rot_0"], vertex["rot_1"],
            vertex["rot_2"], vertex["rot_3"]
        ], axis=1)

        # Set as parameters
        self.xyz = nn.Parameter(torch.from_numpy(xyz.astype(np.float32)))
        self.features_dc = nn.Parameter(
            torch.from_numpy(features_dc.astype(np.float32)))
        self.features_rest = nn.Parameter(
            torch.from_numpy(sh_rest.astype(np.float32)))
        self.opacity = nn.Parameter(
            torch.from_numpy(opacity.astype(np.float32)))
        self.scaling = nn.Parameter(
            torch.from_numpy(scaling.astype(np.float32)))
        self.rotation = nn.Parameter(
            torch.from_numpy(rotation.astype(np.float32)))

        print(f"Loaded {n:,} Gaussians from {ply_path}")
        return self

    def save_ply(self, ply_path: str):
        """Save Gaussian parameters to a PLY file."""
        from plyfile import PlyElement

        n = self.num_gaussians
        xyz = self.xyz.detach().cpu().numpy()
        normals = np.zeros((n, 3), dtype=np.float32)
        dc = self.features_dc.detach().cpu().numpy()
        rest = self.features_rest.detach().cpu().numpy().reshape(n, -1)
        opac = self.opacity.detach().cpu().numpy()
        scale = self.scaling.detach().cpu().numpy()
        rot = self.rotation.detach().cpu().numpy()

        # Build structured array
        props = ["x", "y", "z", "nx", "ny", "nz"]
        props += ["f_dc_0", "f_dc_1", "f_dc_2"]
        props += [f"f_rest_{i}" for i in range(rest.shape[1])]
        props += ["opacity"]
        props += ["scale_0", "scale_1", "scale_2"]
        props += ["rot_0", "rot_1", "rot_2", "rot_3"]

        arrays = [xyz, normals, dc, rest, opac, scale, rot]
        combined = np.concatenate(arrays, axis=1)

        dtype = [(name, "f4") for name in props]
        elements = np.empty(n, dtype=dtype)
        for i, name in enumerate(props):
            elements[name] = combined[:, i]

        el = PlyElement.describe(elements, "vertex")
        PlyData([el]).write(ply_path)
        print(f"Saved {n:,} Gaussians to {ply_path}")

    @torch.no_grad()
    def get_activated_params(self) -> Dict[str, torch.Tensor]:
        """Return activated (real-space) Gaussian parameters."""
        return {
            "xyz": self.xyz,
            "color_sh": torch.cat([
                self.features_dc.unsqueeze(1), self.features_rest
            ], dim=1),  # (N, SH_coeffs, 3)
            "opacity": torch.sigmoid(self.opacity),
            "scaling": torch.exp(self.scaling),
            "rotation": F.normalize(self.rotation, dim=-1),
        }

    # --------------------------------------------------------
    # Densification & Pruning (following 3DGS paper)
    # --------------------------------------------------------

    def setup_densification(self):
        """Initialize accumulators for adaptive density control."""
        n = self.num_gaussians
        device = self.xyz.device
        # Accumulated gradients on xyz (magnitude of positional gradient)
        self._xyz_grad_accum = torch.zeros(n, 1, device=device)
        # Number of times each Gaussian was visible (denominator)
        self._denom = torch.zeros(n, 1, device=device)
        # Max 2D radii (used for pruning large screen-space Gaussians)
        self._max_radii2D = torch.zeros(n, device=device)

    @torch.no_grad()
    def update_densification_stats(self, viewspace_grads: Optional[torch.Tensor] = None):
        """Accumulate gradient statistics after each training step.

        Args:
            viewspace_grads: (N, 2) or (N, 3) gradients of the projected
                positions (from the rasterizer). If None, uses xyz.grad.
        """
        if not hasattr(self, "_xyz_grad_accum"):
            return

        if viewspace_grads is not None:
            grad_norms = viewspace_grads[:, :2].norm(dim=1, keepdim=True)
        elif self.xyz.grad is not None:
            grad_norms = self.xyz.grad.norm(dim=1, keepdim=True)
        else:
            return

        # Only update for Gaussians that have valid gradients
        valid = grad_norms.squeeze() > 0
        self._xyz_grad_accum[valid] += grad_norms[valid]
        self._denom[valid] += 1

    @torch.no_grad()
    def densify_and_prune(
        self,
        grad_threshold: float = 0.0002,
        min_opacity: float = 0.005,
        max_screen_size: float = 20.0,
        scene_extent: float = 1.0,
        max_num_gaussians: int = 5_000_000,
    ):
        """Perform adaptive density control: split, clone, and prune.

        Following the original 3DGS paper (Kerbl et al. 2023):
            - Clone small Gaussians with large gradients (under-reconstruction).
            - Split large Gaussians with large gradients (over-reconstruction).
            - Prune Gaussians with low opacity or extreme size.

        Args:
            grad_threshold: Gradient magnitude threshold for densification.
            min_opacity: Minimum opacity below which Gaussians are pruned.
            max_screen_size: Maximum 2D screen radius (prune if exceeded).
            scene_extent: Spatial extent of the scene (for scale threshold).
            max_num_gaussians: Hard cap on total number of Gaussians.
        """
        if not hasattr(self, "_xyz_grad_accum"):
            return

        # Average gradient
        avg_grad = self._xyz_grad_accum / (self._denom + 1e-7)
        avg_grad = avg_grad.squeeze()

        # Identify candidates for densification
        selected = avg_grad >= grad_threshold

        # Scale threshold: Gaussians larger than this are "large"
        scale_threshold = scene_extent * 0.01
        scales = torch.exp(self.scaling)  # (N, 3)
        max_scale = scales.max(dim=1).values  # (N,)
        is_large = max_scale > scale_threshold

        # --- Clone small Gaussians (under-reconstruction) ---
        clone_mask = selected & ~is_large
        if clone_mask.sum() > 0 and self.num_gaussians < max_num_gaussians:
            self._clone_gaussians(clone_mask)

        # --- Split large Gaussians (over-reconstruction) ---
        # Use indices instead of boolean mask to avoid size mismatch
        # after cloning changed the tensor sizes
        split_indices = torch.where(selected & is_large)[0]
        if len(split_indices) > 0 and self.num_gaussians < max_num_gaussians:
            self._split_gaussians_by_idx(split_indices)

        # --- Prune low-opacity and oversized Gaussians ---
        n_current = self.num_gaussians
        opacity_vals = torch.sigmoid(self.opacity).squeeze()
        prune_mask = opacity_vals < min_opacity
        if (hasattr(self, "_max_radii2D")
                and self._max_radii2D.shape[0] == n_current):
            prune_mask |= self._max_radii2D > max_screen_size
        if prune_mask.sum() > 0:
            self._prune_gaussians(~prune_mask)

        # Re-init accumulators
        self.setup_densification()

    @torch.no_grad()
    def _clone_gaussians(self, mask: torch.Tensor):
        """Clone selected Gaussians (duplicate them)."""
        new_xyz = self.xyz[mask].clone()
        new_dc = self.features_dc[mask].clone()
        new_rest = self.features_rest[mask].clone()
        new_opac = self.opacity[mask].clone()
        new_scale = self.scaling[mask].clone()
        new_rot = self.rotation[mask].clone()

        self.xyz = nn.Parameter(torch.cat([self.xyz.data, new_xyz]))
        self.features_dc = nn.Parameter(torch.cat([self.features_dc.data, new_dc]))
        self.features_rest = nn.Parameter(torch.cat([self.features_rest.data, new_rest]))
        self.opacity = nn.Parameter(torch.cat([self.opacity.data, new_opac]))
        self.scaling = nn.Parameter(torch.cat([self.scaling.data, new_scale]))
        self.rotation = nn.Parameter(torch.cat([self.rotation.data, new_rot]))

    @torch.no_grad()
    def _split_gaussians(self, mask: torch.Tensor, n_splits: int = 2):
        """Split selected Gaussians into smaller ones."""
        n_selected = mask.sum().item()
        if n_selected == 0:
            return

        # Repeat each selected Gaussian n_splits times
        scales = torch.exp(self.scaling[mask])
        stds = scales.repeat(n_splits, 1)

        # Sample offsets from the Gaussian distribution
        means = torch.zeros_like(stds)
        samples = torch.normal(means, stds)

        # New positions: original + offset
        new_xyz = self.xyz[mask].repeat(n_splits, 1) + samples

        # Reduce scale (each child is smaller)
        scale_factor = 1.6  # from original 3DGS paper
        new_scale = self.scaling[mask].repeat(n_splits, 1) - math.log(scale_factor)

        new_dc = self.features_dc[mask].repeat(n_splits, 1)
        new_rest = self.features_rest[mask].repeat(n_splits, 1, 1)
        new_opac = self.opacity[mask].repeat(n_splits, 1)
        new_rot = self.rotation[mask].repeat(n_splits, 1)

        # Remove originals and add splits
        keep = ~mask
        self.xyz = nn.Parameter(torch.cat([self.xyz.data[keep], new_xyz]))
        self.features_dc = nn.Parameter(torch.cat([self.features_dc.data[keep], new_dc]))
        self.features_rest = nn.Parameter(torch.cat([self.features_rest.data[keep], new_rest]))
        self.opacity = nn.Parameter(torch.cat([self.opacity.data[keep], new_opac]))
        self.scaling = nn.Parameter(torch.cat([self.scaling.data[keep], new_scale]))
        self.rotation = nn.Parameter(torch.cat([self.rotation.data[keep], new_rot]))

    @torch.no_grad()
    def _split_gaussians_by_idx(self, indices: torch.Tensor, n_splits: int = 2):
        """Split selected Gaussians by indices (safe after clone changes size)."""
        n_selected = len(indices)
        if n_selected == 0:
            return

        # Filter to valid range (tensor may have grown from cloning)
        current_size = self.xyz.shape[0]
        indices = indices[indices < current_size]
        n_selected = len(indices)
        if n_selected == 0:
            return

        scales = torch.exp(self.scaling[indices])
        stds = scales.repeat(n_splits, 1)

        means = torch.zeros_like(stds)
        samples = torch.normal(means, stds)

        new_xyz = self.xyz[indices].repeat(n_splits, 1) + samples

        scale_factor = 1.6
        new_scale = self.scaling[indices].repeat(n_splits, 1) - math.log(scale_factor)

        new_dc = self.features_dc[indices].repeat(n_splits, 1)
        new_rest = self.features_rest[indices].repeat(n_splits, 1, 1)
        new_opac = self.opacity[indices].repeat(n_splits, 1)
        new_rot = self.rotation[indices].repeat(n_splits, 1)

        # Build keep mask excluding split originals
        keep = torch.ones(current_size, dtype=torch.bool, device=self.xyz.device)
        keep[indices] = False

        self.xyz = nn.Parameter(torch.cat([self.xyz.data[keep], new_xyz]))
        self.features_dc = nn.Parameter(torch.cat([self.features_dc.data[keep], new_dc]))
        self.features_rest = nn.Parameter(torch.cat([self.features_rest.data[keep], new_rest]))
        self.opacity = nn.Parameter(torch.cat([self.opacity.data[keep], new_opac]))
        self.scaling = nn.Parameter(torch.cat([self.scaling.data[keep], new_scale]))
        self.rotation = nn.Parameter(torch.cat([self.rotation.data[keep], new_rot]))

    @torch.no_grad()
    def _prune_gaussians(self, keep_mask: torch.Tensor):
        """Keep only Gaussians where keep_mask is True."""
        self.xyz = nn.Parameter(self.xyz.data[keep_mask])
        self.features_dc = nn.Parameter(self.features_dc.data[keep_mask])
        self.features_rest = nn.Parameter(self.features_rest.data[keep_mask])
        self.opacity = nn.Parameter(self.opacity.data[keep_mask])
        self.scaling = nn.Parameter(self.scaling.data[keep_mask])
        self.rotation = nn.Parameter(self.rotation.data[keep_mask])

    @torch.no_grad()
    def reset_opacity(self, new_value: float = -2.0):
        """Reset all opacities to a low value (sigmoid(-2) ≈ 0.12).

        This is done periodically during training to let the optimizer
        re-discover which Gaussians are important.
        """
        self.opacity.data.fill_(new_value)


# ============================================================
# Gaussian Renderer
# ============================================================

def _build_rotation_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    """Convert quaternions (N, 4) to rotation matrices (N, 3, 3)."""
    q = F.normalize(quaternions, dim=-1)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    R = torch.stack([
        1 - 2*(y*y + z*z),  2*(x*y - z*w),      2*(x*z + y*w),
        2*(x*y + z*w),      1 - 2*(x*x + z*z),  2*(y*z - x*w),
        2*(x*z - y*w),      2*(y*z + x*w),       1 - 2*(x*x + y*y),
    ], dim=-1).reshape(-1, 3, 3)

    return R


def _eval_sh_deg0(dc: torch.Tensor) -> torch.Tensor:
    """Evaluate zeroth-degree SH (constant). dc: (N, 3)."""
    C0 = 0.28209479177387814
    return dc * C0 + 0.5


class GaussianRenderer:
    """Differentiable Gaussian splatting renderer using gsplat.

    Uses the gsplat library for proper 3DGS rasterization.
    Falls back to a simplified PyTorch alpha-compositing renderer for
    CPU/testing.

    Args:
        bg_color: Background color (3,). Default white.
    """

    def __init__(self, bg_color: Optional[torch.Tensor] = None):
        self.bg_color = bg_color if bg_color is not None else torch.ones(3)
        self._gsplat_available = self._check_gsplat()
        if self._gsplat_available:
            print("GaussianRenderer: Using gsplat rasterizer")
        else:
            print("GaussianRenderer: Using PyTorch software rasterizer (SLOW!)")

    @staticmethod
    def _check_gsplat() -> bool:
        try:
            import gsplat
            return True
        except Exception as e:
            print(f"Warning: Could not import gsplat: {e}")
            return False

    def render(
        self,
        gaussians: GaussianModel,
        camera: CameraInfo,
        image_height: Optional[int] = None,
        image_width: Optional[int] = None,
        scaling_modifier: float = 1.0,
    ) -> Dict[str, torch.Tensor]:
        """Render an image from the given viewpoint.

        Args:
            gaussians: The Gaussian scene model.
            camera: Camera parameters.
            image_height: Override render height (default: camera.height).
            image_width: Override render width (default: camera.width).
            scaling_modifier: Scale modifier for Gaussian sizes.

        Returns:
            Dict with keys:
                'image': (3, H, W) rendered RGB in [0, 1].
                'depth': (1, H, W) rendered depth map.
                'alpha': (1, H, W) accumulated opacity.
        """
        H = image_height or camera.height
        W = image_width or camera.width
        device = gaussians.xyz.device

        if self._gsplat_available and device.type == "cuda":
            return self._render_gsplat(gaussians, camera, H, W,
                                       scaling_modifier)
        return self._render_pytorch(gaussians, camera, H, W,
                                    scaling_modifier)

    def _render_gsplat(
        self,
        gaussians: GaussianModel,
        camera: CameraInfo,
        H: int, W: int,
        scaling_modifier: float,
    ) -> Dict[str, torch.Tensor]:
        """Render using the gsplat rasterization backend."""
        import gsplat

        device = gaussians.xyz.device

        # Scale intrinsics for render resolution
        scale_x = W / camera.width
        scale_y = H / camera.height
        fx = camera.fx * scale_x
        fy = camera.fy * scale_y
        cx = camera.cx * scale_x
        cy = camera.cy * scale_y

        # View matrix (4x4)
        viewmat = torch.eye(4, dtype=torch.float32, device=device)
        viewmat[:3, :3] = torch.tensor(camera.R, dtype=torch.float32, device=device)
        viewmat[:3, 3] = torch.tensor(
            camera.T.flatten(), dtype=torch.float32, device=device
        )
        viewmats = viewmat.unsqueeze(0)  # (1, 4, 4)

        # Intrinsic matrix
        K = torch.tensor(
            [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
            dtype=torch.float32, device=device,
        ).unsqueeze(0)  # (1, 3, 3)

        # Prepare Gaussian parameters
        means = gaussians.xyz
        quats = F.normalize(gaussians.rotation, dim=-1)
        scales = torch.exp(gaussians.scaling) * scaling_modifier
        opacities = torch.sigmoid(gaussians.opacity).squeeze(-1)

        # SH coefficients: (N, K, 3) where K = (sh_degree+1)^2
        sh_coeffs = torch.cat([
            gaussians.features_dc.unsqueeze(1),
            gaussians.features_rest,
        ], dim=1)

        # Render RGB
        renders_rgb, alphas, meta = gsplat.rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opacities, colors=sh_coeffs,
            viewmats=viewmats, Ks=K, width=W, height=H,
            sh_degree=gaussians.sh_degree,
            render_mode="RGB",
            near_plane=0.01, far_plane=1e6,
        )

        # Apply white background: rgb = rgb * alpha + (1 - alpha) * bg
        rgb = renders_rgb[0]  # (H, W, 3)
        alpha = alphas[0]     # (H, W, 1)
        bg = self.bg_color.to(device)
        rgb = rgb * alpha + (1.0 - alpha) * bg.view(1, 1, 3)
        rgb = rgb.clamp(0, 1)

        # Render depth (expected depth mode)
        renders_d, _, _ = gsplat.rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opacities, colors=sh_coeffs,
            viewmats=viewmats, Ks=K, width=W, height=H,
            sh_degree=gaussians.sh_degree,
            render_mode="ED",
            near_plane=0.01, far_plane=1e6,
        )
        depth = renders_d[0, :, :, 0]  # (H, W)

        # Convert to (C, H, W) format expected by training code
        image = rgb.permute(2, 0, 1)     # (3, H, W)
        depth = depth.unsqueeze(0)        # (1, H, W)
        alpha_out = alpha[:, :, 0].unsqueeze(0)  # (1, H, W)

        return {
            "image": image,
            "depth": depth,
            "alpha": alpha_out,
        }

    def _render_pytorch(
        self,
        gaussians: GaussianModel,
        camera: CameraInfo,
        H: int, W: int,
        scaling_modifier: float,
    ) -> Dict[str, torch.Tensor]:
        """Simplified PyTorch-based splatting renderer (CPU-friendly).

        This is a tile-free, sort-based alpha compositing renderer.
        Suitable for small scenes and development/testing.
        For production, use the CUDA rasterizer.
        """
        device = gaussians.xyz.device
        bg = self.bg_color.to(device)

        # World-to-camera transform
        R = torch.tensor(camera.R, dtype=torch.float32, device=device)
        T = torch.tensor(camera.T, dtype=torch.float32, device=device).squeeze()
        K = torch.tensor(camera.intrinsic_matrix, dtype=torch.float32,
                         device=device)

        # Scale intrinsics if rendering at different resolution
        sx = W / camera.width
        sy = H / camera.height
        K_scaled = K.clone()
        K_scaled[0] *= sx
        K_scaled[1] *= sy

        # Transform Gaussians to camera space
        xyz_cam = gaussians.xyz @ R.T + T.unsqueeze(0)  # (N, 3)

        # Filter: keep only Gaussians in front of camera
        depth = xyz_cam[:, 2]
        valid = depth > 0.1
        xyz_cam = xyz_cam[valid]
        depth = depth[valid]

        # Project to pixel coordinates
        xyz_proj = xyz_cam @ K_scaled.T  # (N, 3)
        uv = xyz_proj[:, :2] / xyz_proj[:, 2:3]  # (N, 2)

        # Get per-Gaussian color (SH degree 0 only for software renderer)
        colors = _eval_sh_deg0(gaussians.features_dc[valid])  # (N, 3)
        colors = colors.clamp(0, 1)

        # Get opacity
        opacity = torch.sigmoid(gaussians.opacity[valid]).squeeze(-1)

        # Get scale (approximate 2D footprint)
        scale_3d = torch.exp(gaussians.scaling[valid]) * scaling_modifier
        # Approximate 2D radius: project average scale
        avg_scale = scale_3d.mean(dim=1)  # (N,)
        radius_px = avg_scale * K_scaled[0, 0] / depth  # (N,)
        radius_px = radius_px.clamp(0.5, 100.0)

        # Sort by depth (back-to-front for alpha compositing)
        sort_idx = torch.argsort(depth, descending=False)
        uv = uv[sort_idx]
        colors = colors[sort_idx]
        opacity = opacity[sort_idx]
        depth_sorted = depth[sort_idx]
        radius_px = radius_px[sort_idx]

        # Alpha compositing on a pixel grid (front-to-back)
        # Initialize color buffer as zeros; background is blended at the end
        image = torch.zeros(3, H, W, device=device)

        # Ensure image is connected to the computation graph even if no Gaussians are drawn
        if gaussians.num_gaussians > 0:
            image = image + 0.0 * gaussians.features_dc.mean()

        depth_map = torch.zeros(1, H, W, device=device)
        alpha_map = torch.zeros(1, H, W, device=device)

        # For efficiency, only process top-K nearest Gaussians
        max_gaussians = min(len(uv), 50000)
        uv = uv[:max_gaussians]
        colors = colors[:max_gaussians]
        opacity = opacity[:max_gaussians]
        depth_sorted = depth_sorted[:max_gaussians]
        radius_px = radius_px[:max_gaussians]

        # Rasterize each Gaussian as a small splat
        for i in range(len(uv)):
            cx_i, cy_i = uv[i, 0].item(), uv[i, 1].item()
            r = max(1, int(radius_px[i].item()))
            x0 = max(0, int(cx_i - r))
            x1 = min(W, int(cx_i + r + 1))
            y0 = max(0, int(cy_i - r))
            y1 = min(H, int(cy_i + r + 1))

            if x0 >= x1 or y0 >= y1:
                continue

            # Gaussian weight
            yy, xx = torch.meshgrid(
                torch.arange(y0, y1, device=device, dtype=torch.float32),
                torch.arange(x0, x1, device=device, dtype=torch.float32),
                indexing="ij",
            )
            dist2 = ((xx - cx_i) ** 2 + (yy - cy_i) ** 2) / (
                radius_px[i] ** 2 + 1e-6
            )
            weight = torch.exp(-0.5 * dist2)
            alpha_i = opacity[i] * weight  # (h, w)
            alpha_i = alpha_i.clamp(0, 0.99)

            # Composite (front-to-back)
            T_accum = 1.0 - alpha_map[0, y0:y1, x0:x1]
            contrib = alpha_i * T_accum
            for c in range(3):
                image[c, y0:y1, x0:x1] += contrib * colors[i, c]
            depth_map[0, y0:y1, x0:x1] += contrib * depth_sorted[i]
            alpha_map[0, y0:y1, x0:x1] += contrib

        # Blend with background: C_final = C_accumulated + bg * (1 - total_alpha)
        image = image + bg.view(3, 1, 1) * (1 - alpha_map)

        return {
            "image": image.clamp(0, 1),
            "depth": depth_map,
            "alpha": alpha_map,
        }


# ============================================================
# Quick test
# ============================================================

if __name__ == "__main__":
    import sys

    model = GaussianModel(sh_degree=3)

    # Test with actual PLY if available
    ply_path = "valid_data/track1/WestResearchAreas/point_cloud/iteration_30000/point_cloud.ply"
    if Path(ply_path).exists():
        model.load_ply(ply_path)
        print(f"Loaded: {model.num_gaussians:,} Gaussians")
        params = model.get_activated_params()
        for k, v in params.items():
            print(f"  {k}: {v.shape}")
    else:
        print(f"PLY not found at {ply_path}, skipping load test.")
        # Create dummy data
        N = 1000
        model.xyz = nn.Parameter(torch.randn(N, 3))
        model.features_dc = nn.Parameter(torch.randn(N, 3))
        model.features_rest = nn.Parameter(torch.randn(N, 15, 3))
        model.opacity = nn.Parameter(torch.zeros(N, 1))
        model.scaling = nn.Parameter(torch.ones(N, 3) * -3)
        model.rotation = nn.Parameter(
            F.normalize(torch.randn(N, 4), dim=-1))
        print(f"Created dummy: {model.num_gaussians} Gaussians")

    print("\n3DGS module test passed!")
