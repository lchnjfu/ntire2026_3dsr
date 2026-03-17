"""
Camera intrinsics/extrinsics I/O for the NTIRE 2026 3D SR Challenge.

Supports reading camera parameters from:
  - NeRF-style transforms.json (Blender Synthetic, Instant-NGP format)
  - COLMAP sparse models (text: cameras.txt/images.txt, binary: cameras.bin/images.bin)
  - Custom JSON format used by the challenge validation/test sets

Each camera is represented as a CameraInfo dataclass.
"""

import json
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class CameraInfo:
    """Camera parameters for a single viewpoint."""
    uid: int                        # Unique identifier
    image_name: str                 # Associated image filename
    width: int                      # Image width in pixels
    height: int                     # Image height in pixels
    fx: float                       # Focal length x
    fy: float                       # Focal length y
    cx: float                       # Principal point x
    cy: float                       # Principal point y
    R: np.ndarray = field(repr=False)   # 3x3 rotation (world-to-camera)
    T: np.ndarray = field(repr=False)   # 3x1 translation (world-to-camera)

    @property
    def intrinsic_matrix(self) -> np.ndarray:
        """3x3 intrinsic matrix K."""
        return np.array([
            [self.fx, 0,       self.cx],
            [0,       self.fy, self.cy],
            [0,       0,       1.0    ],
        ], dtype=np.float64)

    @property
    def extrinsic_matrix(self) -> np.ndarray:
        """4x4 world-to-camera extrinsic matrix [R|T; 0 1]."""
        E = np.eye(4, dtype=np.float64)
        E[:3, :3] = self.R
        E[:3, 3] = self.T.flatten()
        return E

    @property
    def camera_center(self) -> np.ndarray:
        """Camera center in world coordinates: C = -R^T @ T."""
        return -self.R.T @ self.T.flatten()

    @property
    def projection_matrix(self) -> np.ndarray:
        """3x4 projection matrix P = K @ [R|T]."""
        return self.intrinsic_matrix @ self.extrinsic_matrix[:3, :]


# ============================================================
# NeRF-style transforms.json
# ============================================================

def load_nerf_transforms(json_path: str) -> List[CameraInfo]:
    """Load cameras from a NeRF-style transforms.json.

    Expected keys: camera_angle_x (or fl_x/fl_y), frames[].transform_matrix, w, h.
    """
    path = Path(json_path)
    with open(path) as f:
        meta = json.load(f)

    cameras = []
    w = meta.get("w", 800)
    h = meta.get("h", 800)

    # Focal length
    if "fl_x" in meta:
        fx, fy = meta["fl_x"], meta.get("fl_y", meta["fl_x"])
    elif "camera_angle_x" in meta:
        fx = 0.5 * w / math.tan(0.5 * meta["camera_angle_x"])
        if "camera_angle_y" in meta:
            fy = 0.5 * h / math.tan(0.5 * meta["camera_angle_y"])
        else:
            fy = fx
    else:
        raise ValueError("Cannot determine focal length from transforms.json")

    cx = meta.get("cx", w / 2.0)
    cy = meta.get("cy", h / 2.0)

    for idx, frame in enumerate(meta["frames"]):
        # transform_matrix is camera-to-world (c2w)
        c2w = np.array(frame["transform_matrix"], dtype=np.float64)
        if c2w.shape[0] == 3:
            c2w = np.vstack([c2w, [0, 0, 0, 1]])

        # Convert c2w to w2c
        w2c = np.linalg.inv(c2w)
        R = w2c[:3, :3]
        T = w2c[:3, 3]

        image_name = frame.get("file_path", f"frame_{idx:04d}")
        image_name = Path(image_name).stem

        # Per-frame overrides
        frame_w = frame.get("w", w)
        frame_h = frame.get("h", h)
        frame_fx = frame.get("fl_x", fx)
        frame_fy = frame.get("fl_y", fy)
        frame_cx = frame.get("cx", cx)
        frame_cy = frame.get("cy", cy)

        cameras.append(CameraInfo(
            uid=idx,
            image_name=image_name,
            width=int(frame_w),
            height=int(frame_h),
            fx=frame_fx,
            fy=frame_fy,
            cx=frame_cx,
            cy=frame_cy,
            R=R,
            T=T,
        ))

    return cameras


# ============================================================
# COLMAP format (text)
# ============================================================

def load_colmap_cameras(cameras_txt: str) -> Dict[int, dict]:
    """Parse COLMAP cameras.txt into a dict keyed by camera_id."""
    cameras = {}
    with open(cameras_txt) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            cam_id = int(parts[0])
            model = parts[1]
            w, h = int(parts[2]), int(parts[3])
            params = list(map(float, parts[4:]))
            cameras[cam_id] = {
                "model": model, "width": w, "height": h, "params": params
            }
    return cameras


def load_colmap_images(images_txt: str,
                       colmap_cameras: Dict[int, dict]) -> List[CameraInfo]:
    """Parse COLMAP images.txt and combine with camera intrinsics."""
    cameras = []
    with open(images_txt) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    # images.txt has pairs of lines: metadata + 2D points
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        image_id = int(parts[0])
        qw, qx, qy, qz = map(float, parts[1:5])
        tx, ty, tz = map(float, parts[5:8])
        cam_id = int(parts[8])
        image_name = parts[9]

        # Quaternion to rotation matrix (COLMAP convention: w2c)
        R = _quat_to_rotmat(qw, qx, qy, qz)
        T = np.array([tx, ty, tz], dtype=np.float64)

        cam_info = colmap_cameras[cam_id]
        w, h = cam_info["width"], cam_info["height"]
        params = cam_info["params"]
        model = cam_info["model"]

        if model == "SIMPLE_PINHOLE":
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        elif model in ("PINHOLE", "OPENCV"):
            fx, fy = params[0], params[1]
            cx, cy = params[2], params[3]
        elif model == "SIMPLE_RADIAL":
            fx = fy = params[0]
            cx, cy = params[1], params[2]
        else:
            fx = fy = params[0]
            cx, cy = w / 2.0, h / 2.0

        cameras.append(CameraInfo(
            uid=image_id,
            image_name=Path(image_name).stem,
            width=w, height=h,
            fx=fx, fy=fy, cx=cx, cy=cy,
            R=R, T=T,
        ))

    return cameras


def _quat_to_rotmat(qw, qx, qy, qz) -> np.ndarray:
    """Convert quaternion (w, x, y, z) to a 3x3 rotation matrix."""
    R = np.array([
        [1 - 2*(qy**2 + qz**2),  2*(qx*qy - qz*qw),    2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw),      1 - 2*(qx**2 + qz**2), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw),      2*(qy*qz + qx*qw),     1 - 2*(qx**2 + qy**2)],
    ], dtype=np.float64)
    return R


# ============================================================
# COLMAP binary format
# ============================================================

# Camera model IDs used in COLMAP binary files
_COLMAP_MODEL_IDS = {
    0: ("SIMPLE_PINHOLE", 3),   # f, cx, cy
    1: ("PINHOLE", 4),          # fx, fy, cx, cy
    2: ("SIMPLE_RADIAL", 4),    # f, cx, cy, k
    3: ("RADIAL", 5),           # f, cx, cy, k1, k2
    4: ("OPENCV", 8),           # fx, fy, cx, cy, k1, k2, p1, p2
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}


def load_colmap_cameras_bin(bin_path: str) -> Dict[int, dict]:
    """Parse COLMAP cameras.bin into a dict keyed by camera_id."""
    cameras = {}
    with open(bin_path, "rb") as f:
        num_cameras = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_cameras):
            cam_id = struct.unpack("<I", f.read(4))[0]
            model_id = struct.unpack("<i", f.read(4))[0]
            w = struct.unpack("<Q", f.read(8))[0]
            h = struct.unpack("<Q", f.read(8))[0]

            model_name, num_params = _COLMAP_MODEL_IDS.get(
                model_id, ("UNKNOWN", 0)
            )
            params = list(struct.unpack(f"<{num_params}d",
                                        f.read(8 * num_params)))
            cameras[cam_id] = {
                "model": model_name, "width": w, "height": h, "params": params
            }
    return cameras


def load_colmap_images_bin(bin_path: str,
                           colmap_cameras: Dict[int, dict]) -> List[CameraInfo]:
    """Parse COLMAP images.bin and combine with camera intrinsics."""
    cameras = []
    with open(bin_path, "rb") as f:
        num_images = struct.unpack("<Q", f.read(8))[0]
        for _ in range(num_images):
            image_id = struct.unpack("<I", f.read(4))[0]
            qw, qx, qy, qz = struct.unpack("<4d", f.read(32))
            tx, ty, tz = struct.unpack("<3d", f.read(24))
            cam_id = struct.unpack("<I", f.read(4))[0]

            # Read image name (null-terminated string)
            name_chars = []
            while True:
                ch = f.read(1)
                if ch == b"\x00":
                    break
                name_chars.append(ch.decode("ascii"))
            image_name = "".join(name_chars)

            # Read 2D points (skip them)
            num_points2d = struct.unpack("<Q", f.read(8))[0]
            # Each point2d: x(double), y(double), point3d_id(int64)
            f.read(num_points2d * 24)

            # Build CameraInfo
            R = _quat_to_rotmat(qw, qx, qy, qz)
            T = np.array([tx, ty, tz], dtype=np.float64)

            cam_info = colmap_cameras[cam_id]
            w, h = cam_info["width"], cam_info["height"]
            params = cam_info["params"]
            model = cam_info["model"]

            if model == "SIMPLE_PINHOLE":
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            elif model in ("PINHOLE", "OPENCV"):
                fx, fy = params[0], params[1]
                cx, cy = params[2], params[3]
            elif model in ("SIMPLE_RADIAL", "SIMPLE_RADIAL_FISHEYE"):
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            elif model in ("RADIAL", "RADIAL_FISHEYE"):
                fx = fy = params[0]
                cx, cy = params[1], params[2]
            else:
                fx = fy = params[0] if params else 500.0
                cx, cy = w / 2.0, h / 2.0

            cameras.append(CameraInfo(
                uid=image_id,
                image_name=Path(image_name).stem,
                width=int(w), height=int(h),
                fx=fx, fy=fy, cx=cx, cy=cy,
                R=R, T=T,
            ))

    return cameras


# ============================================================
# Generic JSON (challenge-style)
# ============================================================

def load_cameras_json(json_path: str) -> List[CameraInfo]:
    """Load cameras from a generic JSON file.

    Expected format (list of dicts):
    [
        {
            "img_name": "000.png",
            "width": 1920, "height": 1080,
            "fx": 1000, "fy": 1000, "cx": 960, "cy": 540,
            "R": [[...], [...], [...]],   // 3x3 world-to-camera rotation
            "T": [tx, ty, tz]             // 3x1 world-to-camera translation
            // OR: "transform_matrix": [[...]*4]  (4x4 camera-to-world)
        }, ...
    ]
    """
    with open(json_path) as f:
        data = json.load(f)

    if isinstance(data, dict) and "frames" in data:
        return load_nerf_transforms(json_path)

    cameras = []
    for idx, entry in enumerate(data):
        w = entry.get("width", entry.get("w", 800))
        h = entry.get("height", entry.get("h", 800))
        fx = entry.get("fx", entry.get("fl_x", 500))
        fy = entry.get("fy", entry.get("fl_y", fx))
        cx = entry.get("cx", w / 2.0)
        cy = entry.get("cy", h / 2.0)
        name = entry.get("img_name", entry.get("image_name", f"{idx:04d}"))

        if "R" in entry and "T" in entry:
            R = np.array(entry["R"], dtype=np.float64)
            T = np.array(entry["T"], dtype=np.float64).flatten()
        elif "transform_matrix" in entry:
            c2w = np.array(entry["transform_matrix"], dtype=np.float64)
            if c2w.shape[0] == 3:
                c2w = np.vstack([c2w, [0, 0, 0, 1]])
            w2c = np.linalg.inv(c2w)
            R = w2c[:3, :3]
            T = w2c[:3, 3]
        else:
            raise ValueError(f"Camera {idx}: no R/T or transform_matrix found.")

        cameras.append(CameraInfo(
            uid=idx, image_name=str(Path(name).stem),
            width=int(w), height=int(h),
            fx=fx, fy=fy, cx=cx, cy=cy,
            R=R, T=T,
        ))

    return cameras


# ============================================================
# Auto-detect format
# ============================================================

def load_cameras(path: str) -> List[CameraInfo]:
    """Auto-detect and load cameras from the given path.

    Supports:
        - transforms.json (NeRF format)
        - cameras.json (generic JSON list)
        - COLMAP directory with cameras.txt/images.txt (text)
        - COLMAP directory with cameras.bin/images.bin (binary)
    """
    p = Path(path)

    if p.is_file() and p.suffix == ".json":
        with open(p) as f:
            data = json.load(f)
        if isinstance(data, dict) and "frames" in data:
            return load_nerf_transforms(str(p))
        return load_cameras_json(str(p))

    if p.is_dir():
        # Check for NeRF transforms
        transforms = p / "transforms.json"
        if transforms.exists():
            return load_nerf_transforms(str(transforms))

        # Check for COLMAP binary (preferred — matches validation data)
        cameras_bin = p / "cameras.bin"
        images_bin = p / "images.bin"
        if cameras_bin.exists() and images_bin.exists():
            col_cams = load_colmap_cameras_bin(str(cameras_bin))
            return load_colmap_images_bin(str(images_bin), col_cams)

        # Check for COLMAP text
        cameras_txt = p / "cameras.txt"
        images_txt = p / "images.txt"
        if cameras_txt.exists() and images_txt.exists():
            col_cams = load_colmap_cameras(str(cameras_txt))
            return load_colmap_images(str(images_txt), col_cams)

        # Check for generic JSON
        cam_json = p / "cameras.json"
        if cam_json.exists():
            return load_cameras_json(str(cam_json))

        # Recurse into sparse/0 if present (common COLMAP layout)
        sparse_dir = p / "sparse" / "0"
        if sparse_dir.is_dir():
            return load_cameras(str(sparse_dir))

    raise FileNotFoundError(
        f"Cannot find camera data at {path}. "
        f"Expected transforms.json, cameras.json, or COLMAP text/binary files."
    )


def save_cameras_json(cameras: List[CameraInfo], json_path: str):
    """Save cameras to a JSON file."""
    data = []
    for cam in cameras:
        data.append({
            "img_name": cam.image_name,
            "width": cam.width,
            "height": cam.height,
            "fx": cam.fx, "fy": cam.fy,
            "cx": cam.cx, "cy": cam.cy,
            "R": cam.R.tolist(),
            "T": cam.T.tolist(),
        })
    with open(json_path, "w") as f:
        json.dump(data, f, indent=2)
