from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path("data/kitti/depth_selection/val_selection_cropped")


def list_samples(root=ROOT):
    """Return (image_path, ground_truth_path) pairs."""
    pairs = []
    for img in sorted((root / "image").glob("*.png")):
        gt = img.name.replace("_sync_image_", "_sync_groundtruth_depth_")
        pairs.append((img, root / "groundtruth_depth" / gt))
    return pairs


def load_depth(path):
    """Depth in metres; 0 means no LiDAR measurement."""
    return np.array(Image.open(path), dtype=np.float32) / 256.0
