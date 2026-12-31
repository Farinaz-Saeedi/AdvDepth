from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

root = Path("data/kitti/depth_selection/val_selection_cropped")
images = sorted((root / "image").glob("*.png"))

print("images:", len(images))

if not images:
    raise RuntimeError("No KITTI images found.")

img_path = images[0]
gt_name = img_path.name.replace(
    "_sync_image_", "_sync_groundtruth_depth_"
)

gt_path = root / "groundtruth_depth" / gt_name

if not gt_path.exists():
    raise FileNotFoundError(f"Ground truth not found: {gt_path}")

depth = np.array(Image.open(gt_path)) / 256.0
valid = depth > 0

print("size:", depth.shape)
print("valid pixels: %.1f%%" % (100 * valid.mean()))
print("depth range (m):", depth[valid].min(), depth[valid].max())

fig, ax = plt.subplots(2, 1, figsize=(12, 7))

ax[0].imshow(Image.open(img_path))
ax[1].imshow(np.ma.masked_where(~valid, depth), cmap="magma_r")

for a in ax:
    a.axis("off")

plt.tight_layout()
plt.savefig("results/kitti_check.png", dpi=150)
print("Saved: results/kitti_check.png")
