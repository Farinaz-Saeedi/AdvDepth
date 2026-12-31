import argparse
import importlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from advdepth.datasets.kitti import list_samples, load_depth
from advdepth.metrics.depth import depth_errors

# imported only when selected, so one missing model does not break the others
MODELS = {
    "monodepth2": ("monodepth2", "Monodepth2"),
    "depth_hints": ("depth_hints", "DepthHints"),
    "depth_anything": ("depth_anything", "DepthAnythingV2"),
    "glpn": ("glpn", "GLPN"),
    "dpt": ("dpt", "DPT"),
    "lite_mono": ("lite_mono", "LiteMono"),
}


def build_model(name, device):
    module, cls = MODELS[name]
    return getattr(importlib.import_module(f"advdepth.models.{module}"), cls)(device=device)


def save_figure(image, depth, path):
    disp = 1.0 / depth  # bright = near, as in the papers
    fig, ax = plt.subplots(2, 1, figsize=(12, 7))
    ax[0].imshow(image)
    ax[1].imshow(disp, cmap="magma", vmax=np.percentile(disp, 95))
    for a in ax:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--num", type=int, default=100, help="number of images")
    parser.add_argument("--save", type=int, default=5, help="number of figures to save")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(args.model, device)
    out = Path("results") / args.model
    out.mkdir(parents=True, exist_ok=True)

    samples = list_samples()
    # spread the images over the whole set instead of taking one sequence
    picked = np.linspace(0, len(samples) - 1, min(args.num, len(samples))).astype(int)
    errors = []
    for i, idx in enumerate(picked):
        img_path, gt_path = samples[idx]
        image = Image.open(img_path)
        gt = load_depth(gt_path)
        if getattr(model, "needs_alignment", False):
            model.align(image, gt)
        depth = model.predict(image)
        errors.append(depth_errors(depth, gt))
        if i % max(1, len(picked) // args.save) == 0:
            save_figure(image, depth, out / img_path.name)

    abs_rel, rmse = np.mean(errors, axis=0)
    metrics = {"model": args.model, "images": len(errors), "abs_rel": float(abs_rel), "rmse": float(rmse)}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"model: {args.model}  device: {device}  images: {len(errors)}")
    print(f"AbsRel: {abs_rel:.3f}  RMSE: {rmse:.2f} m")


if __name__ == "__main__":
    main()
