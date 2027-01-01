"""Run every depth model on the same KITTI images.

Outputs in results/comparison/:
  table.csv, table.md   metrics per model
  depth_maps.png        qualitative comparison
"""
import argparse
import gc
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from advdepth.datasets.kitti import list_samples, load_depth
from advdepth.metrics.depth import depth_errors
from run_depth import build_model

NAMES = {
    "monodepth2": "Monodepth2",
    "depth_hints": "DepthHints",
    "depth_anything": "Depth Anything V2",
    "glpn": "GLPN",
    "dpt": "DPT-Hybrid*",
    "lite_mono": "Lite-Mono*",
}
OUT = Path("results/comparison")


def delta1(pred, gt, max_depth=80.0):
    """Share of pixels within 25% of the ground truth (higher is better)."""
    mask = (gt > 1e-3) & (gt < max_depth)
    pred = np.clip(pred[mask], 1e-3, max_depth)
    ratio = np.maximum(pred / gt[mask], gt[mask] / pred)
    return float((ratio < 1.25).mean())


def evaluate(name, samples, shown, device):
    model = build_model(name, device)
    rows, maps = [], {}
    for i, (img_path, gt_path) in enumerate(samples):
        image = Image.open(img_path).convert("RGB")
        gt = load_depth(gt_path)
        if getattr(model, "needs_alignment", False):
            model.align(image, gt)
        depth = model.predict(image)
        rows.append((*depth_errors(depth, gt), delta1(depth, gt)))
        if i in shown:
            maps[str(i)] = np.clip(depth, 1e-3, 80.0)
        if (i + 1) % 100 == 0:
            print(f"  {name}: {i + 1}/{len(samples)}", flush=True)
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    abs_rel, rmse, d1 = np.mean(rows, axis=0)
    return {"abs_rel": float(abs_rel), "rmse": float(rmse), "delta1": float(d1)}, maps


def save_table(results, num):
    csv = ["model,abs_rel,rmse_m,delta1,images"]
    md = ["| Model | AbsRel ↓ | RMSE (m) ↓ | δ<1.25 ↑ |", "|---|---|---|---|"]
    for name, m in results.items():
        csv.append(f"{name},{m['abs_rel']:.4f},{m['rmse']:.3f},{m['delta1']:.4f},{num}")
        md.append(f"| {NAMES[name]} | {m['abs_rel']:.3f} | {m['rmse']:.2f} | {m['delta1']:.3f} |")
    md.append(f"\n{num} KITTI images, depth up to 80 m. "
              "\\* aligned to the ground truth of each image.")
    (OUT / "table.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    (OUT / "table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


def save_figure(samples, shown, all_maps):
    names = list(all_maps)
    fig, axes = plt.subplots(len(names) + 1, len(shown), squeeze=False,
                             figsize=(6 * len(shown), 1.85 * (len(names) + 1)))
    for col, i in enumerate(shown):
        img_path, gt_path = samples[i]
        gt = load_depth(gt_path)
        # one colour scale per image for all models, so they can be compared
        vmax = np.percentile(1.0 / gt[gt > 0], 98)
        axes[0, col].imshow(Image.open(img_path))
        for row, name in enumerate(names, start=1):
            axes[row, col].imshow(1.0 / all_maps[name][str(i)], cmap="magma",
                                  vmin=1.0 / 80.0, vmax=vmax)
    for row, label in enumerate(["Input"] + [NAMES[n] for n in names]):
        axes[row, 0].set_ylabel(label, fontsize=11)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    plt.tight_layout(pad=0.3)
    plt.savefig(OUT / "depth_maps.png", dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=1000)
    parser.add_argument("--models", nargs="+", choices=NAMES, default=list(NAMES))
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    everything = list_samples()
    picked = np.linspace(0, len(everything) - 1, min(args.num, len(everything))).astype(int)
    samples = [everything[i] for i in picked]
    shown = [int(len(samples) * f) for f in (0.1, 0.5, 0.8)]
    OUT.mkdir(parents=True, exist_ok=True)

    results, all_maps = {}, {}
    for name in args.models:
        # finished models are cached, so an interrupted run can simply be restarted
        stats = OUT / f"{name}_{len(samples)}.json"
        arrays = OUT / f"{name}_{len(samples)}.npz"
        if stats.exists() and arrays.exists():
            print(f"{name}: using saved result")
            results[name] = json.loads(stats.read_text())
            all_maps[name] = dict(np.load(arrays))
        else:
            print(f"{name}: running on {len(samples)} images ({device})", flush=True)
            results[name], all_maps[name] = evaluate(name, samples, shown, device)
            np.savez_compressed(arrays, **all_maps[name])
            stats.write_text(json.dumps(results[name]))

    save_table(results, len(samples))
    save_figure(samples, shown, all_maps)
    print(f"saved in {OUT}/")


if __name__ == "__main__":
    main()
