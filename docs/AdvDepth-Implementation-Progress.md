# AdvDepth: progress report (implementation phase, step 1)

**Date:** 31 December 2026  
**Branch:** `develop` (verified at commit `82d2028`)

## 1. Task from the research lead

First milestone: download KITTI, show depth maps from Monodepth2, DepthHints, Depth Anything and at least three more models, add the metrics *Mean Depth Estimation Error* and *Affected Region Ratio*, and send the results.

Later: an attack framework with a novel initial patch and a novel total loss (printability, size, invisibility, and a strong depth-difference term).

## 2. What is done

- Project structure (`configs/`, `src/advdepth/`, `scripts/`, `third_party/`, `data/`, `weights/`, `results/`).
- KITTI `depth_selection/val_selection_cropped`: 1000 image and ground truth pairs (1216x352), none missing or broken. Ground truth is sparse LiDAR (17.1% of pixels on average).
- Six depth model wrappers with one interface (`forward` is differentiable, `predict` returns a NumPy depth map).
- Evaluation script `scripts/run_depth.py` (AbsRel, RMSE, sample figures, `metrics.json`).
- Sanity check: every model gives a finite, non-zero gradient with respect to the input image and fits in 4 GB.

## 3. Models and results

100 images spread evenly over the 1000, ground truth range up to 80 m, GTX 1650. Lower is better.

| `--model` | What it is | Output | AbsRel | RMSE (m) | Peak GPU memory, forward + backward (GB) |
|---|---|---|---|---|---|
| `monodepth2` | Self-supervised, ResNet18, mono+stereo, 640x192 | metric (x5.4) | 0.084 | 3.99 | 0.21 |
| `depth_hints` | Monodepth2 design, ResNet50, stereo with depth hints | metric (x5.4) | 0.082 | 3.70 | 0.45 |
| `depth_anything` | Depth Anything V2 Small, metric outdoor (trained on Virtual KITTI) | metric | 0.133 | 5.33 | 1.72 |
| `glpn` | Transformer encoder, fine-tuned on KITTI | metric | 0.055 | 2.60 | 2.71 |
| `dpt` | DPT-Hybrid (MiDaS) | relative\* | 0.111 | 4.90 | 1.46 |
| `lite_mono` | Lightweight CNN-Transformer, monocular training, 640x192 | relative\*\* | 0.082 | 3.84 | 0.21 |

\* Scale and shift are fitted to the ground truth of each image (in inverse depth).  
\*\* Scaled by the ground truth median of each image.  
`dpt` and `lite_mono` use ground truth for alignment, so their numbers are not strictly comparable with the other four. Mark them in any table we send.

Each number in this table comes from 100 images. The final report should use all 1000.

## 4. Environment

Tested in WSL with Python 3.10.12 and an NVIDIA GTX 1650 (4 GB).

| Package | Version |
|---|---|
| torch | 2.5.1+cu121 |
| torchvision | 0.20.1+cu121 |
| transformers | 4.49.0 |
| timm | 1.0.32 |
| numpy | 2.2.6 |
| pillow | 12.3.0 |
| matplotlib | 3.10.9 |

## 5. Setup on a new machine

```bash
git clone https://github.com/Farinaz-Saeedi/AdvDepth.git
cd AdvDepth
git switch develop
git submodule update --init

python -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt

bash scripts/download_kitti.sh     # about 2 GB
bash scripts/download_depth_hints.sh
bash scripts/download_lite_mono.sh

PYTHONPATH=src python scripts/run_depth.py --model monodepth2 --num 100
```

Monodepth2 and the three Hugging Face models (`depth_anything`, `glpn`, `dpt`) download their weights on first run.

## 6. Things to know

- **GLPN:** the library default `max_depth` is 10 m. The wrapper sets it to 80 m (AbsRel went from 0.874 to 0.055).
- **ZoeDepth was dropped:** AbsRel was 0.857 and the KITTI checkpoint's config lists an indoor (10 m) setup. The larger NYU+KITTI checkpoint is likely too heavy for 4 GB during the attack.
- **Depth range:** some raw outputs go far beyond 80 m (Monodepth2 and DepthHints reach about 300 m). Clip clean and attacked depth the same way before computing any metric.
- **Alignment during an attack:** for `dpt` and `lite_mono`, call `align()` on the clean image and reuse the same values for the patched image. Without it their output is not in metres.
- **ManyDepth** was postponed because it needs previous frames from KITTI raw.

## 7. Next steps

1. Run all six models on all 1000 images.
2. Build the comparison table (CSV/Markdown) and a figure with the same images across all models.
3. Define the two attack metrics, following the papers we reviewed. Proposed starting point:
   - Mean Depth Estimation Error: mean of |D_adv - D_clean| inside the target region.
   - Affected Region Ratio: share of target-region pixels whose depth changes by more than a threshold.
4. Add a random patch as a baseline for these metrics.
5. Send the report to the research lead.

**Open questions**
- How do we define the target region? This KITTI subset has no object masks, so we need a segmentation model or a fixed region.
- Which threshold do we use for the Affected Region Ratio?
- Does the lead agree with a random patch baseline at this stage?
