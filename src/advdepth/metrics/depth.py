import numpy as np


def depth_errors(pred, gt, min_depth=1e-3, max_depth=80.0):
    """AbsRel and RMSE on the pixels that have ground truth."""
    mask = (gt > min_depth) & (gt < max_depth)
    pred = np.clip(pred[mask], min_depth, max_depth)
    gt = gt[mask]
    abs_rel = np.mean(np.abs(pred - gt) / gt)
    rmse = np.sqrt(np.mean((pred - gt) ** 2))
    return float(abs_rel), float(rmse)
