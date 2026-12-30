from advdepth.models.hf_base import HFDepth


class DepthAnythingV2(HFDepth):
    """Metric outdoor model (trained on Virtual KITTI), small ViT."""

    model_id = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"
