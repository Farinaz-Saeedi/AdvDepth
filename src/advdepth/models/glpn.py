from advdepth.models.hf_base import HFDepth


class GLPN(HFDepth):
    """GLPN fine-tuned on KITTI."""

    model_id = "vinvino02/glpn-kitti"

    def __init__(self, device="cpu"):
        super().__init__(device)
        # output is sigmoid * max_depth; the library default (10 m) is for
        # indoor scenes, while the KITTI model was trained with 80 m
        self.model.config.max_depth = 80