import numpy as np
import torch

from advdepth.models.hf_base import HFDepth


class DPT(HFDepth):
    """DPT-Hybrid (MiDaS). It predicts relative inverse depth, not metres.

    A scale and shift are fitted on the ground truth of the clean image.
    During an attack the same two numbers must be reused for the patched image.
    """

    model_id = "Intel/dpt-hybrid-midas"
    needs_alignment = True
    scale, shift = 1.0, 0.0

    def align(self, image, gt, max_depth=80.0):
        with torch.no_grad():
            raw = super().forward(self.to_tensor(image))[0, 0].cpu().numpy()
        mask = (gt > 1e-3) & (gt < max_depth)
        self.scale, self.shift = np.polyfit(raw[mask], 1.0 / gt[mask], 1).tolist()

    def forward(self, x):
        inverse = self.scale * super().forward(x) + self.shift
        return 1.0 / inverse.clamp(min=1.0 / 80.0)
