import importlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path("third_party/lite-mono").resolve()
ROOT = Path("weights/lite_mono")


def _import_repo():
    """Lite-Mono and Monodepth2 both ship modules called `networks` and `layers`,
    so import Lite-Mono's in isolation and restore the others afterwards."""

    def clashing():
        return [k for k in sys.modules if k.split(".")[0] in ("networks", "layers")]

    saved = {k: sys.modules.pop(k) for k in clashing()}
    sys.path.insert(0, str(REPO))
    try:
        return importlib.import_module("networks"), importlib.import_module("layers")
    finally:
        sys.path.remove(str(REPO))
        for k in clashing():
            del sys.modules[k]
        sys.modules.update(saved)


class LiteMono(torch.nn.Module):
    """Lite-Mono (640x192). Trained on monocular video, so depth has no metric
    scale: it is matched to the ground truth median (standard KITTI protocol).
    During an attack the clean-image scale must be reused."""

    needs_alignment = True
    scale = 1.0

    def __init__(self, device="cpu"):
        super().__init__()
        networks, layers = _import_repo()
        self.disp_to_depth = layers.disp_to_depth

        found = sorted(ROOT.rglob("encoder.pth"))
        if not found:
            raise FileNotFoundError("weights missing: run  bash scripts/download_lite_mono.sh")
        folder = found[0].parent

        state = torch.load(folder / "encoder.pth", map_location="cpu", weights_only=True)
        self.size = (state["height"], state["width"])
        self.encoder = networks.LiteMono(model="lite-mono", height=self.size[0], width=self.size[1])
        self.decoder = networks.DepthDecoder(self.encoder.num_ch_enc, scales=range(3))
        decoder_state = torch.load(folder / "depth.pth", map_location="cpu", weights_only=True)
        for module, weights in ((self.encoder, state), (self.decoder, decoder_state)):
            own = module.state_dict()
            used = {k: v for k, v in weights.items() if k in own}
            # the official code skips extra keys; missing ones must not pass silently
            assert len(used) == len(own), f"missing weights: {sorted(set(own) - set(used))[:5]}"
            module.load_state_dict(used)

        self.requires_grad_(False)
        self.eval().to(device)
        self.device = device

    def forward(self, x):
        """x: (B, 3, H, W) in [0, 1]. Returns (B, 1, H, W). Differentiable."""
        inp = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        disp = self.decoder(self.encoder(inp))[("disp", 0)]
        disp = F.interpolate(disp, size=x.shape[-2:], mode="bilinear", align_corners=False)
        _, depth = self.disp_to_depth(disp, 0.1, 100.0)
        return depth * self.scale

    def to_tensor(self, image):
        x = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 255.0
        return x.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, image):
        return self(self.to_tensor(image))[0, 0].cpu().numpy()

    def align(self, image, gt, max_depth=80.0):
        self.scale = 1.0
        pred = self.predict(image)
        mask = (gt > 1e-3) & (gt < max_depth)
        self.scale = float(np.median(gt[mask]) / np.median(pred[mask]))
