import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path("third_party/monodepth2").resolve()
sys.path.append(str(REPO))

import networks  # noqa: E402  (from monodepth2)
from layers import disp_to_depth  # noqa: E402
from utils import download_model_if_doesnt_exist  # noqa: E402

STEREO_SCALE = 5.4  # turns stereo-trained Monodepth2 output into metres


class Monodepth2(torch.nn.Module):
    num_layers = 18  # ResNet depth of the encoder

    def __init__(self, device="cpu"):
        super().__init__()
        folder = self.weights_folder()

        state = torch.load(folder / "encoder.pth", map_location="cpu", weights_only=True)
        self.size = (state["height"], state["width"])
        self.encoder = networks.ResnetEncoder(self.num_layers, False)
        self.encoder.load_state_dict({k: v for k, v in state.items() if k in self.encoder.state_dict()})

        self.decoder = networks.DepthDecoder(self.encoder.num_ch_enc, scales=range(4))
        self.decoder.load_state_dict(torch.load(folder / "depth.pth", map_location="cpu", weights_only=True))

        # frozen model: later we optimise the patch, never the weights
        self.requires_grad_(False)
        self.eval().to(device)
        self.device = device

    def weights_folder(self):
        """Download the official weights (once) and return their folder."""
        name = "mono+stereo_640x192"
        root = Path("weights/monodepth2")
        root.mkdir(parents=True, exist_ok=True)
        cwd = os.getcwd()
        os.chdir(root)  # monodepth2 downloads into ./models
        try:
            download_model_if_doesnt_exist(name)
        finally:
            os.chdir(cwd)
        return root / "models" / name

    def forward(self, x):
        """x: (B, 3, H, W) in [0, 1]. Returns depth in metres, (B, 1, H, W). Differentiable."""
        inp = F.interpolate(x, size=self.size, mode="bilinear", align_corners=False)
        disp = self.decoder(self.encoder(inp))[("disp", 0)]
        disp = F.interpolate(disp, size=x.shape[-2:], mode="bilinear", align_corners=False)
        _, depth = disp_to_depth(disp, 0.1, 100.0)
        return depth * STEREO_SCALE

    @torch.no_grad()
    def predict(self, image):
        """image: PIL image. Returns depth in metres as a numpy array (H, W)."""
        x = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 255.0
        return self(x.unsqueeze(0).to(self.device))[0, 0].cpu().numpy()
