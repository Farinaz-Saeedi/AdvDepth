from pathlib import Path

from advdepth.models.monodepth2 import Monodepth2

# official ResNet50 stereo model, 640x192
ROOT = Path("weights/depth_hints")


class DepthHints(Monodepth2):
    """Same architecture as Monodepth2, with a ResNet50 encoder."""

    num_layers = 50

    def weights_folder(self):
        found = sorted(ROOT.rglob("encoder.pth"))
        if not found:
            raise FileNotFoundError("weights missing: run  bash scripts/download_depth_hints.sh")
        return found[0].parent
