import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class HFDepth(torch.nn.Module):
    """Base wrapper for Hugging Face depth models.

    Preprocessing is done with torch (not the HF processor) so that
    gradients can reach the input image, which the attack needs.
    """

    model_id = None
    needs_alignment = False

    def __init__(self, device="cpu"):
        super().__init__()
        self.processor = AutoImageProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
        self.requires_grad_(False)
        self.eval().to(device)
        self.device = device
        self._sizes = {}

    def input_size(self, height, width):
        """Network input size the official processor uses for this image size."""
        if (height, width) not in self._sizes:
            dummy = Image.new("RGB", (width, height))
            shape = self.processor(images=dummy, return_tensors="pt")["pixel_values"].shape
            self._sizes[(height, width)] = tuple(shape[-2:])
        return self._sizes[(height, width)]

    def network(self, x, size):
        x = F.interpolate(x, size=size, mode="bicubic", align_corners=False)
        if getattr(self.processor, "do_normalize", False):
            mean = x.new_tensor(self.processor.image_mean).view(1, 3, 1, 1)
            std = x.new_tensor(self.processor.image_std).view(1, 3, 1, 1)
            x = (x - mean) / std
        return self.model(pixel_values=x).predicted_depth.unsqueeze(1)

    def forward(self, x):
        """x: (B, 3, H, W) in [0, 1]. Returns (B, 1, H, W). Differentiable."""
        height, width = x.shape[-2:]
        out = self.network(x, self.input_size(height, width))
        return F.interpolate(out, size=(height, width), mode="bilinear", align_corners=False)

    def to_tensor(self, image):
        x = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() / 255.0
        return x.unsqueeze(0).to(self.device)

    @torch.no_grad()
    def predict(self, image):
        """image: PIL image. Returns depth in metres as a numpy array (H, W)."""
        return self(self.to_tensor(image))[0, 0].cpu().numpy()
