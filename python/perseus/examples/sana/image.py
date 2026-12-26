"""The client's side in the clear: the noise, the latent decoded to an image, the plaintext pipeline to compare with."""
from __future__ import annotations

import math
from pathlib import Path

from perseus.settings import switch


def noises(seed: int, res: int):
    """The model input's noise (seed) and step 2's renoise draw (seed + 100): ref_float's convention (prompt i of the
    dumps uses seed i), so `--seed i` on dump prompt i reproduces its reference."""
    import torch
    g = res // 32
    n1 = torch.randn((1, 32, g, g), generator=torch.Generator("cpu").manual_seed(seed), dtype=torch.float32)
    n2 = torch.randn((1, 32, g, g), generator=torch.Generator("cpu").manual_seed(100 + seed), dtype=torch.float32)
    return n1, n2


def to_png(arr, path) -> Path:
    from PIL import Image
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.round().clip(0, 255).astype("uint8")).save(path)
    return path


def psnr(a, b) -> float:
    return 10 * math.log10(255.0 ** 2 / max(float(((a - b) ** 2).mean()), 1e-12))


class Decoder:
    """DC-AE on the CPU: latent (32, g, g) -> (H, W, 3) floats in [0, 255]."""

    def __init__(self):
        from diffusers import AutoencoderDC
        from . import hf
        self.vae = AutoencoderDC.from_pretrained(hf.snapshot(), subfolder="vae").eval()

    def __call__(self, lat):
        import torch
        with torch.no_grad():
            im = self.vae.decode(torch.as_tensor(lat[None], dtype=torch.float32) / self.vae.config.scaling_factor,
                                 return_dict=False)[0]
        return ((im[0].clamp(-1, 1) + 1) * 127.5).permute(1, 2, 0).numpy()


class FloatPipe:
    """The plaintext SANA-Sprint pipeline (diffusers, fp32), on the same noises as the encrypted run."""

    def __init__(self, device="cpu"):
        from . import hf
        import torch
        torch.set_num_threads(int(switch("PERSEUS_T2I_THREADS", "8")))
        self.pipe = hf.load_pipeline("float32").to(device)
        self.pipe.set_progress_bar_config(disable=True)
        self.device = device

    def __call__(self, prompt, seed, steps, res):
        import numpy as np
        import torch
        n1, _ = noises(seed, res)
        kw = {} if steps == 2 else {"intermediate_timesteps": None}
        with torch.no_grad():
            img = self.pipe(prompt, num_inference_steps=steps, latents=n1.to(self.device), height=res, width=res,
                            generator=torch.Generator("cpu").manual_seed(100 + seed), use_resolution_binning=False,
                            output_type="np", **kw).images[0]
        return np.asarray(img, dtype=np.float64) * 255.0
