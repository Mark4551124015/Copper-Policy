"""Compile the frozen V-JEPA teacher while keeping checkpoints input-source agnostic."""

import torch

from .vjepa_fused_rope import install_fused_rope, prepare_fused_rope
from .vjepa_hub import load_vjepa_model


class CompiledVJEPATeacher:
    def __init__(self, device: torch.device, *, single_frame: bool = False):
        # Instantiate the teacher without consuming the main model's random stream.
        with torch.random.fork_rng(devices=[]):
            model, _ = load_vjepa_model("vjepa2_1_vit_large_384")
        self.device = device
        self.model = model.requires_grad_(False).eval()
        self.encode_batch_size = 256 if single_frame else 64
        self.model = self.model.to(device=device, dtype=torch.float32)
        if single_frame:
            from .vjepa_compile_utils import remove_default_sdpa_scopes
            remove_default_sdpa_scopes(self.model)
        else:
            install_fused_rope(self.model, (14, 14))
            prepare_fused_rope(self.model, device, torch.bfloat16)
        self.forward = torch.compile(
            self.model.forward,
            dynamic=False,
            fullgraph=True,
            options={
                **torch._inductor.list_mode_options("max-autotune-no-cudagraphs"),
                "emulate_precision_casts": True,
            },
        )
        # Match the offline CPU preprocessing arithmetic exactly for uint8
        # pixels, and transfer only pixel bytes during training.
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)
        pixels = torch.arange(256, dtype=torch.float32) / 255.0
        self.pixel_table = ((pixels[None, :] - mean[:, None]) / std[:, None]).to(device)
        self.channels = torch.arange(3, device=device).view(1, 1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, views: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        # Each view is [B, 1 + future_steps, clip_frames, 3, H, W].
        batch, steps = views[0].shape[:2]
        outputs = []
        for view in views:
            parts = []
            for chunk in view.flatten(0, 1).split(self.encode_batch_size):
                indices = chunk.to(self.device, non_blocking=True).long()
                input_video = self.pixel_table[self.channels, indices].transpose(1, 2).contiguous()
                with torch.inference_mode(), torch.autocast(self.device.type, dtype=torch.bfloat16):
                    encoded = self.forward(input_video)
                # Preserve the FP16-on-disk then BF16-on-load rounding.
                parts.append(encoded.to(torch.float16).to(torch.bfloat16))
            outputs.append(torch.cat(parts, dim=0).reshape(batch, steps, -1, 1024))
        tokens = torch.cat(outputs, dim=2)
        return tokens[:, 0].contiguous(), tokens[:, 1:].contiguous()
