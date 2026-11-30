"""Utilities for loading MedCLIP models with a shared cache location."""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

import torch
from medclip import MedCLIPModel, MedCLIPVisionModel, MedCLIPVisionModelViT


class _MedCLIPImageProcessorCompat:
    def __init__(self, *, size: int, mean: float, std: float) -> None:
        self.size = int(size)
        self.crop_size = int(size)
        self.do_center_crop = True
        self.do_resize = True
        self.do_normalize = True
        self._mean = float(mean)
        self._std = float(std)

    def _pad_square(self, img, *, min_size: int) -> object:
        from PIL import Image

        img = img.convert("L")
        w, h = img.size
        size = max(int(min_size), int(w), int(h))
        canvas = Image.new("L", (size, size), 0)
        canvas.paste(img, (int((size - w) / 2), int((size - h) / 2)))
        return canvas

    def __call__(self, *, images, return_tensors: str = "pt", **_kwargs):
        if return_tensors != "pt":
            raise ValueError("Only return_tensors='pt' is supported.")

        from PIL import Image
        from torchvision.transforms import functional as TF

        if isinstance(images, Image.Image):
            images = [images]
        elif not isinstance(images, (list, tuple)):
            raise ValueError("images must be a PIL image or a list/tuple of PIL images.")

        resample = getattr(Image, "Resampling", Image).BICUBIC
        pixel_values = []
        for img in images:
            if not isinstance(img, Image.Image):
                raise ValueError("images must contain PIL images.")
            img = self._pad_square(img, min_size=self.size)
            img = img.resize((self.size, self.size), resample=resample)
            t = TF.to_tensor(img)  # [1,H,W] in [0,1]
            t = (t - self._mean) / max(self._std, 1e-8)
            pixel_values.append(t)
        return {"pixel_values": torch.stack(pixel_values, dim=0)}


class _MedCLIPProcessorCompat:
    def __init__(self) -> None:
        from medclip import constants as medclip_constants
        from transformers import AutoTokenizer

        self.feature_extractor = _MedCLIPImageProcessorCompat(
            size=224,
            mean=float(medclip_constants.IMG_MEAN),
            std=float(medclip_constants.IMG_STD),
        )
        self.tokenizer = AutoTokenizer.from_pretrained(medclip_constants.BERT_TYPE)
        self.tokenizer.model_max_length = 77

    def __call__(
        self,
        *,
        images=None,
        text=None,
        return_tensors: str = "pt",
        padding: bool = True,
        truncation: bool = True,
        **kwargs,
    ):
        if images is not None and text is not None:
            raise ValueError("Pass either images=... or text=..., not both.")
        if images is not None:
            return self.feature_extractor(images=images, return_tensors=return_tensors, **kwargs)
        if text is not None:
            if return_tensors != "pt":
                raise ValueError("Only return_tensors='pt' is supported.")
            return self.tokenizer(
                text,
                return_tensors="pt",
                padding=padding,
                truncation=truncation,
                max_length=int(self.tokenizer.model_max_length),
            )
        raise ValueError("Expected images=... or text=...")


def load_medclip(
    *,
    device: torch.device,
    variant: str = "resnet",
    checkpoint_dir: Path | None = None,
) -> Tuple[MedCLIPProcessor, MedCLIPModel]:
    """Load MedCLIP processor + model.

    Notes:
      - Defaults to the repository's vendored checkpoints under `pretrained/`.
      - The upstream `medclip` package loads checkpoints with `strict=True`,
        which can fail when a checkpoint includes extra buffers (e.g. a
        `position_ids` key under some `transformers` versions). We fall back to
        a tolerant load that drops unexpected keys and asserts no missing keys.
    """
    processor = _MedCLIPProcessorCompat()
    variant_normalized = variant.lower()
    if variant_normalized == "resnet":
        vision_cls = MedCLIPVisionModel
    elif variant_normalized == "vit":
        vision_cls = MedCLIPVisionModelViT
    else:
        raise ValueError("variant must be either 'resnet' or 'vit'")

    model = MedCLIPModel(vision_cls=vision_cls)

    repo_root = Path(__file__).resolve().parent.parent
    if checkpoint_dir is None:
        checkpoint_dir = repo_root / (
            "pretrained/medclip-resnet" if variant_normalized == "resnet" else "pretrained/medclip-vit"
        )
    input_dir = str(Path(checkpoint_dir).expanduser().resolve())

    try:
        model.from_pretrained(input_dir=input_dir)
    except RuntimeError as e:
        from medclip import constants as medclip_constants

        weights_path = Path(input_dir) / medclip_constants.WEIGHTS_NAME
        state_dict = torch.load(weights_path, map_location="cpu")
        if not isinstance(state_dict, dict):
            raise RuntimeError(f"Unexpected MedCLIP checkpoint format: {weights_path}") from e

        model_keys = set(model.state_dict().keys())
        unexpected = [k for k in state_dict.keys() if k not in model_keys]
        for k in unexpected:
            state_dict.pop(k, None)

        missing, still_unexpected = model.load_state_dict(state_dict, strict=False)
        if missing:
            raise RuntimeError(f"MedCLIP checkpoint missing keys after filtering: {missing[:10]}") from e
        if still_unexpected:
            raise RuntimeError(f"MedCLIP checkpoint has unexpected keys after filtering: {still_unexpected[:10]}") from e
    model = model.to(device)
    model.eval()
    return processor, model
