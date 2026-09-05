"""Shared DiffSynth-compatible image preprocessing.

The real Z-Image backend uses DiffSynth-Studio's ``ImageCropAndResize`` when
DiffSynth is installed.  The small Pillow fallback mirrors that operator so
the preprocessing contract can be unit-tested without installing the model
runtime.
"""
from __future__ import annotations

from typing import Any


class _PillowImageCropAndResize:
    """Dependency-light equivalent of DiffSynth's ImageCropAndResize."""

    def __init__(
        self,
        height: int | None = None,
        width: int | None = None,
        max_pixels: int | None = None,
        height_division_factor: int = 1,
        width_division_factor: int = 1,
    ) -> None:
        self.height = height
        self.width = width
        self.max_pixels = max_pixels
        self.height_division_factor = height_division_factor
        self.width_division_factor = width_division_factor

    def get_height_width(self, image) -> tuple[int, int]:
        if self.height is None or self.width is None:
            width, height = image.size
            if width * height > int(self.max_pixels):
                scale = (width * height / int(self.max_pixels)) ** 0.5
                height, width = int(height / scale), int(width / scale)
            height = height // self.height_division_factor * self.height_division_factor
            width = width // self.width_division_factor * self.width_division_factor
        else:
            height, width = self.height, self.width
        return height, width

    @staticmethod
    def crop_and_resize(image, target_height: int, target_width: int):
        from PIL import Image

        width, height = image.size
        scale = max(target_width / width, target_height / height)
        resized_width = round(width * scale)
        resized_height = round(height * scale)
        image = image.resize((resized_width, resized_height), resample=Image.Resampling.BILINEAR)
        left = round((resized_width - target_width) / 2)
        top = round((resized_height - target_height) / 2)
        return image.crop((left, top, left + target_width, top + target_height))

    def __call__(self, image):
        return self.crop_and_resize(image, *self.get_height_width(image))


def image_crop_and_resize(
    *,
    height: int | None,
    width: int | None,
    max_pixels: int,
    height_division_factor: int = 16,
    width_division_factor: int = 16,
) -> Any:
    """Build the official DiffSynth operator, with a test-only fallback."""
    try:
        from diffsynth.core.data.operators import ImageCropAndResize
    except ImportError:
        ImageCropAndResize = _PillowImageCropAndResize
    return ImageCropAndResize(
        height=height,
        width=width,
        max_pixels=max_pixels,
        height_division_factor=height_division_factor,
        width_division_factor=width_division_factor,
    )
