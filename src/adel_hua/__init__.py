"""Adel-Hua (画): 470.49 KiB 1.58-bit Wavelet-Isometric Rectified Flow image generator & editor."""

from __future__ import annotations

from typing import Optional, Union

from .engine import (
    C0,
    C1,
    C2,
    CLASSES,
    CLASSES_ZH,
    MODEL_BYTES_EXPECTED,
    AdelHua,
    ImageResult,
    load_metadata,
    read_png_rgb,
    save_png_rgb,
)

__version__ = "0.1.0"
__all__ = [
    "AdelHua",
    "ImageResult",
    "generate",
    "inpaint",
    "edit",
    "sketch_to_image",
    "get_default_model",
    "load_metadata",
    "save_png_rgb",
    "read_png_rgb",
    "CLASSES",
    "CLASSES_ZH",
    "C0",
    "C1",
    "C2",
    "MODEL_BYTES_EXPECTED",
    "__version__",
]

_DEFAULT_MODEL: Optional[AdelHua] = None


def get_default_model() -> AdelHua:
    global _DEFAULT_MODEL
    if _DEFAULT_MODEL is None:
        _DEFAULT_MODEL = AdelHua()
    return _DEFAULT_MODEL


def generate(
    cls: Union[int, str] = "automobile",
    *,
    steps: int = 4,
    solver: str = "euler",
    cfg: float = 1.0,
    seed: int = 2026,
) -> ImageResult:
    return get_default_model().generate(cls, steps=steps, solver=solver, cfg=cfg, seed=seed)


def inpaint(
    img_rgb,
    mask,
    cls: Union[int, str] = "automobile",
    *,
    steps: int = 8,
    cfg: float = 1.2,
    seed: int = 2026,
) -> ImageResult:
    return get_default_model().inpaint(img_rgb, mask, cls, steps=steps, cfg=cfg, seed=seed)


def edit(
    img_rgb,
    src_cls: Union[int, str],
    dst_cls: Union[int, str],
    *,
    t_edit: float = 0.55,
    steps: int = 8,
    cfg: float = 1.6,
) -> ImageResult:
    return get_default_model().edit(img_rgb, src_cls, dst_cls, t_edit=t_edit, steps=steps, cfg=cfg)


def sketch_to_image(
    sketch_rgb,
    cls: Union[int, str],
    *,
    strength: float = 0.65,
    steps: int = 6,
    cfg: float = 1.2,
    seed: int = 2026,
) -> ImageResult:
    return get_default_model().sketch_to_image(sketch_rgb, cls, strength=strength, steps=steps, cfg=cfg, seed=seed)
