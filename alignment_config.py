"""
Author: Nico Chou

Configuration dataclass for the SuperPoint image alignment pipeline.
"""
from dataclasses import dataclass, field

import torch


def _default_device() -> str:
    """Return the best available torch device: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class AlignmentConfig:
    """
    Configuration parameters for the SuperPoint image alignment pipeline
    implemented in superpoint_alignment.py.

    Attributes:
        aligned_prefix (str): Prefix added to filenames of aligned
            images.
        export_images (bool): If True, saves each aligned image to the
            output directory.
        device (str): Torch device the SuperPoint model and its inputs
            are placed on ("cuda", "mps", or "cpu"). Defaults to the
            best available device.

        max_comparisons (int): Maximum number of template images to
            compare against when aligning a new unaligned image.
        use_keyareas (bool): If True, prompts for a keyarea in each
            image, restricting feature detection.

        superpoint_nms_radius (int): Non-maximum suppression radius for
            keypoint detection in SuperPoint.
        superpoint_remove_borders (int): Number of pixels to ignore
            along image borders when detecting keypoints.
        superpoint_max_keypoints (int | None): Maximum number of
            keypoints to keep per image, by detection score. This bounds
            LightGlue's memory/compute use.
        scale (float): Scaling factor applied to images before
            processing with SuperPoint.

        debug (bool): If True, enables additional visualization and
            diagnostic output for debugging.
        score_alignment (bool): If True, computes alignment quality
            metrics (SSIM, NCC, and gradient NCC against the
            template) for each aligned image and stores them in its
            `stats` attribute.
    """
    # File management
    aligned_prefix: str = "aligned_"
    export_images: bool = True

    # Compute
    device: str = field(default_factory=_default_device)

    # Alignment pipeline
    max_comparisons: int = 5
    use_keyareas: bool = False

    # Matching
    superpoint_nms_radius: int = 6
    superpoint_remove_borders: int = 8
    superpoint_max_keypoints: int | None = 1024
    scale: float = 0.25

    # Debug
    debug: bool = False
    score_alignment: bool = False
