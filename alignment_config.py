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
        device (str): Torch device the SuperPoint model and its inputs
            are placed on ("cuda", "mps", or "cpu"). Defaults to the
            best available device.

        max_comparisons (int): Maximum number of template images to
            compare against when aligning a new unaligned image.
        use_keyareas (bool): If True, prompts for a keyarea in each
            image, restricting feature detection.

        clahe_clip_limit (float): Contrast-limited adaptive histogram
            equalization (CLAHE) clip limit for contrast enhancement.
        clahe_tile_size (int): Tile size used in CLAHE preprocessing.
        gaussian_ksize (int): Kernel size for Gaussian blurring. Must
            be an odd integer.

        superpoint_nms_radius (int): Non-maximum suppression radius for
            keypoint detection in SuperPoint.
        superpoint_det_thresh (float): Detection threshold for
            SuperPoint keypoint confidence.
        superpoint_remove_borders (int): Number of pixels to ignore
            along image borders when detecting keypoints.
        superpoint_max_keypoints (int | None): Maximum number of
            keypoints to keep per image, by detection score. This bounds
            LightGlue's memory/compute use.
        lightglue_threshold (float): Confidence threshold for keeping a
            match from LightGlue.
        scale (float): Scaling factor applied to images before
            processing with SuperPoint.

        debug (bool): If True, enables additional visualization and
            diagnostic output for debugging.
    """
    # File management
    aligned_prefix: str = "aligned_"

    # Compute
    device: str = field(default_factory=_default_device)

    # Alignment pipeline
    max_comparisons: int = 10
    use_keyareas: bool = False

    # Preprocessing
    clahe_clip_limit: float = 3.0
    clahe_tile_size: int = 4
    gaussian_ksize: int = 27  # must be odd

    # Matching
    superpoint_nms_radius: int = 5
    superpoint_det_thresh: float = 0.005
    superpoint_remove_borders: int = 8
    superpoint_max_keypoints: int | None = 2048
    lightglue_threshold: float = 0.3
    scale: float = 0.5

    # Debug
    debug: bool = False
