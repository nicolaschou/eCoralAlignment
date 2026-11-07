"""
Author: Nico Chou

Shared SuperPoint feature detection and LightGlue matching logic used
by both superpoint_alignment.py and superpoint_alignment_batch.py.
"""
import sys

import numpy as np
import torch
from lightglue import LightGlue
from lightglue import SuperPoint
from lightglue.utils import rbd

from alignment_config import AlignmentConfig
from imageui import get_keyarea, show_debug
import imageutils as iu
from imageutils import ImageData


def set_keyareas(images: list):
    """
    Get keyareas for the provided images and store them in their
    associated ImageData objects.
    """
    for image in images:
        keyarea = get_keyarea(image)
        if keyarea is None:
            print(
                "Plot closed before an area was selected. Exiting program."
            )
            sys.exit(0)
        image.keyarea = keyarea


def configure_superpoint(cfg: AlignmentConfig) -> SuperPoint:
    """
    Configure and return a SuperPoint model with the provided
    parameters, using LightGlue's bundled SuperPoint extractor.
    """
    superpoint = SuperPoint(
        nms_radius=cfg.superpoint_nms_radius,
        detection_threshold=cfg.superpoint_det_thresh,
        remove_borders=cfg.superpoint_remove_borders,
        max_num_keypoints=cfg.superpoint_max_keypoints
    ).eval().to(cfg.device)

    return superpoint


def configure_lightglue(cfg: AlignmentConfig) -> LightGlue:
    """
    Configure and return a LightGlue matcher for SuperPoint features.
    """
    lightglue = LightGlue(
        features="superpoint",
        filter_threshold=cfg.lightglue_threshold
    ).eval().to(cfg.device)

    return lightglue


def lightglue_input(image: ImageData, cfg: AlignmentConfig) -> dict:
    """Build a single-image LightGlue input dict from cached features."""
    h, w = image.image.shape[:2]
    return {
        "keypoints": image.kpts_tensor[None],
        "descriptors": image.desc_tensor[None],
        "image_size": torch.tensor(
            [[w, h]], dtype=torch.float32, device=cfg.device
        ),
    }


def get_keypoint_pairs(
    image: ImageData,
    template: ImageData,
    superpoint: SuperPoint,
    lightglue: LightGlue,
    cfg: AlignmentConfig
):
    """
    Compute matching keypoint pairs between an image and its template
    using SuperPoint descriptors matched with LightGlue. If debugging
    is enabled, it visualizes the matched keypoints.

    Args:
        image (ImageData): The unaligned image.
        template (ImageData): The template image.
        superpoint (SuperPoint): Initialized SuperPoint model used for
            keypoint detection and descriptor extraction.
        lightglue (LightGlue): Initialized LightGlue matcher.
        cfg (AlignmentConfig): Configuration object containing model
            parameters and debug settings.

    Returns:
        tuple[np.ndarray, np.ndarray]:
            - `kptsI` (ndarray): Array of shape [N, 2] with (x, y)
              coordinates of matched keypoints in `image`.
            - `kptsT` (ndarray): Array of shape [N, 2] with (x, y)
              coordinates of corresponding keypoints in `template`.
    """
    process_features(image, superpoint, cfg)
    process_features(template, superpoint, cfg)

    data = {
        "image0": lightglue_input(image, cfg),
        "image1": lightglue_input(template, cfg),
    }
    with torch.no_grad():
        pred = rbd(lightglue(data))

    matches = pred["matches"].cpu().numpy()
    kptsI = image.kpts[matches[:, 0]]
    kptsT = template.kpts[matches[:, 1]]

    if cfg.debug:
        show_debug(image, template, kptsI, kptsT)

    return kptsI, kptsT


def process_features(
    image: ImageData,
    superpoint: SuperPoint,
    cfg: AlignmentConfig
):
    """
    Process image, detect SuperPoint features (descriptors associated
    with keypoint coordinates) within a specified key area, and store
    the results.

    Args:
        image (ImageData): ImageData object that contains the source
            image. Processing and feature detection results are stored
            in this object.
        superpoint (SuperPoint): Initialized SuperPoint model.
        cfg (AlignmentConfig): Parameters for preprocessing and feature
            detection.

    `image.processed` is freed once keypoints/descriptors have been
    extracted from it, since it is not needed again afterward.
    """
    x1, y1, x2, y2 = image.keyarea
    if image.kpts is None:
        if image.processed is None:
            image.process_image(cfg)

        # Detect features in keyarea
        img_area = image.processed[y1:y2, x1:x2] / 255.0  # normalize
        area_scaled = iu.scale_image(img_area, cfg.scale)
        with torch.no_grad():
            # Convert np.ndarray into tensor [1, 1, H, W]
            tensor = torch.from_numpy(area_scaled[None, None]).float()
            tensor = tensor.to(cfg.device)
            results = superpoint({"image": tensor})

        # Extract/rescale keypoints, and cache the tensor for LightGlue
        kpts_tensor = results["keypoints"][0]
        kpts = kpts_tensor.cpu().numpy() / cfg.scale + np.array([x1, y1])
        image.kpts = kpts
        image.kpts_tensor = (
            (kpts_tensor / cfg.scale)
            + torch.tensor([x1, y1], device=cfg.device)
        )

        # Cache descriptor tensor for LightGlue
        image.desc_tensor = results["descriptors"][0]

        # No longer needed now that kpts/desc are cached
        image.processed = None
