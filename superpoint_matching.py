"""
Author: Nico Chou

Shared SuperPoint feature detection and LightGlue matching logic used
by both superpoint_alignment.py and superpoint_alignment_batch.py.
"""
import sys

import cv2
import numpy as np
import torch
from lightglue import LightGlue
from lightglue import SuperPoint
from lightglue.utils import rbd

from alignment_config import AlignmentConfig
from imageui import get_keyarea, show_debug
import imageutils as iu
from imageutils import ImageData


def keyarea_bounds(image: ImageData) -> tuple:
    """
    Return (x1, y1, x2, y2) for an image's keyarea, or its full extent
    if no keyarea is set.
    """
    if image.keyarea is not None:
        x1, y1, x2, y2 = image.keyarea
    else:
        x1, y1, x2, y2 = 0, 0, image.image.shape[1], image.image.shape[0]
    return x1, y1, x2, y2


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
    w, h = image.detection_size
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
    if image.kpts is None:
        if image.processed is None:
            image.process_image(cfg)

        x1, y1, x2, y2 = keyarea_bounds(image)

        # Detect features in keyarea
        img_area = image.processed[y1:y2, x1:x2] / 255.0  # normalize
        area_scaled = iu.scale_image(img_area, cfg.scale)
        with torch.no_grad():
            # Convert np.ndarray into tensor [1, 1, H, W]
            tensor = torch.from_numpy(area_scaled[None, None]).float()
            tensor = tensor.to(cfg.device)
            results = superpoint({"image": tensor})

        # Rescale keypoints, used to look up final match coordinates.
        kpts_tensor = results["keypoints"][0]
        kpts = kpts_tensor.cpu().numpy() / cfg.scale + np.array([x1, y1])
        image.kpts = kpts

        # Cache the keypoint/descriptor tensors as-is for LightGlue,
        # along with the size of that frame.
        image.kpts_tensor = kpts_tensor
        image.desc_tensor = results["descriptors"][0]
        h_scaled, w_scaled = area_scaled.shape[:2]
        image.detection_size = (w_scaled, h_scaled)

        # No longer needed now that kpts/desc are cached
        image.processed = None


def propagate_features(
    source: ImageData,
    aligned: ImageData,
    H: np.ndarray,
    cfg: AlignmentConfig
):
    """
    Propagate `source`'s cached keypoints/descriptors onto `aligned`
    (its homography-warped output).

    Args:
        source (ImageData): The image `aligned` was warped from; must
            already have cached features.
        aligned (ImageData): The warped output of `source`; must have
            `.keyarea` already set. Receives the propagated features.
        H (np.ndarray): The 3x3 homography matrix used to produce
            `aligned` from `source`.
        cfg (AlignmentConfig): Parameters for preprocessing and feature
            detection.
    """
    x1, y1, x2, y2 = keyarea_bounds(aligned)

    transformed = cv2.perspectiveTransform(
        source.kpts.reshape(-1, 1, 2).astype(np.float32), H
    ).reshape(-1, 2)

    # Keep only points landing inside the keyarea
    inside = (
        (transformed[:, 0] >= x1) & (transformed[:, 0] < x2)
        & (transformed[:, 1] >= y1) & (transformed[:, 1] < y2)
    )
    kpts = transformed[inside]
    aligned.kpts = kpts

    inside_tensor = torch.from_numpy(inside).to(source.desc_tensor.device)
    aligned.desc_tensor = source.desc_tensor[inside_tensor]

    kpts_tensor_np = (kpts - np.array([x1, y1])) * cfg.scale
    aligned.kpts_tensor = torch.from_numpy(kpts_tensor_np).float().to(cfg.device)
    aligned.detection_size = (
        round((x2 - x1) * cfg.scale), round((y2 - y1) * cfg.scale)
    )
