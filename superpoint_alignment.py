"""
Author: Nico Chou

Semi-automated image alignment pipeline using SuperPoint feature
detection.
"""
import sys
import tkinter as tk

import numpy as np

from alignment_config import AlignmentConfig
from fileui import AlignmentManager
import imageutils as iu
from imageutils import ImageData
from superpoint_matching import (
    configure_lightglue,
    configure_superpoint,
    get_keypoint_pairs,
    propagate_features,
    set_keyareas,
)


def superpoint_alignment() -> list:
    """
    Align a series of unaligned images to one or more template images
    using SuperPoint keypoint detection and descriptor matching.

    This function launches the AlignmentManager GUI for user selection
    of unaligned images, template images, and an output directory.
    For each unaligned image, feature matches are computed between it
    and up to a specified maximum of the preceding templates in the
    processing order (feature detection is restricted to keyareas in
    each image that are selected by the user). From these feature
    matches, the function estimates the geometric transform, saves the
    aligned result to the specified output directory, and stores it as a
    template to be used for aligning the following images. If no
    templates are provided, the first unaligned image becomes the
    initial template.

    Returns:
        list: ImageData objects corresponding to the aligned versions of
        the provided images.
    """
    cfg = AlignmentConfig()

    # Load templates and unaligned images
    unaligned, templates, out_dir = run_alignment_manager(cfg)

    # Work on a local copy so newly aligned images can be appended as
    # comparison templates for later images without mutating the list
    # returned by the alignment manager
    templates = list(templates)

    # Obtain areas for keypoint detection
    if cfg.use_keyareas:
        if templates:
            set_keyareas([templates[0]])
            for template in templates[1:]:
                template.keyarea = templates[0].keyarea
        set_keyareas(unaligned)

    # Initialize a SuperPoint model and a LightGlue matcher
    superpoint = configure_superpoint(cfg)
    lightglue = configure_lightglue(cfg)

    # Newly aligned images, returned separately from `templates` (which
    # also accumulates them as comparison targets for later images)
    aligned_images = []

    for i in range(len(unaligned)):
        print(f'Aligning "{unaligned[i].filename}"...')
        aligned = None

        if i == 0 and not templates:
            # If there are no templates, consider first image as aligned
            aligned = ImageData(
                image=unaligned[i].image,
                filename=f"{cfg.aligned_prefix}{unaligned[i].filename}",
                keyarea=unaligned[i].keyarea
            )
        else:
            # Collect keypoint pairs with templates
            kptsI_sets = []
            kptsT_sets = []
            start_index = max(0, len(templates) - cfg.max_comparisons)
            for j in range(start_index, len(templates)):
                kptsI, kptsT = get_keypoint_pairs(
                    unaligned[i],
                    templates[j],
                    superpoint,
                    lightglue,
                    cfg
                )
                if kptsI.shape[0] == 0:
                    continue
                kptsI_sets.append(kptsI)
                kptsT_sets.append(kptsT)

            if not kptsI_sets:
                print(f"No matches for {unaligned[i].filename}; skipping.")
                continue

            # Concatenate all pairs
            kptsI_all = np.vstack(kptsI_sets)
            if len(kptsI_all) < 4:
                print(f"<4 matches for {unaligned[i].filename}; skipping.")
                continue
            print(f"{len(kptsI_all)} matches for {unaligned[i].filename}")
            kptsT_all = np.vstack(kptsT_sets)
            keypairs = (kptsI_all, kptsT_all)

            # Transform/align
            template = templates[0]
            aligned, H = iu.transform_image(unaligned[i], template, keypairs)
            if aligned is None:
                print(f"Homography fit failed for {unaligned[i].filename}; skipping.")
                continue
            aligned.filename = f"{cfg.aligned_prefix}{unaligned[i].filename}"

            # The keyarea of the aligned image is now the same as in the
            # template(s) it was aligned to
            aligned.keyarea = template.keyarea
            propagate_features(unaligned[i], aligned, H, cfg)

            if cfg.score_alignment:
                aligned.stats = iu.score_alignment(unaligned[i], aligned, template, H)
        # Store as a comparison template for later images, and record it
        # as a result of this run
        templates.append(aligned)
        aligned_images.append(aligned)
        if cfg.export_images:
            iu.export_image(aligned, out_dir)

        # Free template/unaligned image data that is no longer needed
        drop_index = len(templates) - cfg.max_comparisons - 1
        if drop_index >= 0:
            templates[drop_index].release_image()
            templates[drop_index].kpts_tensor = None
            templates[drop_index].desc_tensor = None
        unaligned[i].release_image()
        unaligned[i].kpts_tensor = None
        unaligned[i].desc_tensor = None

    # Return list of newly aligned images
    return aligned_images


def run_alignment_manager(cfg: AlignmentConfig) -> tuple:
    """
    Retrieve images and details required to execute SuperPoint alignment
    using the AlignmentManager GUI.
    """
    root = tk.Tk()
    root.title("Alignment Manager")

    # There can only be as many templates as comparisons
    manager = AlignmentManager(root, cfg.max_comparisons)

    manager.pack(fill="both", expand=True)
    root.wait_window(root)
    results = getattr(root, "results", None)
    if results is None:
        print("Alignment Manager closed unexpectedly. Exiting program.")
        sys.exit(0)

    # Return templates and unaligned images and set output directory
    unaligned = results["unaligned"]
    templates = results["templates"]
    out_dir = results["out_dir"]
    return unaligned, templates, out_dir


if __name__ == "__main__":
    superpoint_alignment()
