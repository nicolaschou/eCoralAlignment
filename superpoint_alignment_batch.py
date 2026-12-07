"""
Author: Nico Chou

Semi-automated image alignment pipeline using SuperPoint feature
detection.
"""
import sys
import tkinter as tk
import re
import time
from tkinter import filedialog
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from alignment_config import AlignmentConfig
import imageutils as iu
from imageutils import ImageData
from superpoint_matching import (
    configure_lightglue,
    configure_superpoint,
    get_keypoint_pairs,
    propagate_features,
    set_keyareas,
)


@dataclass
class AlignmentJob:
    unaligned: list = None
    templates: list = None
    out_dir: str = None


def superpoint_alignment_job(job: AlignmentJob, cfg: AlignmentConfig) -> list:
    """
    Align a series of unaligned images to one or more template images
    using SuperPoint keypoint detection and descriptor matching.

    For each unaligned image, feature matches are computed between it
    and up to a specified maximum of the preceding templates in the
    processing order (feature detection is restricted to keyareas in
    each image that are selected by the user). From these feature
    matches, the function estimates the geometric transform, saves the
    aligned result to the specified output directory, and stores it as a
    template to be used for aligning the following images. If no
    templates are provided, the first unaligned image becomes the
    initial template.

    Args:
        job (AlignmentJob): Container holding the unaligned images,
            initial template images, and output directory path for the
            alignment job.
        cfg (AlignmentConfig): Configuration object containing model
            parameters and debug settings.

    Returns:
        list: ImageData objects corresponding to the aligned versions of
        the provided images.
    """

    # Load unaligned images, and work on a local copy of the templates
    # so newly aligned images can be appended as comparison templates
    # for later images without mutating job.templates
    unaligned = job.unaligned
    templates = list(job.templates)
    out_dir = job.out_dir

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


def parse_files(cfg: AlignmentConfig) -> list[AlignmentJob]:
    """
    Build alignment jobs.

    Images are grouped by image ID (the filename prefix). For each image
    ID, the function loads up to cfg.max_comparisons of the most recent
    template images from the corresponding <image_id>_superpoint_aligned
    folder and matches them with all new images sharing that ID.
    Template images must contain a date in YYYY-MM-DD format in their
    filename.

    Args:
        cfg (AlignmentConfig): Configuration object containing model
            parameters and debug settings.

    Returns:
        list: A list of alignment jobs.
    """
    folders = select_folders()
    new_images_dir = Path(folders["New Images Folder"])
    templates_dir = Path(folders["Templates Folder"])

    date_pattern = re.compile(r"\d{4}-\d{2}-\d{2}")

    new_img_paths = sorted(
        p for p in new_images_dir.iterdir()
        if p.is_file() and _is_image_file(p)
    )

    a_jobs = {}

    for img_path in new_img_paths:
        # e.g. 4a-2026-04-13.JPG -> 4a
        image_id = img_path.stem.split("-", 1)[0]

        if image_id not in a_jobs:
            # e.g. 4a -> 4a_superpoint_aligned
            template_folder = templates_dir / f"{image_id}_superpoint_aligned"

            if not template_folder.is_dir():
                print(f"No templates found for {img_path.name}; skipping.")
                continue

            dated_tmp_paths = []

            # Get the dates of templates
            for tmp_path in template_folder.iterdir():
                if (
                    not tmp_path.is_file()
                    or not _is_image_file(tmp_path)
                ):
                    continue

                match = date_pattern.search(tmp_path.name)
                if match is None:
                    continue

                dated_tmp_paths.append((match.group(), tmp_path))

            sorted_tmp_paths = sorted(
                dated_tmp_paths,
                key=lambda item: item[0],
                reverse=True
            )

            # Select the most recent templates up to cfg.max_comparisons
            tmp_paths = [
                path for date, path in sorted_tmp_paths[:cfg.max_comparisons]
            ]

            a_jobs[image_id] = AlignmentJob(
                unaligned=[],
                templates=[],
                out_dir=str(template_folder)
            )

            for tmp_path in tmp_paths:
                a_jobs[image_id].templates.append(iu.load_image(str(tmp_path)))

        a_jobs[image_id].unaligned.append(iu.load_image(str(img_path)))

    return list(a_jobs.values())


def select_folders():
    """Prompt selection of the new image and template directories."""
    root = tk.Tk()
    root.withdraw()

    folders = {
        "New Images Folder": None,
        "Templates Folder": None,
    }

    for key in folders.keys():
        path = filedialog.askdirectory(title=key)

        if not path:
            print("Folder selection cancelled. Exiting program.")
            sys.exit(0)

        folders[key] = path

    return folders


def _is_image_file(path: Path) -> bool:
    """Determine whether a file has a supported image extension."""
    try:
        iu.check_extn(path.name, path.name)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    cfg = AlignmentConfig()
    a_jobs = parse_files(cfg)

    if cfg.use_keyareas:
        for job in a_jobs:
            if job.templates:
                set_keyareas([job.templates[0]])
                for temp in job.templates[1:]:
                    temp.keyarea = job.templates[0].keyarea

            if job.unaligned:
                set_keyareas(job.unaligned)

    start = time.time()

    for job in a_jobs:
        superpoint_alignment_job(job, cfg)

        # Return GPU memory cached for this job
        if cfg.device == "mps":
            torch.mps.empty_cache()
        elif cfg.device == "cuda":
            torch.cuda.empty_cache()

    end = time.time()
    print("Runtime:", end - start, "seconds")
