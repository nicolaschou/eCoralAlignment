"""
Author: Nico Chou

Benchmark alignment quality across AlignmentConfig parameter values,
one parameter at a time. Results are written to benchmark_output/.
"""
import csv
import gc
import json
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from alignment_config import AlignmentConfig
import imageutils as iu
from superpoint_alignment_batch import AlignmentJob, superpoint_alignment_job

UNALIGNED_DIR = "./unaligned"
TEMPLATES_DIR = "./templates"
OUTPUT_DIR = "./benchmark_output"
NUM_VALUES = 20


def _linspace(start, stop, digits=3) -> list:
    return [round(float(v), digits) for v in np.linspace(start, stop, NUM_VALUES)]


def _geomspace(start, stop, digits=6) -> list:
    return [round(float(v), digits) for v in np.geomspace(start, stop, NUM_VALUES)]


def _int_linspace(start, stop) -> list:
    return sorted({int(round(v)) for v in np.linspace(start, stop, NUM_VALUES)})


SWEEP_VALUES = {
    "scale": _linspace(0.1, 0.9),
    "superpoint_max_keypoints": [int(round(v)) for v in _geomspace(128, 4096)],
    "superpoint_nms_radius": _int_linspace(2, 13),
    "max_comparisons": [1, 3, 5, 7, 9, 11, 13],
}

FIELDNAMES = [
    "param", "value", "image", "status",
    "ssim", "ncc", "gradient_ncc", "runtime_s",
]


def image_paths(folder: str) -> list:
    """Return sorted paths of the image files in a folder."""
    paths = []
    for p in sorted(Path(folder).iterdir()):
        try:
            iu.check_extn(p.name, p.name)
            paths.append(str(p))
        except ValueError:
            pass
    return paths


def run_config(cfg, param, value, unaligned_paths, template_paths) -> list:
    """Run one config and return its results.csv rows."""
    job = AlignmentJob(
        unaligned=[iu.load_image(p) for p in unaligned_paths],
        templates=[iu.load_image(p) for p in template_paths],
    )
    start = time.time()
    aligned_images = superpoint_alignment_job(job, cfg)
    runtime_s = round(time.time() - start, 3)

    stats = {
        a.filename.removeprefix(cfg.aligned_prefix): getattr(a, "stats", None)
        for a in aligned_images
    }

    rows = []
    for name in (Path(p).name for p in unaligned_paths):
        if name not in stats:
            status = "skipped"
        elif stats[name] is None:
            status = "reference"
        else:
            status = "aligned"
        rows.append({
            "param": param, "value": value, "image": name, "status": status,
            **(stats.get(name) or {}), "runtime_s": runtime_s,
        })
    return rows


def free_gpu_memory():
    """Release the last config's cached GPU memory."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    unaligned_paths = image_paths(UNALIGNED_DIR)
    template_paths = image_paths(TEMPLATES_DIR)
    baseline = replace(
        AlignmentConfig(), score_alignment=True, export_images=False
    )
    configs = [(p, v) for p, values in SWEEP_VALUES.items() for v in values]

    out_dir = Path(OUTPUT_DIR)
    out_dir.mkdir(exist_ok=True)
    (out_dir / "baseline_config.json").write_text(
        json.dumps(asdict(baseline), indent=2)
    )

    with open(out_dir / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()

        for i, (param, value) in enumerate(configs, 1):
            print(f"[{i}/{len(configs)}] {param} = {value}")
            cfg = replace(baseline, **{param: value})
            rows = run_config(cfg, param, value, unaligned_paths, template_paths)
            writer.writerows(rows)
            f.flush()
            free_gpu_memory()

    print(f"Wrote {out_dir}")


if __name__ == "__main__":
    main()
