# eCoralAlignment

### Python utilities for aligning images to a common reference frame:

  - `manual_alignment.py` — ***manual keypoint selection:*** Manually select corresponding keypoints in each image; the script computes a homography from the selected keypoint pairs and warps each image accordingly.
  - `superpoint_alignment.py` and `superpoint_alignment_batch.py` — ***automated keypoint detection:*** SuperPoint detects keypoints and LightGlue matches them against previously aligned images, from which each image's homography is estimated.
    - ***Relies on the <u>[LightGlue](https://github.com/cvg/LightGlue)</u> package.*** See "**[Citations](#citations)**".

*These utilities were developed to align underwater images of coral for growth analysis as part of a research project conducted under the <u>[Pupa Gilbert Research Group](https://home.physics.wisc.edu/gilbert/)</u> at the University of Wisconsin-Madison.*


## Requirements

  - Python 3.12+ with Tkinter (included in python.org installers; Homebrew: `brew install python-tk`; Debian/Ubuntu: `sudo apt install python3-tk`)
  - Git (pip installs LightGlue directly from its GitHub repository)
  - ipykernel, LightGlue, Matplotlib, mpl-interactions, NumPy, OpenCV, pandas, PyQt6, PyTorch (see [`requirements.txt`](./requirements.txt))

    ```
    python3 -m venv .venv
    source .venv/bin/activate        # Windows: .venv\Scripts\activate
    python -m pip install -r requirements.txt
    ```


## `manual_alignment.py` Usage

`python manual_alignment.py`

### Alignment Manager GUI
  - ***Image Selection:*** Click *"Add Images"* under the *Templates* panel and select exactly one template; all other images will be aligned to its reference frame. Then add any number of unaligned images under the *Unaligned* panel. To discard an image, select it and click *"Remove Selected Image"* under its panel.
  - ***Output Folder Selection:*** Click *"Select Output Folder"* to choose where aligned images are saved.
  - ***Specify Number of Keypoints:*** Enter the number of keypoints to select per image (≥ 4) in the *"Number of Keypoints"* field.
  - ***Proceed to Keypoint Selection:*** Click *"Done"* to begin keypoint selection.

### Keypoint Selection
  - ***Zoom Functionality:*** Scroll to zoom for more precise keypoint selection.
  - ***Template Features:*** Click to select keypoints on the first image displayed (the template). For the best performance, choose stationary features (sharp corners, distinct markings, etc.) that are visible in all of the selected images and spread out in 3D space.
  - ***Unaligned Image Features:*** Click on the same features you chose for the template, in the exact same order. A reference window showing the template and its selected keypoints is provided.
  - ***Point Deletion:*** Press "delete" on your keyboard to remove the last point you selected.
  - ***Confirmation:*** Press "return" or "enter" on your keyboard once all keypoints are selected; the program will not continue until they are. You cannot undo this.

### Notes
  - Output images are transformed to **match the dimensions of the template image**.
  - If no output folder is selected, output images are exported to the working directory.
  - If the Alignment Manager window is closed without using the *"Done"* button, **the program quits**.
  - If an image display window is closed before all keypoints are selected, **the program quits**.
  - Aligned images are named **"aligned_{original filename}"**.
  - Images may not be displayed at full resolution. Their largest dimension is limited to 1500 pixels to prevent lag during zooming.
  - Output images are exported directly after their keypoints have been selected.


## `superpoint_alignment.py` Usage

`python superpoint_alignment.py`

### Alignment Process
  1. ***Image Selection:*** Select your templates (already-aligned images) and unaligned images, then arrange them in processing order, templates first (see [Alignment Manager GUI](#alignment-manager-gui-1)).
  2. ***Alignment:*** After you click *"Done"*, each unaligned image is processed as follows:
      - ***Feature Detection:*** SuperPoint detects keypoints and descriptors in the downscaled image (see `scale`). After alignment, the keypoints are moved by the homography and the descriptors are reused rather than being detected again.
      - ***Feature Matching:*** LightGlue matches the image's keypoints against those of up to `max_comparisons` images immediately preceding it in the processing order. *Matching against several aligned images makes alignment robust to poor matches with any one of them.*
      - ***Homography Transformation:*** All matches are combined into a single set, and a homography is estimated with `cv2.findHomography` (LMEDS). The image is warped into the reference frame of the first template, and the aligned result is used as a comparison image for the images that follow.

### Alignment Manager GUI
  - ***Image Selection:*** Click *"Add Images"* under the *Templates* or *Unaligned* panel and select the corresponding files. Select up to `max_comparisons` templates; if you select none, the first unaligned image becomes the reference. You can add any number of unaligned images. To discard an image, select it and click *"Remove Selected Image"* under its panel.
  - ***Reordering Images:*** In the *Unaligned* and *Templates* panels, drag and drop files into the desired processing order. For the best performance, place the most similar images (e.g., those taken closest together in time) next to each other.
  - ***Output Folder Selection:*** Click *"Select Output Folder"* to choose where aligned images are saved.
  - ***Proceed:*** Click *"Done"* to begin alignment.

### Alignment Config
  - `AlignmentConfig` (in `alignment_config.py`) holds every setting of the SuperPoint pipeline: output naming and export, the compute device, `max_comparisons`, SuperPoint's detection settings (`scale`, keypoint limit, and spacing), and debugging/scoring options. Each field is described in its docstring.
  - To change a setting, edit its default in `alignment_config.py`. Both SuperPoint scripts and the benchmark use these defaults.
  - See [`benchmark_results.ipynb`](./benchmark_results.ipynb) for benchmark findings and the reasoning behind the current defaults.

### Notes
  - Output images are transformed to **match the dimensions of the first image in the processing order**.
  - Images with no matches, fewer than 4 matches, or a failed homography fit are **skipped**.
  - If no output folder is selected, output images are exported to the working directory.
  - If the Alignment Manager window is closed without using the *"Done"* button, **the program quits**.
  - Output images are exported directly after they are aligned (if `export_images` is enabled). **Existing files with the same name in the output folder are overwritten without warning.**


## `superpoint_alignment_batch.py` Usage

`python superpoint_alignment_batch.py`

Aligns many new images at once, using the same process and parameters as `superpoint_alignment.py`. When prompted, select your new images folder and your templates folder.

### Folder Structure
```
New Images Folder/
├── 4a-2026-04-13.JPG
├── 4a-2026-05-02.JPG
└── 4b-2026-04-13.JPG

Templates Folder/
├── 4a_superpoint_aligned/
│   ├── aligned_4a-2026-03-01.JPG
│   └── aligned_4a-2026-03-15.JPG
└── 4b_superpoint_aligned/
    └── ...
```
  - ***Image IDs:*** Name new images `<id>-YYYY-MM-DD`. The ID is everything before the first `-` (e.g., `4a-2026-04-13.JPG` → `4a`).
  - ***Template Folders:*** Create a folder named `<id>_superpoint_aligned` in the templates folder for each ID. New images without one are skipped.
  - ***Template Dates:*** Include a `YYYY-MM-DD` date in every template filename; templates without one are ignored. The most recent `max_comparisons` templates are used.
  - ***Processing Order:*** New images are processed in alphabetical order by filename, so follow the `<id>-YYYY-MM-DD` pattern to keep them chronological.

### Notes
  - Aligned images are exported into their ID's `<id>_superpoint_aligned` folder.
  - If an ID's template folder contains no dated templates, the first new image for that ID becomes the reference.


## Benchmarking

`python benchmark_alignment.py`

Runs the `superpoint_alignment_batch.py` pipeline over a fixed set of test images, varying one `AlignmentConfig` parameter at a time from the defaults, and scores each alignment against its template.
  - ***Setup:*** Place unaligned test images in `unaligned/` and any templates in `templates/`. Set the parameter values to test in `SWEEP_VALUES` at the top of `benchmark_alignment.py`.
  - ***Output:*** Results are written to `benchmark_output/` (`results.csv` and `baseline_config.json`).
  - ***Plots:*** Open `benchmark_results.ipynb` and run all cells to plot each metric against each parameter's values.


## Citations

Automated keypoint detection and matching relies on the <u>[LightGlue](https://github.com/cvg/LightGlue)</u> package (installed at the commit pinned in [`requirements.txt`](./requirements.txt)). The package provides the two models below.
  - ***LightGlue***, the feature matcher proposed by Philipp Lindenberger, Paul-Édouard Sarlin, and Marc Pollefeys in <u>["LightGlue: Local Feature Matching at Light Speed"](https://arxiv.org/abs/2306.13643)</u>.
  - ***SuperPoint***, the feature detector proposed by Daniel DeTone, Tomasz Malisiewicz, and Andrew Rabinovich in <u>["SuperPoint: Self-Supervised Interest Point Detection and Description"](https://arxiv.org/abs/1712.07629)</u>, using <u>[Magic Leap's original pretrained weights](https://github.com/magicleap/SuperPointPretrainedNetwork)</u> and a PyTorch implementation by Paul-Édouard Sarlin, adapted by Rémi Pautrat and Philipp Lindenberger.

LightGlue's code and weights are released under the Apache-2.0 license. **SuperPoint's pretrained weights and inference code follow <u>[Magic Leap's license](https://github.com/magicleap/SuperPointPretrainedNetwork/blob/master/LICENSE)</u>, which is more restrictive.** This repository's [`LICENSE`](./LICENSE) covers its own code, not these dependencies.


BibTeX citation for "LightGlue: Local Feature Matching at Light Speed":
```
@inproceedings{lindenberger2023lightglue,
  author    = {Philipp Lindenberger and
               Paul-Edouard Sarlin and
               Marc Pollefeys},
  title     = {{LightGlue: Local Feature Matching at Light Speed}},
  booktitle = {ICCV},
  year      = {2023}
}
```

BibTeX citation for "SuperPoint: Self-Supervised Interest Point Detection and Description":
```
@inproceedings{detone18superpoint,
  author    = {Daniel DeTone and
               Tomasz Malisiewicz and
               Andrew Rabinovich},
  title     = {SuperPoint: Self-Supervised Interest Point Detection and Description},
  booktitle = {CVPR Deep Learning for Visual SLAM Workshop},
  year      = {2018},
  url       = {http://arxiv.org/abs/1712.07629}
}
```