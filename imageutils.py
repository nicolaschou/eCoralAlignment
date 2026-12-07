"""
Author: Nico Chou

Image utilities and validation functions for loading, processing,
transforming, and exporting images in the alignment pipeline.
"""
from pathlib import Path

import cv2
import numpy as np


def check_shape(arr: np.ndarray, shape: tuple, name: str) -> np.ndarray:
    """Validate the shape of a numpy array (ignore -1)."""
    if not isinstance(arr, np.ndarray):
        raise TypeError(f"{name} must be a numpy array")
    if arr.ndim != len(shape):
        raise ValueError(
            f"{name} must be {len(shape)}D, got {arr.ndim}D"
        )
    for i, (actual, expected) in enumerate(zip(arr.shape, shape)):
        if expected != -1 and actual != expected:
            raise ValueError(
                f"{name} has wrong size in dimension {i}: expected {expected},"
                f" got {actual}; full shape: {arr.shape}"
            )
    return arr


def check_bgr(img: np.ndarray, name: str) -> np.ndarray:
    """Validate that an image is in BGR format."""
    return check_shape(img, (-1, -1, 3), name)


def check_string(string: str, name: str) -> str:
    """Validate that an argument is a string."""
    if not isinstance(string, str):
        raise TypeError(f"{name} must be a string")
    return string


def check_extn(filename: str, name: str) -> str:
    """Validate that a filename ends with an image file extension."""
    allowed = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp")
    if not filename.lower().endswith(allowed):
        raise ValueError(
            f"{name} must have a valid image file extension, got {filename}"
        )
    return filename


class ImageData:
    """
    A container class for storing an image and its associated
    attributes used for alignment.

    Attributes:
        image (np.ndarray | None): The image data as a numpy array
            (BGR). If this object was created with a `path` and no
            `image` was given directly, the array is decoded from disk
            lazily on first access. Defaults to None.
        filename (str | None): The name of the image file. Defaults to
            None.
        keyarea (np.ndarray | None): Rectangular area of interest
            represented as [x1, y1, x2, y2]. Defaults to None.
        kpts (np.ndarray | None): Array of keypoints that were manually
            selected by the user, or that correspond to detected
            features (shape: [N, 2]). Defaults to None.
        desc (np.ndarray | None): Array of descriptors that correspond
            to detected features (shape: [N, 256]). Defaults to None.
    """

    def __init__(
        self,
        image: np.ndarray | None = None,
        filename: str | None = None,
        path: Path | None = None,
        keyarea: np.ndarray | None = None,
        kpts: np.ndarray | None = None,
        desc: np.ndarray | None = None
    ):
        """
        Initialize an ImageData object.

        Args:
            image (np.ndarray, optional): The image data as a numpy
                array (BGR). Defaults to None.
            filename (str, optional): The name of the image file.
                Defaults to None.
            path (Path, optional): Path to decode `image` from on first
                access, if `image` is not given directly. Defaults to
                None.
            keyarea (np.ndarray, optional): Rectangular area of interest
                represented as [x1, y1, x2, y2]. Defaults to None.
            kpts (np.ndarray, optional): Array of keypoints that were
                manually selected by the user, or that correspond to
                detected features (shape: [N, 2]). Defaults to None.
            desc (np.ndarray, optional): Array of descriptors that
                correspond to detected features (shape: [N, 256]).
                Defaults to None.
        """
        self._path = path
        self.image = image
        self.filename = filename
        self.keyarea = keyarea
        self.kpts = kpts
        self.desc = desc

    # Getters and Setters ----------------------------------------------
    @property
    def image(self) -> np.ndarray | None:
        if self._image is None and self._path is not None:
            raw = cv2.imread(str(self._path), cv2.IMREAD_COLOR)
            if raw is None:
                raise OSError(f"Failed to read image: {self._path}")
            self._image = check_bgr(raw, "image")
        return self._image

    @image.setter
    def image(self, value: np.ndarray | None):
        if value is None:
            self._image = None
        else:
            self._image = check_bgr(value, "image")

    @property
    def filename(self) -> str | None:
        return self._filename

    @filename.setter
    def filename(self, value: str | None):
        if value is None:
            self._filename = None
        else:
            value = check_string(value, "filename")
            self._filename = check_extn(value, "filename")

    @property
    def keyarea(self) -> np.ndarray | None:
        return self._keyarea

    @keyarea.setter
    def keyarea(self, value: np.ndarray | None):
        if value is None:
            self._keyarea = None
        else:
            self._keyarea = check_shape(value, (4,), "keyarea")

    @property
    def kpts(self) -> np.ndarray | None:
        return self._kpts

    @kpts.setter
    def kpts(self, value: np.ndarray | None):
        if value is None:
            self._kpts = None
        else:
            self._kpts = check_shape(value, (-1, 2), "kpts")

    @property
    def desc(self) -> np.ndarray | None:
        return self._desc

    @desc.setter
    def desc(self, value: np.ndarray | None):
        if value is None:
            self._desc = None
        else:
            self._desc = check_shape(value, (-1, 256), "desc")

    # Public -----------------------------------------------------------
    def __str__(self):
        """Return the image filename, or an empty string if unset."""
        return self.filename if self.filename is not None else ""

    def release_image(self):
        """
        Drop the decoded `image` to free memory, if it can be reloaded
        from `_path` later. No-op otherwise, since an image built from
        an in-memory array only (e.g. a warped alignment result that
        has not been exported) would be lost for good.
        """
        if self._path is not None:
            self._image = None


# Functions for np.ndarray images --------------------------------------
def scale_image(image: np.ndarray, scale: int | float) -> np.ndarray:
    """
    Return a rescaled version of the given image.

    Args:
        image (np.ndarray): The input image to be resized.
        scale (int | float): The scale factor for resizing. Must be > 0.

    Returns:
        np.ndarray: The resized image as a numpy array.
    """
    # Validate scale
    if not isinstance(scale, (int, float)):
        raise TypeError("scale must be an int or float")
    if scale <= 0:
        raise ValueError("scale must be > 0")

    # Validate image
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a np.ndarray")

    return cv2.resize(image, None, fx=scale, fy=scale)


def rgb_image(image: np.ndarray) -> np.ndarray:
    """
    Convert an image from BGR to RGB color space.

    Args:
        image (np.ndarray): The input image stored in BGR format
            (shape: [H, W, 3]).

    Returns:
        np.ndarray: The converted image in RGB format with the same
        shape as the input.
    """
    image = check_bgr(image, "image")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


# Functions for ImageData objects --------------------------------------
def transform_image(
    image: ImageData,
    template: ImageData,
    keypairs: tuple,
    outlier_protection: bool = True
) -> tuple:
    """
    Applies a homography transformation to an image based on given
    keypoint pairs.

    Args:
        image (ImageData): Source image to transform (must have `.image`
            set).
        template (ImageData): Destination image (must have `.image`
            set).
        keypairs (tuple): A tuple containing two numpy arrays
            (src_points, dst_points).
        outlier_protection (bool, optional): If True (default), uses
            OpenCV's least-median (LMEDS) method. If False, uses
            least-squares.

    Returns:
        tuple[ImageData | None, np.ndarray | None]:
            - `aligned` (ImageData | None): The aligned/transformed
              image, or None if the homography fit failed.
            - `H` (np.ndarray | None): The 3x3 homography matrix used
              to produce it, or None if the fit failed.
    """
    # Validate inputs
    if image.image is None:
        raise ValueError("image.image is None")
    if template.image is None:
        raise ValueError("template.image is None")
    if keypairs is None:
        raise ValueError("keypairs is None")
    if not isinstance(keypairs, tuple):
        raise TypeError("keypairs must be a tuple")
    if len(keypairs) != 2:
        raise ValueError(
            "keypairs must contain exactly two arrays: (src_points, dst_points)"
        )
    
    src_points, dst_points = keypairs
    if src_points is None or dst_points is None:
        raise ValueError("src_points and dst_points must not be None")
    if len(src_points) < 4:
        raise ValueError(
            f"At least 4 point pairs are required to compute a homography; "
            f"got {len(src_points)}"
        )

    # Set method depending on outlier protection
    method = 0
    if outlier_protection:
        method = cv2.LMEDS

    # Compute the homography matrix
    H, _ = cv2.findHomography(keypairs[0], keypairs[1], method=method)

    if H is None:
        return None, None

    # Use the homography matrix to transform the image
    h, w = template.image.shape[:2]
    aligned_raw = cv2.warpPerspective(image.image, H, (w, h))
    aligned = ImageData(aligned_raw)

    return aligned, H


# Long side, in pixels, that images are downscaled to before scoring
SCORE_LONG_SIDE = 1024


def _masked_ncc(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    """Pearson correlation of two images over the `valid` pixels."""
    a = a[valid] - a[valid].mean()
    b = b[valid] - b[valid].mean()
    denom = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / denom) if denom != 0 else float("nan")


def _masked_ssim(a: np.ndarray, b: np.ndarray, valid: np.ndarray) -> float:
    """
    Mean SSIM of two 8-bit images over the `valid` pixels, using the
    standard 11x11 Gaussian window (sigma 1.5) and constants from Wang
    et al. (2004).
    """
    a = a.astype(np.float64)
    b = b.astype(np.float64)

    def blur(img):
        return cv2.GaussianBlur(img, (11, 11), 1.5)

    mu_a, mu_b = blur(a), blur(b)
    var_a = blur(a * a) - mu_a * mu_a
    var_b = blur(b * b) - mu_b * mu_b
    cov = blur(a * b) - mu_a * mu_b

    # Stabilizing constants for a 8-bit images
    c1 = (0.01 * 255) ** 2
    c2 = (0.03 * 255) ** 2

    # Per-pixel SSIM, averaged over the valid region
    ssim_map = (
        (2 * mu_a * mu_b + c1) * (2 * cov + c2)
        / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    )
    return float(ssim_map[valid].mean())


def _gradient_magnitude(img: np.ndarray) -> np.ndarray:
    """Per-pixel edge strength (3x3 Sobel gradient magnitude)."""
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    return cv2.magnitude(gx, gy)


def score_alignment(
    source: ImageData,
    aligned: ImageData,
    template: ImageData,
    H: np.ndarray
) -> dict:
    """
    Score how well an aligned image visually matches its template.

    Both images are converted to grayscale and scaled so their long
    side is SCORE_LONG_SIDE. Scores are computed only where the two
    images overlap.

    Args:
        source (ImageData): The unaligned image `aligned` was warped
            from (only its size is used).
        aligned (ImageData): The aligned image produced from `H`.
        template (ImageData): The destination image `aligned` was
            warped to match.
        H (np.ndarray): The 3x3 homography from transform_image().

    Returns:
        dict: Each score is higher for a better match (1 is perfect).
            - `ssim` (float): Mean structural similarity.
            - `ncc` (float): Normalized cross-correlation of pixel
              intensities.
            - `gradient_ncc` (float): Normalized cross-correlation of
              gradient magnitudes.
    """
    th, tw = template.image.shape[:2]
    sh, sw = source.image.shape[:2]

    # Region of the template frame that `aligned` has pixels for
    valid = cv2.warpPerspective(np.ones((sh, sw), np.uint8), H, (tw, th))

    # Scale to a fixed size for speed and consistent scores
    f = SCORE_LONG_SIDE / max(th, tw)
    size = (round(tw * f), round(th * f))

    def prep(img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)

    a, t = prep(aligned.image), prep(template.image)
    valid = cv2.resize(valid, size, interpolation=cv2.INTER_NEAREST)
    
    # Shrink by the SSIM window
    valid = cv2.erode(
        valid, np.ones((11, 11), np.uint8),
        borderType=cv2.BORDER_CONSTANT, borderValue=0,
    ).astype(bool)

    if not valid.any():
        nan = float("nan")
        return {"ssim": nan, "ncc": nan, "gradient_ncc": nan}

    return {
        "ssim": _masked_ssim(a, t, valid),
        "ncc": _masked_ncc(a, t, valid),
        "gradient_ncc": _masked_ncc(
            _gradient_magnitude(a), _gradient_magnitude(t), valid
        ),
    }


def load_image(path_str: str) -> ImageData:
    """
    Return an ImageData object for an image file on disk.

    The file's existence and extension are validated immediately, but
    its pixel data is not decoded until the returned object's `.image`
    attribute is first accessed.

    Args:
        path_str (str): Path to the image file. Must be a string with a
            supported image file extension.

    Returns:
        ImageData: An image backed by `path_str`, decoded lazily in BGR
        format (shape: [H, W, 3]).
    """
    # Validate the path
    path_str = check_string(path_str, "path_str")
    path_str = check_extn(path_str, "path_str")
    path = Path(path_str)
    if not path.is_file():
        raise FileNotFoundError(f"No such file: {path}")

    return ImageData(filename=path.name, path=path)


def export_image(image: ImageData, out_dir: str | None) -> str | None:
    """
    Save an image to a specified directory, or to the default working
    directory if `out_dir` is None.

    Args:
        image (ImageData): The image to export.
        out_dir (str | None): Directory to save the image in. If None,
            the image is saved in the current working directory.

    On success, the saved file becomes `image`'s backing path, so
    `image.release_image()` can free its data.

    Returns:
        str | None: The full path where the image was saved, or None if
        saving failed.
    """
    # Validate image
    if not isinstance(image, ImageData):
        raise TypeError("image must be an ImageData object")
    if image.image is None:
        raise ValueError("Provided image has not been loaded")
    if image.filename is None:
        raise ValueError("Provided image does not have a filename")

    # Determine save path
    if out_dir is not None:
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        save_path = out_path / image.filename
    else:
        # Save in current working directory
        save_path = Path(image.filename)

    # Attempt to save image
    if cv2.imwrite(str(save_path), image.image):
        image._path = save_path.resolve()
        return str(image._path)
    else:
        return None
