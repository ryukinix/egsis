import numpy as np
from scipy.ndimage import binary_dilation
from skimage.segmentation import find_boundaries


def _check_if_they_are_binarized(y_true: np.ndarray, y_pred: np.ndarray):
    set_of_binary = {0, 1}
    set_of_values = np.unique(np.concatenate([y_true, y_pred]))
    if any(value not in set_of_binary for value in set_of_values):
        raise ValueError("such metric cannot be used in non-binary labels")


def pixel_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    equal_pixels = (y_true == y_pred).sum()
    total = y_true.size
    acc = equal_pixels / total
    return acc


def iou(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _check_if_they_are_binarized(y_true, y_pred)
    intersection = y_true & y_pred
    union = y_true | y_pred
    return intersection.sum() / union.sum()


def f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    _check_if_they_are_binarized(y_true, y_pred)
    intersection = y_true & y_pred
    total_size = y_true.sum() + y_pred.sum()
    return (2 * intersection.sum()) / total_size


def err(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """This function calculates the error rate, also known as the
     mis-segmentation rate, between the true and predicted values.

    Parameters
    ---------
    y_true : np.ndarray
        The ground truth binary labels. The binary label indicates
        whether each pixel is within the region of interest (ROI) or
        not.
    y_pred : np.ndarray:
        The predicted binary labels. The binary label indicates
        whether each pixel is predicted to be within the ROI or not.

    Returns
    -------
    err : float

    The mis-segmentation rate. This is calculated as the number of
    mis-segmented pixels (false-positives and false-negatives) divided
    by the total number of pixels in the ROI.
    """
    union = (y_true | y_pred)
    intersection = (y_true & y_pred)
    mis_segmentation = (union - intersection).sum()
    w, h = y_true.shape
    roi = w * h
    return mis_segmentation / roi


def recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = (y_true & y_pred).sum()
    fn = ((y_true | y_pred) - y_pred).sum()
    return tp / (tp + fn)


def precision(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tp = (y_true & y_pred).sum()
    fp = ((y_true | y_pred) - y_true).sum()
    return tp / (tp + fp)


def boundary_band_mask(y_true: np.ndarray, band_px: int = 3) -> np.ndarray:
    """Return boolean mask of pixels within `band_px` pixels of the ground-truth contour."""
    _check_if_they_are_binarized(y_true, y_true)
    contour = find_boundaries(y_true.astype(np.uint8), mode="thick")
    if band_px <= 1:
        return contour
    return binary_dilation(contour, iterations=band_px - 1)


def boundary_error_rate(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    band_px: int = 3,
) -> float:
    """Fraction of misclassified pixels strictly inside the contour band."""
    _check_if_they_are_binarized(y_true, y_pred)
    band = boundary_band_mask(y_true, band_px=band_px)
    total = int(band.sum())
    if total == 0:
        return 0.0
    errors = int((y_true[band] != y_pred[band]).sum())
    return errors / total


def boundary_iou(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    band_px: int = 3,
) -> float:
    """IoU restricted to pixels inside the ground-truth contour band."""
    _check_if_they_are_binarized(y_true, y_pred)
    band = boundary_band_mask(y_true, band_px=band_px)
    gt = y_true[band].astype(bool)
    pr = y_pred[band].astype(bool)
    union = int((gt | pr).sum())
    if union == 0:
        return 1.0
    return int((gt & pr).sum()) / union


def boundary_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    band_px: int = 3,
) -> float:
    """F1 score restricted to pixels inside the ground-truth contour band."""
    _check_if_they_are_binarized(y_true, y_pred)
    band = boundary_band_mask(y_true, band_px=band_px)
    gt = y_true[band].astype(bool)
    pr = y_pred[band].astype(bool)
    denom = int(gt.sum()) + int(pr.sum())
    if denom == 0:
        return 1.0
    return (2 * int((gt & pr).sum())) / denom
