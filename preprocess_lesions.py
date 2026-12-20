"""
Skin Lesion Image Preprocessing Pipeline for Fractal Dimension Analysis (Db, Di, Dc).

Pipeline steps:
1. Load input skin lesion image (BGR)
2. Resize to 256 x 256 px
3. Remove non-lesion artifacts (hair via multi-angle Black-Hat + Telea inpainting)
4. Convert to Grayscale (preserved for Differential Box Counting, Di)
5. Segment lesion into Binary mask (Gaussian blur + Otsu thresholding + center-weighted
   connected-component filtering to reject background/arm/ruler artifacts)
6. Apply Morphological Closing -> Closed Binary (for Dc)
7. Extract 1-px Contour -> Contour image (for Standard Box Counting, Db)
8. Save outputs into separate folders + 4-panel comparison image
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class PreprocessConfig:
    target_size: Tuple[int, int] = (256, 256)
    hair_kernel_length: int = 11
    hair_threshold: int = 18
    inpaint_radius: int = 3
    blur_ksize: int = 5
    closing_ksize: int = 7
    min_lesion_area: int = 25
    fill_holes: bool = True


def resize_image(image: np.ndarray, target_size: Tuple[int, int] = (256, 256)) -> np.ndarray:
    """
    Center-crop strongly non-square images (e.g., 9:16 phone photos) to square
    so the lesion is not squashed, then resize to target_size (width, height).
    """
    h, w = image.shape[:2]
    if max(h, w) / float(max(min(h, w), 1)) > 1.45:
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        image = image[y0 : y0 + side, x0 : x0 + side]
        h, w = image.shape[:2]

    tw, th = target_size
    if (w, h) == (tw, th):
        return image.copy()
    interp = cv2.INTER_AREA if (w > tw or h > th) else cv2.INTER_LINEAR
    return cv2.resize(image, (tw, th), interpolation=interp)


def _make_line_kernels(length: int, num_angles: int = 8) -> List[np.ndarray]:
    """Create thin 1-pixel line structuring elements across `num_angles` orientations."""
    kernels: List[np.ndarray] = []
    half = length // 2
    for i in range(num_angles):
        theta = np.deg2rad(i * (180.0 / num_angles))
        k = np.zeros((length, length), dtype=np.uint8)
        dx = int(round(half * np.cos(theta)))
        dy = int(round(half * np.sin(theta)))
        cv2.line(k, (half - dx, half - dy), (half + dx, half + dy), 1, thickness=1)
        kernels.append(k)
    return kernels


def remove_hair_and_artifacts(
    bgr_image: np.ndarray,
    kernel_length: int = 11,
    hair_threshold: int = 18,
    inpaint_radius: int = 3,
) -> np.ndarray:
    """
    Remove dark hair (straight or curved) using 8-angle directional Black-Hat
    anisotropy + elongated-component filtering while protecting compact round moles,
    followed by Telea inpainting.
    """
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)

    kernels = _make_line_kernels(kernel_length, num_angles=8)
    bhs = [cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k) for k in kernels]
    bh_max = np.maximum.reduce(bhs)
    bh_min = np.minimum.reduce(bhs)

    # Scale-invariant directional anisotropy across 8 angles
    is_hair = (bh_max >= hair_threshold) & (bh_min.astype(np.float32) < 0.45 * bh_max.astype(np.float32))
    hair_mask = (is_hair.astype(np.uint8)) * 255

    # Keep only elongated or curved thin hair-like components
    contours, _ = cv2.findContours(hair_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    clean_hair_mask = np.zeros_like(hair_mask)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 8:
            continue
        (_, _), (rw, rh), _ = cv2.minAreaRect(cnt)
        short_s = max(min(rw, rh), 1.0)
        long_s = max(rw, rh)
        aspect = long_s / short_s
        fill_ratio = area / max(rw * rh, 1.0)
        # Keep elongated hairs, curved hairs, and large interconnected hair webs
        if area >= 400 or aspect >= 2.0 or fill_ratio < 0.45:
            cv2.drawContours(clean_hair_mask, [cnt], -1, 255, thickness=-1)

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_hair_mask = cv2.dilate(clean_hair_mask, dilate_kernel, iterations=1)

    # Protect genuine round moles (area >= 15 px where bh_min >= 20 in all 8 directions),
    # while NOT protecting tiny 2-4 px hair-crossing intersections.
    raw_blobs = (bh_min >= 20).astype(np.uint8) * 255
    n_b, b_labels, b_stats, _ = cv2.connectedComponentsWithStats(raw_blobs, connectivity=8)
    blob_protect = np.zeros_like(raw_blobs)
    for lid in range(1, n_b):
        if b_stats[lid, cv2.CC_STAT_AREA] >= 15:
            blob_protect[b_labels == lid] = 255
    if np.any(blob_protect):
        blob_protect = cv2.dilate(blob_protect, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        clean_hair_mask[blob_protect > 0] = 0

    if np.any(clean_hair_mask):
        return cv2.inpaint(bgr_image, clean_hair_mask, inpaint_radius, cv2.INPAINT_TELEA)
    return bgr_image.copy()


def _select_lesion_components(
    binary_mask: np.ndarray,
    contrast_map: Optional[np.ndarray] = None,
    min_area: int = 80,
) -> np.ndarray:
    """
    Keep the primary lesion component(s) using contrast, area, and center-proximity
    scoring, while heavily penalizing border-touching artifacts and rejecting faint
    background/hair-shadow fragments whose contrast is much lower than the main mole.
    """
    h, w = binary_mask.shape
    cx, cy = w / 2.0, h / 2.0
    max_dist = np.hypot(cx, cy)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        binary_mask, connectivity=8
    )
    if num_labels <= 1:
        return binary_mask

    candidates: List[Tuple[int, float, int, float, Tuple[float, float]]] = []
    for label_id in range(1, num_labels):
        area = int(stats[label_id, cv2.CC_STAT_AREA])
        if area < min_area:
            continue

        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])

        touches_border = (x == 0) or (y == 0) or (x + bw >= w) or (y + bh >= h)
        if area > 0.75 * h * w:
            continue

        # Reject leftover thin hair-strand components (very low circularity / thin stroke)
        comp_mask = (labels == label_id).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            perim = float(cv2.arcLength(cnts[0], True))
            circularity = (4.0 * np.pi * area / (perim * perim)) if perim > 1e-6 else 0.0
            mean_width = (2.0 * area / perim) if perim > 1e-6 else 0.0
            if area < 2500 and (circularity < 0.28 or mean_width < 3.2):
                continue

        mx, my = float(centroids[label_id][0]), float(centroids[label_id][1])
        dist = np.hypot(mx - cx, my - cy) / max_dist
        center_weight = max(0.05, 1.0 - dist) ** 2
        border_penalty = 0.08 if touches_border else 1.0

        mean_c = float(contrast_map[labels == label_id].mean()) if contrast_map is not None else 100.0
        score = area * (mean_c ** 2) * center_weight * border_penalty
        candidates.append((label_id, score, area, mean_c, (mx, my)))

    if not candidates:
        return np.zeros_like(binary_mask)

    candidates.sort(key=lambda item: item[1], reverse=True)
    primary_id, _, primary_area, primary_c, (px, py) = candidates[0]

    result = np.zeros_like(binary_mask)
    result[labels == primary_id] = 255

    # Keep interior satellite fragments only if they have comparable contrast to the main lesion
    max_satellite_dist = 0.45 * min(h, w)
    for label_id, _, area, mean_c, (mx, my) in candidates[1:]:
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        bw = int(stats[label_id, cv2.CC_STAT_WIDTH])
        bh = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        touches_border = (x == 0) or (y == 0) or (x + bw >= w) or (y + bh >= h)
        if touches_border:
            continue
        if (
            area >= max(min_area, int(0.05 * primary_area))
            and mean_c >= 0.70 * primary_c
            and np.hypot(mx - px, my - py) <= max_satellite_dist
        ):
            result[labels == label_id] = 255

    return result


def _detect_sticker_mask(bgr_image: np.ndarray) -> np.ndarray:
    """
    Detect vivid non-skin clinical marker stickers (green, blue, cyan, neon orange/yellow)
    in HSV space so they do not skew skin baselines or get segmented as lesions.
    """
    hsv = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    cool_sticker = (h >= 32) & (h <= 140) & (s >= 65)
    vivid_warm_sticker = (h >= 12) & (h <= 32) & (s >= 170) & (v >= 180)
    mask = ((cool_sticker | vivid_warm_sticker).astype(np.uint8)) * 255

    # Remove tiny noise and dilate slightly to cover sticker borders
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    clean = np.zeros_like(mask)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= 50:
            clean[labels == label_id] = 255

    if np.any(clean):
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        clean = cv2.dilate(clean, dilate_kernel, iterations=1)
    return clean


def _subtract_linear_plane(ch: np.ndarray, valid_mask: np.ndarray) -> np.ndarray:
    """
    Fit a 2D linear illumination plane (c0 + c1*x + c2*y) to `ch` over `valid_mask`
    and return `ch - plane`. Removes left-to-right / top-to-bottom smartphone room
    lighting gradients completely without eroding large central lesions.
    """
    h, w = ch.shape
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    xs_n = (xs / float(w)) - 0.5
    ys_n = (ys / float(h)) - 0.5

    # Subsample every 4th pixel for ultra-fast least-squares plane fit
    sub = valid_mask[::4, ::4]
    if int(np.count_nonzero(sub)) < 20:
        return ch - float(np.median(ch))

    A = np.column_stack([np.ones(int(sub.sum()), dtype=np.float32), xs_n[::4, ::4][sub], ys_n[::4, ::4][sub]])
    y = ch[::4, ::4][sub]
    coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
    plane = coef[0] + coef[1] * xs_n + coef[2] * ys_n
    return ch - plane


def _compute_lesion_contrast_map(
    gray_image: np.ndarray,
    bgr_image: Optional[np.ndarray],
    blur_ksize: int,
) -> np.ndarray:
    """
    Build an 8-bit lesion contrast map.
    When BGR is available, masks out colored clinical stickers, flattens 2D linear
    lighting gradients (fixes shadowed smartphone photos), and combines CIELAB
    (b*, a*, -L*) with inverted Blue channel and local darkness.
    """
    k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
    if bgr_image is None:
        blurred = cv2.GaussianBlur(gray_image, (k, k), 0)
        return cv2.bitwise_not(blurred)

    sticker_mask = _detect_sticker_mask(bgr_image)
    valid = sticker_mask == 0
    if int(np.count_nonzero(valid)) < 100:
        valid = np.ones(gray_image.shape, dtype=bool)

    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB).astype(np.float32)
    L, a, b = cv2.split(lab)
    B = bgr_image[:, :, 0].astype(np.float32)

    a_smooth = cv2.GaussianBlur(a, (k, k), 0)
    b_smooth = cv2.GaussianBlur(b, (k, k), 0)
    L_smooth = cv2.GaussianBlur(L, (k, k), 0)
    B_smooth = cv2.GaussianBlur(B, (k, k), 0)

    # Flatten 2D linear lighting gradients across the frame (eliminates half-shadowed skin)
    # Fit plane using outer border ring (non-sticker, non-dark-vignette) when possible
    h, w = L.shape
    ring = np.zeros((h, w), dtype=bool)
    ring[:24, :] = True
    ring[-24:, :] = True
    ring[:, :24] = True
    ring[:, -24:] = True
    plane_mask = valid & ring & (L > 35.0)
    if int(np.count_nonzero(plane_mask)) < 80:
        plane_mask = valid & (L > 35.0)

    b_rel = _subtract_linear_plane(b_smooth, plane_mask)
    a_rel = _subtract_linear_plane(a_smooth, plane_mask)
    L_rel = -_subtract_linear_plane(L_smooth, plane_mask)
    B_rel = -_subtract_linear_plane(B_smooth, plane_mask)

    bg_L = cv2.GaussianBlur(L, (51, 51), 0)
    local_dark = np.clip(bg_L - L_smooth, 0.0, None)

    score = (
        1.5 * np.clip(b_rel, 0.0, None)
        + 0.6 * np.clip(a_rel, 0.0, None)
        + 0.6 * np.clip(L_rel, 0.0, None)
        + 0.8 * local_dark
        + 0.6 * np.clip(B_rel, 0.0, None)
    )
    score[sticker_mask > 0] = 0.0
    # Use a minimum dynamic range of 60 so uniform skin lighting noise is not stretched
    scale = max(float(np.max(score)), 60.0)
    return np.clip((score / scale) * 255.0, 0, 255).astype(np.uint8)


def segment_lesion_binary(
    gray_image: np.ndarray,
    blur_ksize: int = 5,
    min_lesion_area: int = 25,
    bgr_image: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Segment the lesion using a color-aware contrast map (when BGR is provided)
    + Otsu's thresholding + primary/satellite lesion component selection.
    """
    contrast_map = _compute_lesion_contrast_map(gray_image, bgr_image, blur_ksize)

    _, otsu_mask = cv2.threshold(
        contrast_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Bridge tiny breaks in faint lesions before component filtering
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    bridged = cv2.morphologyEx(otsu_mask, cv2.MORPH_OPEN, bridge_kernel)

    return _select_lesion_components(bridged, contrast_map=contrast_map, min_area=min_lesion_area)


def close_and_fill_binary(
    binary_mask: np.ndarray,
    closing_ksize: int = 7,
    fill_holes: bool = True,
) -> np.ndarray:
    """
    Apply Morphological Closing and optionally fill internal holes (Closed Binary for Dc).
    When a lesion is fragmented into multiple islands (e.g. regression melanoma),
    uses a larger bridge kernel so the islands unify into a single lesion mask.
    """
    num_labels, _ = cv2.connectedComponents(binary_mask, connectivity=8)
    effective_k = max(closing_ksize, 11) if num_labels > 2 else closing_ksize
    k = effective_k if effective_k % 2 == 1 else effective_k + 1
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    closed = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, close_kernel)

    if not fill_holes:
        return closed

    # Fill internal holes by flood-filling background from (0, 0)
    h, w = closed.shape
    padded = np.zeros((h + 2, w + 2), dtype=np.uint8)
    padded[1:-1, 1:-1] = closed
    flood = padded.copy()
    cv2.floodFill(flood, None, (0, 0), 255)
    holes = cv2.bitwise_not(flood[1:-1, 1:-1])
    return cv2.bitwise_or(closed, holes)


def extract_contour_image(mask: np.ndarray) -> np.ndarray:
    """Extract 1-pixel white external contour on a black canvas (for Db)."""
    contour_canvas = np.zeros_like(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if contours:
        cv2.drawContours(contour_canvas, contours, -1, 255, thickness=1)
    return contour_canvas


def build_comparison_panel(
    original: np.ndarray,
    grayscale: np.ndarray,
    binary: np.ndarray,
    closed: np.ndarray,
    contour: np.ndarray,
) -> np.ndarray:
    """Create a labeled 5-panel horizontal comparison image starting with the original."""
    panels = [
        ("1. Original", original),
        ("2. Grayscale", grayscale),
        ("3. Binary", binary),
        ("4. Closed Binary", closed),
        ("5. Contour", contour),
    ]
    labeled: List[np.ndarray] = []
    header_h = 28

    for title, img in panels:
        bgr = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        canvas = np.zeros((img.shape[0] + header_h, img.shape[1], 3), dtype=np.uint8)
        canvas[:header_h, :] = (30, 30, 30)
        canvas[header_h:, :] = bgr
        cv2.putText(
            canvas,
            title,
            (8, 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        labeled.append(canvas)

    return np.hstack(labeled)


def preprocess_image(
    bgr_image: np.ndarray,
    config: Optional[PreprocessConfig] = None,
) -> Dict[str, np.ndarray]:
    """
    Run the full preprocessing pipeline on a single BGR image.

    Returns a dictionary with keys:
      - 'cleaned_bgr'
      - 'grayscale'
      - 'binary'
      - 'closed'
      - 'contour'
      - 'comparison'
    """
    cfg = config or PreprocessConfig()

    resized = resize_image(bgr_image, cfg.target_size)
    cleaned_bgr = remove_hair_and_artifacts(
        resized,
        kernel_length=cfg.hair_kernel_length,
        hair_threshold=cfg.hair_threshold,
        inpaint_radius=cfg.inpaint_radius,
    )
    grayscale = cv2.cvtColor(cleaned_bgr, cv2.COLOR_BGR2GRAY)
    binary = segment_lesion_binary(
        grayscale,
        blur_ksize=cfg.blur_ksize,
        min_lesion_area=cfg.min_lesion_area,
        bgr_image=cleaned_bgr,
    )
    closed = close_and_fill_binary(
        binary,
        closing_ksize=cfg.closing_ksize,
        fill_holes=cfg.fill_holes,
    )
    contour = extract_contour_image(closed)
    comparison = build_comparison_panel(resized, grayscale, binary, closed, contour)

    return {
        "cleaned_bgr": cleaned_bgr,
        "grayscale": grayscale,
        "binary": binary,
        "closed": closed,
        "contour": contour,
        "comparison": comparison,
    }


def save_outputs(
    results: Dict[str, np.ndarray],
    output_dir: Path,
    stem: str,
) -> None:
    """Save grayscale, binary, closed, contour, and comparison images into separate folders."""
    folders = ("grayscale", "binary", "closed", "contour", "comparison")
    for folder in folders:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)
        suffix = "_compare.png" if folder == "comparison" else ".png"
        cv2.imwrite(str(output_dir / folder / f"{stem}{suffix}"), results[folder])


def process_path(
    input_path: Path,
    output_dir: Path,
    config: Optional[PreprocessConfig] = None,
) -> int:
    """Process a single image file or all supported images in a directory."""
    if input_path.is_file():
        files = [input_path]
    elif input_path.is_dir():
        files = sorted(
            p for p in input_path.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
        )
    else:
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    processed = 0
    for img_path in files:
        bgr = cv2.imread(str(img_path))
        if bgr is None:
            print(f"[SKIP] Unable to read image: {img_path}")
            continue
        results = preprocess_image(bgr, config=config)
        save_outputs(results, output_dir, img_path.stem)
        processed += 1

    print(f"Done: processed {processed}/{len(files)} image(s) -> {output_dir}")
    return processed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess skin lesion images (256x256, hair removal, grayscale, binary, closed, contour)."
    )
    parser.add_argument(
        "--input",
        "-i",
        type=Path,
        required=True,
        help="Path to an input image or folder of images.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=Path,
        default=Path("output"),
        help="Output root directory (default: ./output).",
    )
    parser.add_argument(
        "--closing-ksize",
        type=int,
        default=7,
        help="Morphological closing kernel size (default: 7).",
    )
    parser.add_argument(
        "--hair-threshold",
        type=int,
        default=15,
        help="Black-Hat threshold for hair detection (default: 15).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = PreprocessConfig(
        closing_ksize=args.closing_ksize,
        hair_threshold=args.hair_threshold,
    )
    process_path(args.input, args.output, config=cfg)


if __name__ == "__main__":
    main()
