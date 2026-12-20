r"""
Exact 25-Feature Extractor for the Trained Logistic Regression Model.

Takes any raw BGR skin lesion image, runs `preprocess_lesions.preprocess_image()`,
and extracts the exact 25 mathematical features in the same order and formulas
used to train `D:\fractal project\process\results\logistic_model.joblib`.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

LOCAL_DIR = Path(__file__).resolve().parent
CONVERT_DIR = LOCAL_DIR.parent / "Convert Image"
if str(LOCAL_DIR) not in sys.path:
    sys.path.insert(0, str(LOCAL_DIR))
elif str(CONVERT_DIR) not in sys.path and not (LOCAL_DIR / "preprocess_lesions.py").exists():
    sys.path.insert(0, str(CONVERT_DIR))

from preprocess_lesions import preprocess_image  # noqa: E402

BOX_FINE = (32, 16, 8, 4, 2)

SELECTED_25_FEATURES: List[str] = [
    "Di_S",
    "Lac_8",
    "Lac_16",
    "Asym_Mean",
    "Circularity",
    "Border_Grad_Mean",
    "Border_Grad_Std",
    "Rim_std_b",
    "Ring_db",
    "Ring_da",
    "Ring_dE",
    "GLCM_gray_Homog",
    "GLCM_gray_Contrast",
    "R_mean",
    "R_std",
    "G_mean",
    "G_std",
    "B_mean",
    "B_std",
    "L_mean",
    "L_std",
    "a_std",
    "S_mean",
    "Entropy_L",
    "DeltaE_skin",
]


def _roi_dbc(channel_u8: np.ndarray, lesion_mask: np.ndarray, box_sizes: Sequence[int] = BOX_FINE) -> float:
    h, w = channel_u8.shape[:2]
    m_size = float(max(h, w))
    ch_f = channel_u8.astype(np.float64)
    fg = lesion_mask > 0

    inv_s_logs, n_logs = [], []
    for s in box_sizes:
        if h % s != 0 or w % s != 0:
            continue
        delta_g = (256.0 * s) / m_size
        g_blocks = ch_f.reshape(h // s, s, w // s, s)
        m_blocks = fg.reshape(h // s, s, w // s, s).any(axis=(1, 3))
        if not np.any(m_blocks):
            continue
        n_boxes = (
            np.floor(g_blocks.max(axis=(1, 3)) / delta_g)
            - np.floor(g_blocks.min(axis=(1, 3)) / delta_g)
            + 1.0
        )
        total_n = float(n_boxes[m_blocks].sum())
        if total_n > 0:
            inv_s_logs.append(np.log10(1.0 / s))
            n_logs.append(np.log10(total_n))
    if len(inv_s_logs) < 2:
        return 0.0
    return float(np.polyfit(inv_s_logs, n_logs, 1)[0])


def _roi_lacunarity(channel_u8: np.ndarray, lesion_mask: np.ndarray, box_size: int) -> float:
    h, w = channel_u8.shape[:2]
    fg = lesion_mask > 0
    ch_f = 255.0 - channel_u8.astype(np.float64)
    g_blocks = ch_f.reshape(h // box_size, box_size, w // box_size, box_size)
    m_blocks = fg.reshape(h // box_size, box_size, w // box_size, box_size).any(axis=(1, 3))
    if int(np.count_nonzero(m_blocks)) < 2:
        return 1.0
    masses = g_blocks.mean(axis=(1, 3))[m_blocks]
    mean_m = float(masses.mean())
    if mean_m < 1e-6:
        return 1.0
    return float(masses.var() / (mean_m * mean_m) + 1.0)


def _shannon_entropy(values: np.ndarray, bins: int = 32) -> float:
    if values.size == 0:
        return 0.0
    hist, _ = np.histogram(values, bins=bins, range=(0, 256))
    probs = hist[hist > 0].astype(np.float64) / float(values.size)
    return float(-np.sum(probs * np.log2(probs)))


def _compute_shape_and_asymmetry(closed_img: np.ndarray) -> Tuple[float, float]:
    contours, _ = cv2.findContours(closed_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return 0.0, 0.0

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    perim = float(cv2.arcLength(cnt, True))
    circularity = (4.0 * math.pi * area / (perim * perim)) if perim > 1e-6 else 0.0

    angle = 0.0
    if len(cnt) >= 5:
        (cx, cy), _, ell_angle = cv2.fitEllipse(cnt)
        angle = ell_angle - 90.0
    else:
        M = cv2.moments(cnt)
        cx = M["m10"] / M["m00"] if M["m00"] > 0 else closed_img.shape[1] / 2.0
        cy = M["m01"] / M["m00"] if M["m00"] > 0 else closed_img.shape[0] / 2.0

    h, w = closed_img.shape
    rot_mat = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    rot_mask = cv2.warpAffine(closed_img, rot_mat, (w, h), flags=cv2.INTER_NEAREST)

    ys, xs = np.where(rot_mask > 0)
    if ys.size < 10:
        return 0.0, circularity

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_mask = (rot_mask[y0:y1, x0:x1] > 0).astype(np.uint8)
    crop_area = float(np.count_nonzero(crop_mask))

    asym_h = float(np.count_nonzero(cv2.bitwise_xor(crop_mask, cv2.flip(crop_mask, 1)))) / max(crop_area, 1.0)
    asym_v = float(np.count_nonzero(cv2.bitwise_xor(crop_mask, cv2.flip(crop_mask, 0)))) / max(crop_area, 1.0)
    return 0.5 * (asym_h + asym_v), circularity


def _compute_ring_features(lab_img: np.ndarray, closed_mask: np.ndarray) -> Dict[str, float]:
    roi = (closed_mask > 0).astype(np.uint8)
    if int(np.count_nonzero(roi)) < 20:
        return {"Rim_std_b": 0.0, "Ring_db": 0.0, "Ring_da": 0.0, "Ring_dE": 0.0}

    dist = cv2.distanceTransform(roi, cv2.DIST_L2, 5)
    med_d = float(np.median(dist[roi > 0]))
    core = (roi > 0) & (dist >= med_d)
    rim = (roi > 0) & (dist < med_d)
    if not np.any(core) or not np.any(rim):
        return {"Rim_std_b": 0.0, "Ring_db": 0.0, "Ring_da": 0.0, "Ring_dE": 0.0}

    core_lab = lab_img[core].astype(np.float32)
    rim_lab = lab_img[rim].astype(np.float32)
    core_mean = core_lab.mean(axis=0)
    rim_mean = rim_lab.mean(axis=0)

    return {
        "Rim_std_b": float(rim_lab[:, 2].std()),
        "Ring_db": float(rim_mean[2] - core_mean[2]),
        "Ring_da": float(rim_mean[1] - core_mean[1]),
        "Ring_dE": float(np.linalg.norm(rim_mean - core_mean)),
    }


def _compute_glcm_gray(gray_img: np.ndarray, mask: np.ndarray, levels: int = 32) -> Tuple[float, float]:
    ys, xs = np.where(mask > 0)
    if ys.size < 16:
        return 0.0, 0.0

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_q = np.clip((gray_img[y0:y1, x0:x1].astype(np.int32) * levels) // 256, 0, levels - 1)
    crop_m = mask[y0:y1, x0:x1] > 0

    offsets = ((0, 1), (1, 0), (1, 1), (-1, 1), (0, 2), (2, 0))
    glcm_sum = np.zeros((levels, levels), dtype=np.float64)
    ch, cw = crop_q.shape
    for dy, dx in offsets:
        y_src = slice(max(0, -dy), ch - max(0, dy))
        x_src = slice(max(0, -dx), cw - max(0, dx))
        y_dst = slice(max(0, dy), ch - max(0, -dy))
        x_dst = slice(max(0, dx), cw - max(0, -dx))
        valid = crop_m[y_src, x_src] & crop_m[y_dst, x_dst]
        if not np.any(valid):
            continue
        p = crop_q[y_src, x_src][valid]
        q = crop_q[y_dst, x_dst][valid]
        counts = np.bincount(p * levels + q, minlength=levels * levels).reshape(levels, levels)
        glcm_sum += counts + counts.T

    total = glcm_sum.sum()
    if total <= 0:
        return 0.0, 0.0

    P = glcm_sum / total
    i_idx, j_idx = np.meshgrid(np.arange(levels), np.arange(levels), indexing="ij")
    diff = i_idx - j_idx
    homog = float(np.sum(P / (1.0 + diff ** 2)))
    contrast = float(np.sum(P * (diff ** 2)))
    return homog, contrast


def extract_25_features_and_images(bgr_image: np.ndarray) -> Dict[str, Any]:
    """Run preprocessing + extract exact 25 features + quality diagnostics."""
    prep = preprocess_image(bgr_image)
    bgr_clean = prep["cleaned_bgr"]
    gray_img = prep["grayscale"]
    closed_img = prep["closed"]
    contour_img = prep["contour"]

    lab_img = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2LAB)
    hsv_img = cv2.cvtColor(bgr_clean, cv2.COLOR_BGR2HSV)
    L_ch, a_ch, b_ch = cv2.split(lab_img)
    _, S_ch, _ = cv2.split(hsv_img)
    B_ch, G_ch, R_ch = cv2.split(bgr_clean)

    feats: Dict[str, float] = {}
    feats["Di_S"] = _roi_dbc(S_ch, closed_img, BOX_FINE)
    feats["Lac_8"] = _roi_lacunarity(gray_img, closed_img, 8)
    feats["Lac_16"] = _roi_lacunarity(gray_img, closed_img, 16)

    asym_mean, circularity = _compute_shape_and_asymmetry(closed_img)
    feats["Asym_Mean"] = asym_mean
    feats["Circularity"] = circularity

    gx = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    gmag = cv2.magnitude(gx, gy)
    border_band = cv2.dilate(contour_img, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    feats["Border_Grad_Mean"] = float(gmag[border_band].mean()) if np.any(border_band) else 0.0
    feats["Border_Grad_Std"] = float(gmag[border_band].std()) if np.any(border_band) else 0.0

    feats.update(_compute_ring_features(lab_img, closed_img))

    homog, contrast = _compute_glcm_gray(gray_img, closed_img)
    feats["GLCM_gray_Homog"] = homog
    feats["GLCM_gray_Contrast"] = contrast

    roi = closed_img > 0
    skin = (closed_img == 0) & (L_ch > 25)
    for name, ch in (("R", R_ch), ("G", G_ch), ("B", B_ch), ("L", L_ch)):
        vals = ch[roi]
        feats[f"{name}_mean"] = float(vals.mean()) if vals.size else 0.0
        feats[f"{name}_std"] = float(vals.std()) if vals.size else 0.0

    feats["a_std"] = float(a_ch[roi].std()) if np.any(roi) else 0.0
    feats["S_mean"] = float(S_ch[roi].mean()) if np.any(roi) else 0.0
    feats["Entropy_L"] = _shannon_entropy(L_ch[roi])

    if np.any(roi) and np.any(skin):
        feats["DeltaE_skin"] = float(
            np.linalg.norm(lab_img[roi].astype(np.float32).mean(axis=0) - lab_img[skin].astype(np.float32).mean(axis=0))
        )
    else:
        feats["DeltaE_skin"] = 0.0

    # Quality warning check (including heavy hair detection on raw resized image)
    from preprocess_lesions import resize_image as _resize_sq

    raw_sq_gray = cv2.cvtColor(_resize_sq(bgr_image, (256, 256)), cv2.COLOR_BGR2GRAY)
    bh_h = cv2.morphologyEx(raw_sq_gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1)))
    bh_v = cv2.morphologyEx(raw_sq_gray, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 11)))
    hair_pct = 100.0 * float(np.mean(np.maximum(bh_h, bh_v) >= 20))

    h, w = closed_img.shape
    area_ratio = float(np.count_nonzero(closed_img)) / float(h * w)
    num_labels, _ = cv2.connectedComponents(closed_img, connectivity=8)
    warnings: List[str] = []
    if hair_pct >= 8.0:
        warnings.append(
            f"พบเส้นขนหนาแน่นปกคลุมภาพจำนวนมาก ({hair_pct:.1f}%) ซึ่งบดบังตัวไฝ แนะนำให้ถ่ายใกล้ตัวไฝมากขึ้นหรือปัดเส้นขนออกก่อนถ่าย"
        )
    if area_ratio < 0.015:
        warnings.append("พื้นที่รอยโรคที่ตรวจจับได้มีขนาดเล็กมาก อาจส่งผลต่อความแม่นยำ")
    elif area_ratio > 0.60:
        warnings.append("พื้นที่รอยโรคกินพื้นที่เกิน 60% ของภาพ หรือมีเงาพื้นหลังปะปน")
    if num_labels > 2:
        warnings.append(f"รอยโรคถูกแบ่งออกเป็น {num_labels - 1} ส่วนแยกจากกัน ควรถ่ายภาพให้ชัดและใกล้ขึ้น")

    return {
        "features": {k: feats[k] for k in SELECTED_25_FEATURES},
        "images": prep,
        "warnings": warnings,
        "area_pct": round(area_ratio * 100.0, 2),
    }
