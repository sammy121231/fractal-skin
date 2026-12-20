r"""
FastAPI Skin Cancer Risk Prediction Website (25-Feature Logistic Regression).

Run with:
    python -m uvicorn app:app --app-dir "D:\fractal project\website" --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, List

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from feature_extractor import SELECTED_25_FEATURES, extract_25_features_and_images

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
LOCAL_MODEL = BASE_DIR / "logistic_model.joblib"
MODEL_PATH = LOCAL_MODEL if LOCAL_MODEL.exists() else (BASE_DIR.parent / "process" / "results" / "logistic_model.joblib")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Trained model not found at: {MODEL_PATH}")

bundle = joblib.load(MODEL_PATH)
MODEL = bundle["model"]
MODEL_FEATURES: List[str] = list(bundle["features"])

app = FastAPI(title="Skin Cancer Fractal AI Predictor")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

FEATURE_LABELS_TH: Dict[str, str] = {
    "Di_S": "มิติแฟร็กทัลความอิ่มตัวสี (Di_S)",
    "Lac_8": "ความไม่สม่ำเสมอของเนื้อไฝ 8×8 (Lac_8)",
    "Lac_16": "ความไม่สม่ำเสมอของเนื้อไฝ 16×16 (Lac_16)",
    "Asym_Mean": "ความไม่สมมาตรของรูปทรง (Asymmetry)",
    "Circularity": "ความกลมของขอบแผล (Circularity)",
    "Border_Grad_Mean": "ความคมชัดเฉลี่ยของขอบ (Border Gradient)",
    "Border_Grad_Std": "ความแปรปรวนความคมชัดขอบ (Border Grad Std)",
    "Rim_std_b": "ความแปรปรวนสีน้ำตาลรอบขอบ (Rim_std_b)",
    "Ring_db": "ผลต่างสีน้ำตาลขอบ-กลาง (Ring_db)",
    "Ring_da": "ผลต่างสีแดงขอบ-กลาง (Ring_da)",
    "Ring_dE": "ระยะห่างสีรวมขอบ-กลาง (Ring_dE)",
    "GLCM_gray_Homog": "ความเรียบสม่ำเสมอพื้นผิว (GLCM Homog)",
    "GLCM_gray_Contrast": "ความคมตัดลวดลายพื้นผิว (GLCM Contrast)",
    "R_mean": "ค่าเฉลี่ยสีแดง (R_mean)",
    "R_std": "ความแปรปรวนสีแดง (R_std)",
    "G_mean": "ค่าเฉลี่ยสีเขียว (G_mean)",
    "G_std": "ความแปรปรวนสีเขียว (G_std)",
    "B_mean": "ค่าเฉลี่ยสีน้ำเงิน (B_mean)",
    "B_std": "ความแปรปรวนสีน้ำเงิน (B_std)",
    "L_mean": "ความสว่างเฉลี่ย (L_mean)",
    "L_std": "ความแปรปรวนความสว่าง (L_std)",
    "a_std": "ความแปรปรวนสีแดง LAB (a_std)",
    "S_mean": "ความอิ่มตัวสีเฉลี่ย (S_mean)",
    "Entropy_L": "ความซับซ้อนการกระจายแสง (Entropy_L)",
    "DeltaE_skin": "ความต่างสีไฝเทียบผิวหนัง (DeltaE_skin)",
}


def _encode_png(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise RuntimeError("Failed to encode image.")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _risk_level(prob_pct: float) -> Dict[str, str]:
    if prob_pct >= 75.0:
        return {"level": "high", "title": "ความเสี่ยงสูงมาก (High Risk)", "color": "#ef4444"}
    if prob_pct >= 50.0:
        return {"level": "elevated", "title": "มีความเสี่ยง (Suspected Melanoma)", "color": "#f97316"}
    if prob_pct >= 30.0:
        return {"level": "moderate", "title": "ความเสี่ยงปานกลาง (Borderline)", "color": "#eab308"}
    return {"level": "low", "title": "แนวโน้มไฝปกติ (Low Risk / Benign)", "color": "#22c55e"}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    raw = await file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="ไม่สามารถอ่านไฟล์ภาพได้ กรุณาอัปโหลดไฟล์ .jpg หรือ .png")

    extracted = extract_25_features_and_images(bgr)
    feats: Dict[str, float] = extracted["features"]

    X = np.array([[feats[name] for name in MODEL_FEATURES]], dtype=np.float64)
    prob_cancer = float(MODEL.predict_proba(X)[0, 1])
    cancer_pct = round(prob_cancer * 100.0, 2)
    normal_pct = round((1.0 - prob_cancer) * 100.0, 2)

    # Compute per-feature logit contributions (beta_i * z_i) to explain the prediction
    scaler = MODEL.named_steps["scaler"]
    clf = MODEL.named_steps["clf"]
    z = scaler.transform(X)[0]
    betas = clf.coef_[0]
    contributions = []
    for name, val, z_val, beta in zip(MODEL_FEATURES, X[0], z, betas):
        contrib = float(beta * z_val)
        contributions.append(
            {
                "name": name,
                "label": FEATURE_LABELS_TH.get(name, name),
                "value": round(float(val), 4),
                "contribution": round(contrib, 4),
            }
        )

    top_factors = sorted(contributions, key=lambda x: abs(x["contribution"]), reverse=True)[:6]

    imgs = extracted["images"]
    encoded_imgs: Dict[str, str] = {
        "cleaned": _encode_png(imgs["cleaned_bgr"]),
        "grayscale": _encode_png(imgs["grayscale"]),
        "binary": _encode_png(imgs["binary"]),
        "closed": _encode_png(imgs["closed"]),
        "contour": _encode_png(imgs["contour"]),
        "comparison": _encode_png(imgs["comparison"]),
    }

    return JSONResponse(
        {
            "filename": file.filename,
            "cancer_probability_pct": cancer_pct,
            "normal_probability_pct": normal_pct,
            "risk": _risk_level(cancer_pct),
            "area_pct": extracted["area_pct"],
            "warnings": extracted["warnings"],
            "top_factors": top_factors,
            "all_features": contributions,
            "images": encoded_imgs,
        }
    )
