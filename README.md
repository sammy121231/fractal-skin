---
title: Skin Cancer Fractal AI Predictor
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Skin Cancer Fractal AI Predictor

เว็บไซต์วิเคราะห์ความเสี่ยงมะเร็งผิวหนัง (Melanoma) ด้วยเรขาคณิตแฟร็กทัลและสมการ Logistic Regression **25 ตัวแปรคณิตศาสตร์** (`10-Fold CV Accuracy 81.44%, ROC-AUC 0.8980`)

## วิธี Deploy ขึ้น Hugging Face Spaces (เปิดฟรี 24 ชั่วโมง)

1. สมัคร/เข้าสู่ระบบที่ [https://huggingface.co](https://huggingface.co)
2. กด **+ New Space**
   - ตั้งชื่อ Space (เช่น `skin-cancer-fractal-ai`)
   - เลือก **Space SDK**: **Docker** (เลือก Blank)
   - เลือก **Space hardware**: **CPU basic (Free)**
   - เลือก Visibility: **Public** แล้วกด **Create Space**
3. ไปที่แท็บ **Files** $\rightarrow$ **Add file** $\rightarrow$ **Upload files**
4. อัปโหลดไฟล์ทั้งหมดในโฟลเดอร์ `website/` นี้ขึ้นไป:
   - `Dockerfile`
   - `requirements.txt`
   - `README.md`
   - `.dockerignore`
   - `app.py`
   - `feature_extractor.py`
   - `preprocess_lesions.py`
   - `logistic_model.joblib`
   - โฟลเดอร์ `static/index.html` *(ต้องอยู่ในโฟลเดอร์ `static/`)*
5. กด **Commit changes to main** แล้วรอ Build ประมาณ 2–3 นาที จะได้ลิงก์ HTTPS เปิดใช้งานได้ตลอด 24 ชั่วโมง!

> *หมายเหตุ: ระบบนี้พัฒนาเพื่อการศึกษาวิจัยและคัดกรองเบื้องต้นเท่านั้น ไม่สามารถใช้แทนการวินิจฉัยจากแพทย์ผิวหนังได้*
