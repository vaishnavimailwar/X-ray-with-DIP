<div align="center">

# 🦴 OsteoScan
### X-Ray Fracture Detection System

*A computer-vision pipeline that analyzes X-ray images for signs of bone fracture using classical image processing — no deep learning, no GPU required*

[![Python](https://img.shields.io/badge/Python-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-000000?style=flat&logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white)](https://opencv.org/)
[![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat&logo=numpy&logoColor=white)](https://numpy.org/)

</div>

---

## 📌 Overview

**OsteoScan** is a lightweight web-based system that detects potential bone fractures in X-ray images. Instead of relying on heavy deep learning models, it uses a classical image processing pipeline — CLAHE contrast enhancement, edge detection, contour analysis, and Hough line transforms — to extract fracture-indicative features and classify each image as **Fracture** or **No Fracture** using weighted rule-based scoring.

This makes it fast, interpretable, and deployable without GPU infrastructure.

---

## ✨ Features

- 🖼️ **Drag-and-drop X-ray upload** with instant analysis
- 🔍 **Multi-stage CV pipeline** — grayscale → CLAHE → blur → edge detection → morphology → feature extraction
- 📐 **Fracture-specific feature engineering** — edge density, contour shape, oblique line detection, gradient variation
- ⚖️ **Transparent rule-based classification** — no black-box predictions, scoring logic is inspectable
- 📊 **Analysis history log** — last 20 scans saved and retrievable via API
- ⚡ **Lightweight & fast** — runs entirely on CPU, no model training or GPU required

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install flask flask-cors opencv-python numpy pillow
```

### 2. Run the Backend

```bash
python app1.py
# Server starts at http://localhost:5050
```

### 3. Open the Frontend

Open `index.html` directly in your browser, or serve it:

```bash
python -m http.server 8080
# Then visit http://localhost:8080
```

---

## 📂 Project Structure

```
xray_app/
├── app1.py         ← Flask API + image processing pipeline
├── index.html      ← Full frontend UI
├── uploads/        ← Temporary upload storage
├── results/        ← Analysis results
└── history.json    ← Analysis history log
```

---

## ⚙️ Processing Pipeline

| Step | Operation | Purpose |
|------|-----------|---------|
| 1 | **Image Acquisition** | Load uploaded JPG/PNG |
| 2 | **Grayscale** | Convert to single channel |
| 3 | **CLAHE** | Contrast-limited adaptive histogram equalization |
| 4 | **Gaussian Blur** | Noise reduction (5×5 kernel, σ=1.5) |
| 5 | **Canny Edge Detection** | Edge detection with auto-threshold via Otsu |
| 6 | **Morphology** | Dilation + closing to enhance crack regions |
| 7 | **Feature Extraction** | Contour analysis, Hough lines, gradient stats |
| 8 | **Classification** | Weighted rule-based scoring → Fracture / No Fracture |

```
   Raw X-Ray → Grayscale → CLAHE → Gaussian Blur
        → Canny Edges → Morphology → Feature Extraction
        → Weighted Scoring → Fracture / No Fracture
```

---

## 🧬 Features Extracted

| Feature | Description |
|---|---|
| **Edge Density** | Ratio of edge pixels to total pixels |
| **Long Thin Contours** | Elongated irregular shapes (fracture-like patterns) |
| **Oblique Lines** | Hough lines detected at 15°–75° (typical fracture angle range) |
| **Gradient CV** | Coefficient of variation of gradient magnitude — captures intensity discontinuities |
| **Bone Intensity Std** | Standard deviation within bone tissue region |

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/analyze` | Upload & analyze image (`multipart/form-data`, field: `file`) |
| `GET` | `/api/history` | Get last 20 analysis results |
| `GET` | `/api/health` | Server health check |

### Example Request

```bash
curl -X POST http://localhost:5050/api/analyze \
  -F "file=@xray_sample.jpg"
```

### Example Response

```json
{
  "result": "Fracture Detected",
  "confidence": 0.82,
  "features": {
    "edge_density": 0.34,
    "oblique_lines": 6,
    "gradient_cv": 1.21
  }
}
```

---

## ⚠️ Disclaimer

This system is built for **educational and research purposes only**. It is **not a certified medical diagnostic tool** and should not be used as a substitute for professional radiological assessment. Always consult a qualified medical professional for actual diagnosis.

---

## 🚧 Future Enhancements

- [ ] Deep learning model (CNN) for improved accuracy
- [ ] Fracture localization with bounding boxes / heatmaps
- [ ] Support for DICOM file format
- [ ] Multi-bone classification (limb, spine, skull, etc.)
- [ ] Confidence calibration & explainability overlay

---

## 👩‍💻 Author

**Vaishnavi Mailwar**
Final Year, B.E. — Computer Science & Engineering
Poojya Doddappa Appa College of Engineering, Kalaburagi 

[![GitHub](https://img.shields.io/badge/GitHub-100000?style=flat&logo=github&logoColor=white)](https://github.com/vaishnavimailwar)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=flat&logo=linkedin&logoColor=white)](https://www.linkedin.com/in/vaishnavi-mailwar-333862331)

---

<div align="center">

⭐ **If you found this project useful, consider giving it a star!**

</div>
