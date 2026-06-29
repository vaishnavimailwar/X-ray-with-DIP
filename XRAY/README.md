# OsteoScan — X-Ray Fracture Detection System

## Quick Start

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
Open `index.html` in your browser — or serve it:
```bash
python -m http.server 8080
# Then visit http://localhost:8080
```

---

## Project Structure
```
xray_app/
├── app1.py         ← Flask API + image processing pipeline
├── index.html      ← Full frontend UI
├── uploads/        ← Temporary upload storage
├── results/        ← Analysis results
└── history.json    ← Analysis history log
```

---

## Processing Pipeline

| Step | Operation | Purpose |
|------|-----------|---------|
| 1 | Image Acquisition | Load uploaded JPG/PNG |
| 2 | Grayscale | Convert to single channel |
| 3 | CLAHE | Contrast-limited adaptive histogram equalization |
| 4 | Gaussian Blur | Noise reduction (5×5 kernel, σ=1.5) |
| 5 | Canny | Edge detection (auto-threshold via Otsu) |
| 6 | Morphology | Dilation + closing to enhance crack regions |
| 7 | Feature Extraction | Contour analysis, Hough lines, gradient stats |
| 8 | Classification | Weighted rule-based scoring → Fracture / No Fracture |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/api/analyze` | Upload & analyze image (`multipart/form-data`, field: `file`) |
| GET | `/api/history` | Get last 20 analysis results |
| GET | `/api/health` | Server health check |

## Features Extracted

- **Edge Density** — ratio of edge pixels to total pixels
- **Long Thin Contours** — elongated irregular shapes (fracture-like)
- **Oblique Lines** — Hough lines at 15°–75° (fracture angle)
- **Gradient CV** — coefficient of variation of gradient magnitude (intensity discontinuities)
- **Bone Intensity Std** — standard deviation within bone tissue region

## Disclaimer
Educational prototype only. Not a medical device. Do not use for clinical diagnosis.
