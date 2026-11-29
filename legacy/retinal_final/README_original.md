# Explainable Retinal Age Analysis Platform

[![FastAPI](https://img.shields.io/badge/FastAPI-0.111.0-009688.svg?style=flat&logo=FastAPI)](https://fastapi.tiangolo.com)
[![Next.js](https://img.shields.io/badge/Next.js-14.2.4-000000.svg?style=flat&logo=Next.js)](https://nextjs.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-RETFound_MAE-EE4C2C.svg?style=flat&logo=PyTorch)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

An enterprise-grade, recruiter-ready AI application for **Retinal Age Gap (RAG) quantification, Transformer-based explainability, and microvascular biomarker analysis** built around the **RETFound Large Vision Transformer model**.

---

## Executive Summary & Clinical Rationale

Retinal microvasculature provides a unique non-invasive window into systemic aging and cardiovascular health. The **Retinal Age Gap (RAG)** represents the discrepancy between biological retinal age (predicted via deep learning) and chronological age:

$$\text{RAG} = \text{Predicted Retinal Age} - \text{Chronological Age}$$

An elevated RAG indicates accelerated microvascular aging and correlates with increased risks for cardiovascular diseases, metabolic disorders, and systemic mortality.

This platform transforms original research models into a deployable, scalable microservice architecture. It executes an end-to-end multimodal pipeline:

$$\text{Retinal Photo} \xrightarrow{} \text{Preprocessing} \xrightarrow{} \text{RETFound ViT} \xrightarrow{} \text{Age \& RAG} \xrightarrow{} \text{GradCAM} \xrightarrow{} \text{Vascular Biomarkers} \xrightarrow{} \text{PDF Report}$$

---

## Architectural Highlights & Key Features

- **Unified Inference Pipeline (`POST /api/v1/analyze`)**: Executes image preprocessing, RETFound inference, GradCAM attention map computation, and Frangi vessel biomarker extraction in **a single pass** without redundant I/O.
- **Inference Engine Abstraction (`BaseInferenceEngine`)**: Pluggable hierarchy (`RetFoundInferenceEngine`, `DemoInferenceEngine`). Automatically detects model weights (`.pth`) placed in `backend/models/` or falls back seamlessly to `DemoInferenceEngine` without API contract breaks.
- **Stateful Artifact Storage & Instant PDF Generation (`POST /api/v1/report/{analysis_id}`)**: Generates a standard **UUID4** `analysis_id`, caches computed visual overlays & metrics to `backend/app/storage/artifacts/`, allowing instantaneous PDF report generation without re-running model inference.
- **Quantitative Vascular Biomarkers**: Extracts 6 microvascular parameters: *Vessel Density, Total Vessel Length, Branching Points Count, Fractal Dimension, Vascular Tortuosity, and Average Vessel Thickness*.
- **Modern Next.js Dashboard**: Responsive single-page application with drag-and-drop upload, animated processing stage telemetry, interactive visual overlay tabs, and PDF report downloading.

---

## System Architecture

```
[ Retinal Fundus Photo ]
           │
           ▼
┌─────────────────────────────────────────────────────────────┐
│                   Next.js Frontend (App Router)            │
│       (NEXT_PUBLIC_API_URL: http://localhost:8000)          │
└──────────────────────────────┬──────────────────────────────┘
                               │ Multipart Upload (POST /api/v1/analyze)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                 FastAPI Microservice Backend                │
│ ┌─────────────────────────────────────────────────────────┐ │
│ │             AnalysisService (Pipeline Coordinator)       │ │
│ └─────┬──────────────┬──────────────┬──────────────┬──────┘ │
│       │              │              │              │        │
│       ▼              ▼              ▼              ▼        │
│ ┌───────────┐  ┌───────────┐  ┌───────────┐  ┌───────────┐ │
│ │ Preprocess│  │ Inference │  │  GradCAM  │  │ Biomarkers│ │
│ │  Service  │  │  Engine   │  │  Service  │  │  Service  │ │
│ └───────────┘  └─────┬─────┘  └───────────┘  └───────────┘ │
│                      │                                      │
│             ┌────────┴────────┐                             │
│             ▼                 ▼                             │
│     [ RetFoundEngine ] [ DemoEngine ]                       │
└──────────────────────┬──────────────────────────────────────┘
                       │ Artifact Storage (storage/artifacts/<uuid>/)
                       ▼
┌─────────────────────────────────────────────────────────────┐
│            ReportService (ReportLab PDF Generation)         │
│          POST /api/v1/report/{analysis_id} -> PDF           │
└─────────────────────────────────────────────────────────────┘
```

---

## Directory Structure

```
Retinal-Age-Gap/
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── v1/                   # REST Endpoints (/health, /analyze, /report)
│   │   ├── services/                 # Core Business & Pipeline Orchestration Services
│   │   ├── ml/                       # RETFound Architecture & Preprocessing Routines
│   │   ├── explainability/           # Transformer Joint Attention & GradCAM Overlays
│   │   ├── biomarkers/               # Frangi Segmentation & 6 Vascular Biomarkers
│   │   ├── storage/                  # Local Uploads, Artifacts, & PDF Reports
│   │   ├── schemas/                  # Pydantic Data Contracts & Telemetry Specs
│   │   ├── core/                     # App Configuration (.env), Logging, & Errors
│   │   └── main.py                   # FastAPI Initialization & CORS Middleware
│   ├── logs/                         # App Logging Output (app.log)
│   ├── models/                       # Path reserved for retfound_large_best.pth weights
│   ├── .env.example                  # Backend Environment Variable Template
│   └── requirements.txt              # FastAPI, PyTorch, OpenCV, ReportLab, etc.
├── frontend/                         # Next.js Single-Page Application
│   ├── src/
│   │   ├── app/                      # App Router (Globals, Layout, Page)
│   │   ├── components/               # Navbar, Upload, Processing, Dashboard
│   │   └── lib/                      # API Client & Data Interfaces
│   └── package.json
├── training/                         # Model Training & Benchmark Scripts
├── notebooks/                        # Original Data Preprocessing Jupyter Notebooks
├── outputs/                          # Reference Demonstrations & Figures
├── tests/                            # Pytest Test Suite
├── README.md                         # Production Documentation
└── LICENSE                           # MIT License
```

---

## Quickstart & Installation Guide

### Prerequisites
- **Python 3.10+**
- **Node.js 18+** & `npm`

### 1. Backend Setup (FastAPI)

```bash
cd backend

# Create & activate virtual environment (optional)
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env

# Start FastAPI server (Runs on http://localhost:8000)
python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```

Verify backend health:
```bash
curl http://localhost:8000/api/v1/health
```

### 2. Frontend Setup (Next.js)

```bash
cd frontend

# Install npm packages
npm install

# Copy frontend environment template
cp .env.local.example .env.local

# Start Next.js development server (Runs on http://localhost:3000)
npm run dev
```

Open `http://localhost:3000` in your web browser.

---

## Model Deployment Guide (.pth Weights)

The platform is designed to operate seamlessly in **Demo Mode** using `DemoInferenceEngine` when model weights are not present.

When your trained weights file (`retfound_large_best.pth`) becomes available:

1. Place `retfound_large_best.pth` inside `backend/models/`:
   ```
   backend/models/retfound_large_best.pth
   ```
2. Update `.env`:
   ```env
   DEMO_MODE_ENABLED=False
   MODEL_PATH="models/retfound_large_best.pth"
   ```
3. Restart the FastAPI server. The `InferenceEngineFactory` will automatically instantiate `RetFoundInferenceEngine` and perform real PyTorch Vision Transformer inference!

---

## API Contract Specifications

### `GET /api/v1/health`
Returns system health, active inference engine name, and hardware device.

### `POST /api/v1/analyze`
**Headers**: `Content-Type: multipart/form-data`  
**Parameters**:
- `file`: Retinal fundus image (JPEG/PNG)
- `chronological_age`: Optional patient age float (e.g. `45.0`)

**Sample Response**:
```json
{
  "analysis_id": "550e8400-e29b-41d4-a716-446655440000",
  "processing": {
    "model": "RETFound Large (PyTorch)",
    "device": "cpu",
    "processing_time_ms": 680.4,
    "timestamp": "2026-07-26T20:30:00Z"
  },
  "patient_info": { "chronological_age": 45.0 },
  "prediction": {
    "predicted_age": 50.4,
    "retinal_age_gap": 5.4,
    "confidence": 0.94
  },
  "risk_summary": {
    "level": "Moderate Risk",
    "description": "Retinal age gap is moderately elevated (+5.4 yrs).",
    "color": "#e67e22"
  },
  "gradcam": {
    "overlay_image_base64": "data:image/jpeg;base64,..."
  },
  "biomarkers": {
    "overlay_image_base64": "data:image/jpeg;base64,...",
    "vessel_density": 0.142,
    "vessel_length": 8450.0,
    "branching_points": 342,
    "fractal_dimension": 1.45,
    "tortuosity": 1.18,
    "avg_thickness": 3.24
  }
}
```

### `POST /api/v1/report/{analysis_id}`
Returns downloadable PDF binary stream (`application/pdf`) generated from stored analysis artifacts.

---

## Running Test Suite

Run backend automated tests with Pytest:

```bash
python -m pytest tests/
```

---

## Future Roadmap & Scaling

- **Batch Processing Endpoint (`POST /api/v1/analyze/batch`)**: Parallelized GPU batch inference for bulk clinical dataset processing.
- **Docker Containerization**: Multi-stage `Dockerfile` and `docker-compose.yml` configuration for zero-dependency container deployment.
- **DICOM Image Format Ingestion**: Direct integration with hospital PACS and DICOM medical imaging standards.

---

## Citation & References

```bibtex
@article{retfound2023,
  title={A foundation model for generalizable disease detection from retinal images},
  author={Zhou, Yukun and et al.},
  journal={Nature},
  volume={622},
  pages={156--163},
  year={2023}
}
```

---

## License

Distributed under the MIT License. See `LICENSE` for details.
