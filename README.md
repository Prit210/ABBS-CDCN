<!-- ---
title: CDCN Face Anti Spoofing
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
--- -->

# CDCN++ Face Anti-Spoofing (ABBS CDNC++)

An end-to-end, multi-face Presentation Attack Detection (PAD) project powered by **CDCN++** (`best_cdcnpp.pth`), based on the CVPR 2020 paper *"Searching Central Difference Convolutional Networks for Face Anti-Spoofing"*.

This repository includes:
- **Training notebooks** on CASIA-FASD (`immada/casia-fasd`) with pretrained PRNet 3D depth supervision and ACER optimization.
- **Standalone FastAPI web application** (`deployment/`) with a dark-mode dashboard, live webcam capture, hybrid face detection, and colorized 3D depth map visualization.
- **Docker & Hugging Face Spaces** deployment configuration.
- **Sample test images** and automated pipeline/benchmarking scripts.

---

## Model & Checkpoint Overview

| Parameter | Value |
|---|---|
| **Architecture** | `CDCNpp` (`Conv2d_cd` + Multi-scale Attention Fusion) |
| **Central Difference ($\theta$)** | `0.7` |
| **Checkpoint** | `deployment/weights/best_cdcnpp.pth` |
| **Trained Epoch** | `2` |
| **Validation Accuracy** | `87.72%` |
| **Default Threshold** | `0.56` |
| **Input Size** | `256 × 256` |
| **Output Depth Map Size** | `32 × 32` |
| **Face Detector** | Hybrid `MTCNN + OpenCV Haar Cascade` (`mtcnn+haar`) |
| **Default Device** | `cpu` |

---

## Project Structure

```text
ABBS CDNC++/
├── README.md
├── Dockerfile                                     # CPU-optimized Docker build (port 7860)
├── .dockerignore
├── requirements.txt                               # Python dependencies (PyTorch CPU, FastAPI, OpenCV)
├── abbs-cdcn-training.ipynb                       # Base CDCN++ training on CASIA-FASD
├── abbs-cdcn-training-prnet.ipynb                 # CDCN++ training with PRNet 3D depth supervision
├── abbs-cdcn-training-prnet-metrics.ipynb         # PRNet-supervised training with extended metrics
├── abbs-cdcn-training-prnet-acer-optimized.ipynb  # PRNet training with split isolation & ACER optimization
├── test_images/                                   # Sample live and spoof face images
│   ├── bs10v1f1 live.png
│   ├── s10v1f119 live.png
│   ├── s10v3f11 spoof.png
│   └── s10v3f110 spoof.png
└── deployment/                                    # Standalone FastAPI web app & inference pipeline
    ├── backend.py                                 # FastAPI server & REST API endpoints
    ├── run_server.py                              # Local server launcher (default port 8001)
    ├── config.json                                # Runtime model & threshold configuration
    ├── test_pipeline.py                           # Automated end-to-end API verification
    ├── benchmark_metrics.py                       # Latency & classification metrics benchmark
    ├── requirements.txt
    ├── System Architecture.png                    # System architecture diagram (+ White Background & .svg)
    ├── models/
    │   └── CDCNs.py                               # CDCN++ and Conv2d_cd definitions
    ├── modules/
    │   ├── detector.py                            # Hybrid MTCNN + OpenCV Haar Cascade detector
    │   ├── mtcnn.py                               # Pure-PyTorch MTCNN (no torchvision C++ dependency)
    │   ├── preprocessor.py                        # Square face crop & tensor normalization
    │   └── inferencer.py                          # CDCN++ depth inference & JET heatmap generation
    ├── weights/
    │   ├── best_cdcnpp.pth                        # Trained CDCN++ model weights
    │   └── mtcnn/                                 # Bundled offline MTCNN weights (pnet, rnet, onet)
    └── static/
        ├── index.html                             # Web dashboard UI
        ├── app.js                                 # Webcam capture, thresholding & canvas rendering
        └── style.css                              # Dashboard styles
```

---

## Key Features

- **Central Difference Convolution (CDC)**: Captures intrinsic spoofing cues and fine-grained surface details with configurable $\theta$ (default `0.7`).
- **Hybrid Multi-Face Detection**: Primary pure-PyTorch **MTCNN** paired with **OpenCV Haar Cascade** fallback using bundled offline weights (`deployment/weights/mtcnn/`), requiring no external downloads.
- **3D Depth Map Reconstruction**: Generates `32 × 32` predicted facial depth maps rendered as colorized JET heatmaps (convex depth for live faces vs. flat/low-response maps for 2D spoof attacks).
- **Interactive Threshold Control**: Real-time decision threshold tuning (`0.00` to `1.00`, default `0.56`) via the web UI or `/api/config`.

---

## Getting Started

### 1. Local Python Setup

Install dependencies from the root `requirements.txt` and launch the server:

```bash
pip install -r requirements.txt
python deployment/run_server.py
```

By default, `run_server.py` serves on **`http://127.0.0.1:8001`** (with Swagger API docs at `http://127.0.0.1:8001/docs`). You can override `--host` and `--port`:

```bash
python deployment/run_server.py --host 0.0.0.0 --port 7860
```

### 2. Local Docker

Build and run the containerized application:

```bash
docker build -t cdcn-anti-spoofing .
docker run -p 7860:7860 cdcn-anti-spoofing
```

Access the app at `http://localhost:7860`.

### 3. Hugging Face Spaces

1. Create a new Space on [Hugging Face Spaces](https://huggingface.co/spaces).
2. Select **Docker** as the Space SDK.
3. Push this repository (or connect your GitHub repository).
4. Hugging Face Spaces will automatically build `Dockerfile` and serve the app on port `7860`.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves the web dashboard (`deployment/static/index.html`). |
| `GET` | `/api/config` | Returns current runtime configuration, checkpoint metadata, and active detector. |
| `POST` | `/api/config` | Updates `theta` and/or `threshold` and persists changes to `deployment/config.json`. |
| `POST` | `/api/predict` | Accepts `{"image_base64": "...", "threshold": 0.56}` and returns detected faces, bounding boxes, liveness scores, verdicts, cropped faces, JET depth maps, and `latency_ms`. |

---

## Testing & Benchmarking

Run the end-to-end API pipeline test:

```bash
python deployment/test_pipeline.py
```

Run stage-by-stage latency, FPS, and optional labeled dataset evaluation (`Accuracy`, `Precision`, `Recall`, `F1`, `APCER`, `BPCER`, `ACER`):

```bash
python deployment/benchmark_metrics.py --iterations 30 --warmup 5
python deployment/benchmark_metrics.py --data-dir path/to/labeled_eval_dir --threshold 0.56
```
