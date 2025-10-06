# 🧩 GPU‑Accelerated Image Stitching — `gpupanorama`

**Tech Stack:** C++ • CUDA • OpenCV • CMake • Python CLI (Colab‑ready)

---

## 🚀 Overview

This project implements a **GPU‑accelerated image stitching pipeline** capable of merging overlapping images (like panoramas) using CUDA and OpenCV.  
It demonstrates performance gains of GPU‑based feature matching and includes a CPU fallback and visualization tools for inlier matches.

The project is fully Colab‑ready — no local CUDA setup required.

---

## 🧠 Features

| Feature | Description |
|----------|-------------|
| ⚡ **GPU Acceleration** | Custom CUDA brute‑force matcher for ORB descriptors |
| 🧩 **CPU Baseline** | ORB + BFMatcher + RANSAC implemented in C++ |
| 🖼 **Visualization** | Generates `matches.jpg` highlighting inlier matches |
| 💻 **CLI Wrapper** | Unified Python script `run_stitch.py` with CPU/GPU modes |
| ☁️ **Colab Ready** | Fully builds and runs in Google Colab with one click |
| 💾 **Drive Integration** | Automatically saves stitched results to Google Drive |

---

## ⚙️ Build & Run (Colab)

### 1️⃣ Environment Setup
```bash
!sudo apt-get update -qq
!sudo apt-get install -y -qq build-essential cmake libopencv-dev curl
```

### 2️⃣ Download Project Images
```bash
!wget -q -O data/box.png https://raw.githubusercontent.com/opencv/opencv/master/samples/data/box.png
!wget -q -O data/box_in_scene.png https://raw.githubusercontent.com/opencv/opencv/master/samples/data/box_in_scene.png
```

### 3️⃣ Build
```bash
!cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
!cmake --build build -j
```

### 4️⃣ Run (CPU mode)
```bash
!python run_stitch.py --mode cpu --left data/box.png --right data/box_in_scene.png --vis --out pano_cpu_demo
```

### 5️⃣ Run (GPU mode)
```bash
!python run_stitch.py --mode gpu --left data/box.png --right data/box_in_scene.png --vis --out pano_gpu_demo
```

---

## 🧰 CLI Usage

| Argument | Description |
|-----------|-------------|
| `--mode` | `cpu` or `gpu` |
| `--left` | Path to left image |
| `--right` | Path to right image |
| `--vis` | Also save `matches.jpg` |
| `--out` | Output file prefix |

**Example:**
```bash
python run_stitch.py --mode cpu --left data/box.png --right data/box_in_scene.png --vis --out panorama_result
```

---

## 🖼 Output Files

| File | Description |
|------|--------------|
| `pano_cpu.jpg` | CPU panorama output |
| `pano.jpg` | GPU panorama output |
| `matches.jpg` | Visualized inlier matches |
| `pano_cpu_demo.jpg` / `pano_gpu_demo.jpg` | CLI demo outputs |

---

## ☁️ Save to Google Drive

```python
from google.colab import drive
drive.mount('/content/drive')

!mkdir -p /content/drive/MyDrive/Projects/gpupanorama
!cp -r /content/gpupanorama/* /content/drive/MyDrive/Projects/gpupanorama/
!ls -R /content/drive/MyDrive/Projects/gpupanorama | head -n 100
```

After this, you can find the project under:
> **My Drive → Projects → gpupanorama**

---

## 💡 Notes

- If GPU build fails (rarely), fallback to CPU mode using `--mode cpu`.
- Works with OpenCV ≥ 4.5 and CUDA ≥ 11.0.
- To use your own images, upload them to `/content/gpupanorama/data/` and pass custom paths to `--left` and `--right`.

---
