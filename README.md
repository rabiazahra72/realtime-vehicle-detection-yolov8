# Real-Time Vehicle Detection Pipeline (YOLOv8 + OpenCV)

A real-time computer vision pipeline that detects and tracks vehicles in motorway/traffic video, built to solve a practical Automatic Number Plate Recognition (ANPR) challenge: **high-speed motion blur that breaks traditional edge detection.**

## Overview

Standard edge/contour-based detection fails on fast-moving vehicles because motion blur smears sharp edges into gradients. This pipeline solves that by combining a deblurring step with a modern deep-learning object detector, then benchmarks the whole thing in real time.

**Pipeline flow:**
```
Video Stream → Frame Extraction → Motion Deblurring → YOLOv8 Detection + Tracking → Live FPS Overlay → Output Video
```

## Features

- 🎥 **Real-time frame extraction** from any video file or webcam feed (OpenCV `VideoCapture`)
- 🔧 **Motion deblurring** via a sharpening convolution kernel to restore edge detail lost to fast capture
- 🤖 **YOLOv8 vehicle detection** — identifies cars, motorcycles, buses, and trucks with confidence scores
- 🔁 **Multi-object tracking** — assigns persistent IDs so each vehicle is counted once, not per-frame
- ⚡ **Live FPS benchmarking** — exponentially smoothed FPS overlay to measure real inference speed
- 💾 **Output video export** — saves the fully annotated run to `output_detected.mp4`
- 🖥️ **CPU/GPU auto-detection** — logs which device inference is running on

## Demo

`output_detected.mp4` shows the pipeline running end-to-end: deblurred frames, live bounding boxes, and the FPS/vehicle-count overlay in the top-left corner.

## Tech Stack

| Component | Purpose |
|---|---|
| Python | Core language |
| OpenCV | Video I/O, frame processing, deblurring |
| Ultralytics YOLOv8 | Object detection + tracking |
| PyTorch | Model inference backend |
| NumPy | Kernel math |

## Setup

```bash
git clone https://github.com/<your-username>/realtime-vehicle-detection-yolov8.git
cd realtime-vehicle-detection-yolov8
pip install -r requirements.txt
```

## Usage

1. Place a traffic video in the project folder and name it `motorway_traffic.mp4`
   (or edit `VIDEO_PATH` in the script — set it to `0` to use a live webcam instead).
2. Run the pipeline:
   ```bash
   python Assigment.py
   ```
3. A window opens showing live detection with FPS and vehicle count overlaid. Press `q` to stop.
4. The annotated run is saved automatically to `output_detected.mp4`.

## How It Works

1. **Frame extraction** — `cap.read()` pulls frames sequentially from the video stream.
2. **Deblurring** — a 3×3 sharpening kernel (`[[-1,-1,-1],[-1,9,-1],[-1,-1,-1]]`) amplifies high-frequency edge detail smeared by motion blur.
3. **Detection + tracking** — `model.track()` runs YOLOv8n on each deblurred frame, filtered to vehicle classes only, with persistent object IDs across frames.
4. **FPS overlay** — frame-to-frame timing is smoothed (exponential moving average) and rendered directly on the video.

## Possible Extensions

- Swap the sharpening kernel for a true deconvolution-based deblur (Wiener / Richardson-Lucy)
- Add license-plate OCR (e.g. EasyOCR) on detected vehicle regions for full ANPR
- Deploy on GPU for higher throughput (currently benchmarked on CPU)

## Author

Built as part of an advanced Computer Vision & Real-Time Video Processing assignment.
