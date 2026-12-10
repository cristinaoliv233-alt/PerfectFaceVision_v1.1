# PerfectFaceVision v1.1

Real-time facial landmark detection, temporary multi-face tracking and a
refined OpenCV HUD using Python, OpenCV and MediaPipe Tasks.

## Features
- Up to 5 faces at once
- 478 facial landmarks per face (with the Face Landmarker model)
- Temporary Face IDs across frames
- Bounding boxes and head-pose estimates
- FPS and live face-count HUD
- Local webcam processing; no image upload or identity recognition

## Setup (Windows / Python 3.11)
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Download `face_landmarker.task` into `models/`.

## Run
```powershell
python main.py
```
Press Q to exit.

## Tracking note
Face IDs are temporary tracking labels based on frame-to-frame position and
bounding-box overlap. They do not identify a person. IDs may change after
long occlusion, scene changes, or close crossings.
