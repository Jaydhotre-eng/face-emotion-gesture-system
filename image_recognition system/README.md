# Face, Emotion, and Hand Drawing System

This app opens your webcam, detects faces and emotions, tracks hand movement, and lets you draw in the air with your index finger. Rough triangles, rectangles, and circles are recognized and replaced with cleaner shapes on the canvas.

## How To Run

Use the `mood-mirror` Conda environment. Do not run this project from `base` or Python 3.13.

First time setup:

```bash
conda env create -f environment.yml
conda activate mood-mirror
pip install -r requirements.txt
python face_detection.py
```

If the environment already exists:

```bash
conda activate mood-mirror
pip install -r requirements.txt
python face_detection.py
```

Direct interpreter option:

```bash
C:\Users\Jay\miniconda3\envs\mood-mirror\python.exe face_detection.py
```

This project expects:
- Python 3.12
- `mediapipe==0.10.14`

## Controls

- Raise only your index finger to draw
- Show an open palm to clear the canvas
- Draw a rough triangle, rectangle, or circle to snap it into a cleaner shape
- Press `s` to save `snapshot.jpg`
- Press `q` to quit

## Features

- Live webcam face detection
- Emotion labels for detected faces
- Hand landmark and palm tracking
- Air drawing with a raised index finger
- Open-palm clear gesture
- Shape recognition for triangle, rectangle, and circle
- Snapshot saving
