# AI Touchless Drawing Board

Draw in the air with your index finger. This project uses a standard webcam and Google's MediaPipe hand landmark model to track your hand in real time and turn fingertip movement into strokes on a virtual canvas, with no mouse, stylus or touchscreen needed.

<!-- Tip: add a short demo GIF or screenshot here, e.g. ![Demo](docs/demo.gif) -->

## Project Overview

The application reads frames from the webcam, mirrors them so movement feels natural, and passes each frame to a MediaPipe **HandLandmarker** running in video mode. The model returns 21 landmarks per hand. From these landmarks the program decides whether the index and middle fingers are raised, and uses that simple gesture logic to switch between *drawing* and *hovering*. Strokes are stored on a separate canvas layer that is blended over the live video, so the drawing stays on screen while you move.

The code is split into small, reusable classes:

- `HandDetector` wraps the MediaPipe Tasks API (model loading, detection, landmark coordinates).
- `PaintCanvas` holds the drawing layer and handles stroke drawing, clearing and blending.
- `main.py` connects the webcam, the detector and the canvas in the real-time loop.

## Key Features

- Real-time hand tracking with the MediaPipe Tasks `HandLandmarker` (21 landmarks per hand)
- Gesture-based switching between drawing mode and hover mode
- Persistent drawing layer blended over the mirrored live webcam feed
- Works with any webcam resolution (the canvas adapts to the actual frame size)
- Automatic download of the hand landmark model if `hand_landmarker.task` is missing
- Object-oriented, modular structure that is easy to extend (colours, eraser, shapes)

## Gestures and Controls

| Input | Action |
|---|---|
| Index finger up, middle finger down | **Draw**: a blue stroke follows your index fingertip |
| Index and middle fingers up | **Hover**: move without drawing (yellow cursor) |
| Any other hand pose, or no hand visible | Pen lifted: the current stroke ends |
| `c` key | Clear the canvas |
| `q` or `Esc` key | Quit |
| Window close button | Quit |

A finger counts as "up" when its tip is higher in the image than its middle joint, so the gestures work best with your hand upright and your palm facing the camera.

## Project Structure

```
AI-Touchless-Drawing-Board/
├── main.py                  # Application entry point and real-time loop
├── hand_tracking_module.py  # HandDetector class (MediaPipe Tasks HandLandmarker)
├── canvas_module.py         # PaintCanvas class (drawing layer and blending)
├── hand_landmarker.task     # Pre-trained MediaPipe hand landmark model
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
```

## Tech Stack

- **Python** 3.11 – 3.13
- **MediaPipe** (Tasks API, `HandLandmarker`) for hand landmark detection
- **OpenCV** (`opencv-contrib-python`) for webcam capture, drawing and display
- **NumPy** for the canvas image buffer and pixel masking

## Setup and Run

### Prerequisites

- 64-bit Python 3.11, 3.12 or 3.13
- A webcam

### Windows (PowerShell)

```powershell
git clone https://github.com/neha30j/AI-Touchless-Drawing-Board.git
cd AI-Touchless-Drawing-Board
py -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

If PowerShell blocks the activation script, run this once in the same window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### macOS / Linux

```bash
git clone https://github.com/neha30j/AI-Touchless-Drawing-Board.git
cd AI-Touchless-Drawing-Board
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

On macOS, allow camera access for your terminal app when prompted.

## Troubleshooting

- **"Could not open webcam"**: close other apps that use the camera (Teams, Zoom, browser tabs) and check the operating system's camera privacy settings. If you have several cameras, change `CAMERA_INDEX` in `main.py`.
- **Model download fails**: download `hand_landmarker.task` from the [MediaPipe Hand Landmarker page](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) and place it next to `main.py`.
- **Many `INFO` / `WARNING` lines in the console**: these are normal start-up logs from MediaPipe and can be ignored.
- **`cv2` import errors**: make sure only `opencv-contrib-python` is installed in the environment, not `opencv-python` as well.

## Possible Extensions

- Colour palette and brush-size selection using the hover gesture
- Eraser mode
- Saving drawings as image files
- Shape recognition for drawn strokes

## Acknowledgements

Hand tracking uses the [MediaPipe](https://github.com/google-ai-edge/mediapipe) Hand Landmarker model by Google (Apache License 2.0).

## Author

Jami Neha Shruthi
