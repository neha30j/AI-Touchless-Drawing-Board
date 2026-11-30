"""Hand tracking wrapper around the MediaPipe Tasks HandLandmarker (VIDEO mode)."""

import os
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
# Resolve the model next to this file, so the app works no matter which folder it is started from
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "hand_landmarker.task"


def ensure_model(model_path: Path) -> Path:
    """Download the hand landmark model if it is not present yet."""
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    print("Downloading MediaPipe hand landmark model (~8 MB)... please wait.")
    tmp_path = model_path.with_suffix(".task.part")
    try:
        urllib.request.urlretrieve(MODEL_URL, tmp_path)
        os.replace(tmp_path, model_path)  # only keep the file once the download is complete
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink()
        raise RuntimeError(
            f"Could not download the model from {MODEL_URL}.\n"
            f"Download it manually and place it at: {model_path}"
        ) from exc
    print("Download complete!")
    return model_path


class HandDetector:
    """Detects hand landmarks in BGR webcam frames."""

    def __init__(self, max_hands=1, detection_con=0.7, track_con=0.5, model_path=DEFAULT_MODEL_PATH):
        model_path = ensure_model(Path(model_path))

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,  # optimised for a continuous webcam stream
            num_hands=max_hands,
            min_hand_detection_confidence=detection_con,
            min_hand_presence_confidence=track_con,
            min_tracking_confidence=track_con,
        )
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.results = None
        self._last_timestamp_ms = -1

    def _next_timestamp_ms(self) -> int:
        # VIDEO mode needs real, strictly increasing timestamps in milliseconds
        ts = int(time.monotonic() * 1000)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    def find_hands(self, img, draw=True):
        """Run detection on a BGR frame; optionally draw the 21 landmarks onto it."""
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=img_rgb)
        self.results = self.detector.detect_for_video(mp_image, self._next_timestamp_ms())

        if draw and self.results and self.results.hand_landmarks:
            h, w = img.shape[:2]
            for hand_landmarks in self.results.hand_landmarks:
                for lm in hand_landmarks:
                    cv2.circle(img, (int(lm.x * w), int(lm.y * h)), 5, (0, 255, 0), cv2.FILLED)
        return img

    def find_position(self, img, hand_no=0):
        """Return [[id, x, y], ...] pixel coordinates for one hand, or [] if no hand is found."""
        lm_list = []
        if self.results and self.results.hand_landmarks and hand_no < len(self.results.hand_landmarks):
            h, w = img.shape[:2]
            for idx, lm in enumerate(self.results.hand_landmarks[hand_no]):
                lm_list.append([idx, int(lm.x * w), int(lm.y * h)])
        return lm_list

    def close(self):
        """Release the MediaPipe graph."""
        if self.detector is not None:
            self.detector.close()
            self.detector = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
