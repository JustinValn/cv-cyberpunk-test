from pathlib import Path
import urllib.request
import urllib.error

import cv2
import mediapipe as mp
import numpy as np

## CV Cyberpunk Edgerunners effect using Google's Mediapipe, allowing
## the effect using hand gestures to activate.


## Download the model locally, offline mode comptabile
MODEL_URL = ("https://huggingface.co/litert-community/"
             "MediaPipe-GestureRecognizer/resolve/main/"
             "gesture_recognizer.task")

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "gesture_recognizer.task" #Place file here

if not MODEL_PATH.exists():
    MODEL_PATH.parent.mkdir(exist_ok=True)
    print("Downloading Gesture model...")

    data = urllib.request.urlopen(MODEL_URL, timeout=30).read()

    MODEL_PATH.write_bytes(data)


vision = mp.tasks.vision

## Read only from Video
options = vision.GestureRecognizerOptions(
    base_options=mp.taksks.BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
)

recognizer = vision.GestureRecognizer.create_from_options(options)

## Open webcam
def main(argv=None):
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Camera not detected..")
    
    while True:
        ok, frame = camera.read()

        if not ok:
            break


if __name__ == "__main__":
    main()


