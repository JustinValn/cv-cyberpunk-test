from pathlib import Path
import urllib.request
import urllib.error
import time

import cv2
import mediapipe as mp
import numpy as np

from models import get_model

## Computer Vision Cyberpunk Edgerunners effect using Google's Mediapipe, allowing
## the effect using hand gestures to activate.

## Download the models locally, offline mode comptabile
GESTURE_MODEL_URL: str = ("https://huggingface.co/litert-community/"
             "MediaPipe-GestureRecognizer/resolve/main/"
             "gesture_recognizer.task")

SEGMENTER_MODEL_URL: str = ("https://huggingface.co/litert-community/"
            "MediaPipe-ImageSegmenter-Selfie-Landscape/resolve/main/"
            "selfie_segmenter_landscape.tflite")

## Download locally both models from Mediapipe
GESTURE_MODEL_PATH = get_model(GESTURE_MODEL_URL, "gesture_recognizer.task")
SEGMENTER_MODEL_PATH = get_model(SEGMENTER_MODEL_URL, "selfie_segmenter_landscape.tflite")

vision = mp.tasks.vision

## Read only from Video
gesture_options = vision.GestureRecognizerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(GESTURE_MODEL_PATH)),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1,
)

recognizer = vision.GestureRecognizer.create_from_options(gesture_options)

segmenter_options = vision.ImageSegmenterOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(SEGMENTER_MODEL_PATH)),
    running_mode=vision.RunningMode.VIDEO,
    output_confidence_masks=True,   # soft 0–1 mask, nicer edges for glow
    output_category_mask=False,
)

segmenter = vision.ImageSegmenter.create_from_options(segmenter_options)

## Open webcam
def main(argv=None):
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Web-Camera not detected..")
    
    start = time.perf_counter()

    while True:
        ok, frame = camera.read()

        if not ok:
            break

        #start = time.perf_counter()
        frame = cv2.flip(frame, 1)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data = rgb)
        timestamp_ms = int((time.perf_counter() - start) * 1000)

        gesture_result = recognizer.recognize_for_video(mp_image, timestamp_ms)
        segment_result = segmenter.segment_for_video(mp_image, timestamp_ms)

        cv2.imshow("Sandevistan Effect", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


    camera.release()
    cv2.destroyAllWindows()
    recognizer.close()
    segmenter.close()

if __name__ == "__main__":
    main()


