# ===============================================================
# Face crop for inference  (src/face_crop.py)
# ---------------------------------------------------------------
# Why this file exists:
#   Our models were trained on the "140k Real and Fake Faces" images.
#   In those images the face is tightly cropped and fills most of a
#   SQUARE picture. Photos from Google are different: they are bigger,
#   not square, and the face is often small with a lot of background.
#   If we just resize such a photo to 224 x 224, the face becomes tiny
#   and the picture gets stretched, so the model sees something it
#   never saw in training.
#
# What it does (only at prediction time, NOT used in training):
#   1. finds the biggest face with OpenCV's built-in face detector
#      (Haar cascade: it is inside the opencv package, works offline)
#   2. cuts a SQUARE box around it, about 1.4x the face size, so the
#      crop looks like a training image (face + hair + a bit of
#      background)
#   3. if no face is found, it cuts the biggest square from the centre,
#      so the image is at least not stretched
#
# Used by src/inference.py. No training code here.
# ===============================================================

# Import necessary libraries
import numpy as np
import cv2
from PIL import Image

# How big the square crop is compared to the detected face box.
# 1.4 = the crop side is 1.4x the face box. We measured the dataset images:
# the detected face box is about 0.7 of the picture width (1 / 0.7 = 1.4).
FACE_MARGIN = 1.4

# Move the crop centre a little UP (as a fraction of the face size),
# because the dataset crops also show the hair and forehead.
SHIFT_UP = 0.07

# Load OpenCV's ready-made frontal face detector (comes with OpenCV)
DETECTOR = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


# Find the biggest face. Gives back (x, y, w, h) or None.
def find_face(image):
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    smallest = max(30, min(image.size) // 10)          # ignore tiny "faces" (noise)
    faces = DETECTOR.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                      minSize=(smallest, smallest))
    if len(faces) == 0:
        return None
    # Keep the biggest face (largest width x height)
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return int(x), int(y), int(w), int(h)


# Cut a square of side "side" centred at (cx, cy), kept inside the image
def square_crop(image, cx, cy, side):
    side = int(min(side, image.width, image.height))   # cannot be bigger than the photo
    left = int(round(cx - side / 2))
    top = int(round(cy - side / 2))
    left = max(0, min(left, image.width - side))       # move the box back inside the photo
    top = max(0, min(top, image.height - side))
    return image.crop((left, top, left + side, top + side)), (left, top, side)


# Main function: give a PIL image, get back the cropped square face image
# and some information about what was done.
def crop_face(image):
    face = find_face(image)

    if face is None:
        # No face found: biggest centre square (no stretching)
        cropped, box = square_crop(image, image.width / 2, image.height / 2,
                                   min(image.width, image.height))
        return cropped, {"face_found": False, "face_box": None, "crop_box": box,
                         "note": "No face found: used the centre square of the photo."}

    x, y, w, h = face
    cx = x + w / 2
    cy = y + h / 2 - SHIFT_UP * h
    cropped, box = square_crop(image, cx, cy, FACE_MARGIN * max(w, h))
    return cropped, {"face_found": True, "face_box": face, "crop_box": box,
                     "note": "Face found and cropped like the training images."}
