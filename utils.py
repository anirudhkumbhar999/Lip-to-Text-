########################################################################################################################
# ------------------------------------------- of AUTHOR: Omm AKA Antonio Colapso---------------------------------------#
########################################################################################################################
from __future__ import annotations

"""
Preprocessing + label utilities for the Lip Reader project.

This file contains TWO video preprocessing paths:
- `load_video(...)`: the original training/dataset preprocessing used by `load_data`.
  It assumes dataset videos are framed identically and uses a fixed crop.
- `load_video_upload(...)`: a more general preprocessing path for arbitrary uploaded videos.
  It tries to detect a face and derive a mouth ROI, then resizes and forces 75 frames.

The model predicts a sequence of character probabilities and uses CTC decoding.
`num_to_char` is used by the web app to convert decoded indices back to text.
"""

from typing import List

import cv2
import os
import tensorflow as tf


# Disable all GPUS
tf.config.set_visible_devices([], 'GPU')


vocab = [x for x in "abcdefghijklmnopqrstuvwxyz'?!123456789 "]
char_to_num = tf.keras.layers.StringLookup(vocabulary=vocab, oov_token="")
# Mapping integers back to original characters
num_to_char = tf.keras.layers.StringLookup(
    vocabulary=char_to_num.get_vocabulary(), oov_token="", invert=True
)


def _detect_mouth_roi_bounding_box(frame_bgr):
    """
    Try to detect a face and derive a mouth/lip-region bounding box.
    Falls back to a heuristic lower-central crop if no face is detected.
    Returns (x, y, w, h) in pixel coordinates.
    """
    h, w, _ = frame_bgr.shape

    # Try frontal face detection using OpenCV's built-in cascades
    face_cascade = cv2.CascadeClassifier(
        os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    )

    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)

    if len(faces) > 0:
        # Take the largest detected face
        x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
        # Define mouth region as lower portion of the face
        mouth_y = int(y + fh * 0.55)
        mouth_h = int(fh * 0.35)
        mouth_x = x
        mouth_w = fw
    else:
        # Fallback: lower-center region of the frame
        mouth_h = int(h * 0.18)
        mouth_w = int(w * 0.35)
        mouth_y = int(h * 0.65)
        mouth_x = int((w - mouth_w) // 2)

    # Clamp to frame bounds
    mouth_x = max(0, mouth_x)
    mouth_y = max(0, mouth_y)
    if mouth_x + mouth_w > w:
        mouth_w = w - mouth_x
    if mouth_y + mouth_h > h:
        mouth_h = h - mouth_y

    return mouth_x, mouth_y, mouth_w, mouth_h


def load_video_upload(path: str):
    """
    Load an arbitrary video file, detect the mouth region, and
    return a normalized tensor of shape (75, 46, 140, 1) suitable
    for the trained model.
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {path}")

    frames = []
    mouth_roi = None
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0

    for _ in range(frame_count):
        ret, frame = cap.read()
        if not ret or frame is None:
            break

        if mouth_roi is None:
            # Compute ROI once from the first valid frame for stability across the clip.
            mouth_roi = _detect_mouth_roi_bounding_box(frame)

        x, y, w, h = mouth_roi
        mouth_region = frame[y : y + h, x : x + w]

        if mouth_region.size == 0:
            # If crop failed for some reason, skip this frame
            continue

        # Convert mouth ROI -> grayscale -> resize to model's expected HxW.
        gray = cv2.cvtColor(mouth_region, cv2.COLOR_BGR2GRAY)
        # Resize to the model's expected spatial size (W=140, H=46)
        gray_resized = cv2.resize(gray, (140, 46), interpolation=cv2.INTER_AREA)

        # Add channel dimension -> (H, W, 1)
        gray_tensor = tf.expand_dims(gray_resized, axis=-1)
        frames.append(gray_tensor)

    cap.release()

    if not frames:
        raise ValueError(f"No usable frames were read from video: {path}")

    # Ensure we have exactly 75 frames for the model input
    target_len = 75
    num_frames = len(frames)

    if num_frames < target_len:
        last_frame = frames[-1]
        frames.extend([last_frame] * (target_len - num_frames))
    elif num_frames > target_len:
        start = (num_frames - target_len) // 2
        frames = frames[start : start + target_len]

    video = tf.stack(frames)  # (T, H, W, 1)

    # Standardize the clip. This matches the "mean/std" normalization style used in training.
    mean = tf.math.reduce_mean(video)
    std = tf.math.reduce_std(tf.cast(video, tf.float32))
    video = tf.cast((video - mean), tf.float32) / std

    return video


def load_video(path: str) -> List[float]:
    """
    Original dataset preprocessing used during training for videos in data/s1.
    Keeps the fixed [190:236, 80:220] crop and does NOT enforce 75 frames.
    This is preserved to keep predictions consistent for sample/dataset videos.
    """
    cap = cv2.VideoCapture(path)
    frames = []
    for _ in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        # Training/dataset preprocessing expects the mouth to be in a fixed location.
        frame = tf.image.rgb_to_grayscale(frame)
        frames.append(frame[190:236, 80:220, :])
    cap.release()
    if not frames:
        raise ValueError(f"No frames were read from video: {path}")

    mean = tf.math.reduce_mean(frames)
    std = tf.math.reduce_std(tf.cast(frames, tf.float32))
    return tf.cast((frames - mean), tf.float32) / std

def load_alignments(path: str) -> List[str]:
    """
    Read an alignment file and convert it into an integer-encoded character sequence.

    Alignment format:
    - Each line has (start, end, token)
    - 'sil' tokens are ignored
    - Remaining tokens are concatenated with spaces and split into characters.
    """
    with open(path, 'r') as f: 
        lines = f.readlines() 
    tokens = []
    for line in lines:
        line = line.split()
        if len(line) < 3:
            continue
        if line[2] != 'sil': 
            tokens = [*tokens,' ',line[2]]
    return char_to_num(tf.reshape(tf.strings.unicode_split(tokens, input_encoding='UTF-8'), (-1)))[1:]

def load_data(path: str):
    """
    Dataset loader used for training and for sample-mode inference.

    Important:
    - Only the basename of `path` is used.
    - Frames are loaded from `data/s1/<basename>.mpg`
    - Labels are loaded from `data/alignments/s1/<basename>.align`
    """
    path = bytes.decode(path.numpy())
    file_name = os.path.splitext(os.path.basename(path))[0]
    
    # Define the base directories
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.abspath(os.path.join(BASE_DIR, 'data', 's1'))
    alignment_dir = os.path.abspath(os.path.join(BASE_DIR,'data', 'alignments', 's1'))

    # Construct the full paths
    video_path = os.path.join(data_dir, f'{file_name}.mpg')
    alignment_path = os.path.join(alignment_dir, f'{file_name}.align')

    # Check if the files exist
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file {video_path} does not exist.")
    if not os.path.exists(alignment_path):
        raise FileNotFoundError(f"Alignment file {alignment_path} does not exist.")
    
    frames = load_video(video_path)
    alignments = load_alignments(alignment_path)

    return frames, alignments

# def load_data(path: str): 
#     path = bytes.decode(path.numpy())
#     file_name = path.split('/')[-1].split('.')[0]
#     # File name splitting for windows
#     file_name = path.split('\\')[-1].split('.')[0]
#     video_path = os.path.join('..','data','s1',f'{file_name}.mpg')
#     alignment_path = os.path.join('..','data','alignments','s1',f'{file_name}.align')
#     frames = load_video(video_path) 
#     alignments = load_alignments(alignment_path)
    
#     return frames, alignments
