from __future__ import annotations

"""
Model definition + weight loading for the Lip Reader project.

Architecture (high level):
- 3D CNN blocks extract spatio-temporal features from a sequence of mouth-region frames.
- BiLSTM layers model temporal dynamics of lip motion across frames.
- Final Dense softmax outputs per-time-step character probabilities (vocab size = 41).

Inference:
- The web app (`app.py`) runs `model.predict(...)` to get logits over time.
- CTC decoding converts those per-frame probabilities into the final text string.
"""

import os

import tensorflow as tf
from tensorflow.keras.layers import (Activation, Bidirectional, Conv3D, Dense,
                                     Dropout, Flatten, LSTM, MaxPool3D,
                                     TimeDistributed)
from tensorflow.keras.models import Sequential 


# Disable all GPUS
tf.config.set_visible_devices([], 'GPU')

def load_model() -> Sequential:
    """
    Build the Keras model and load pretrained weights.

    The expected input is `(75, 46, 140, 1)`:
    - 75 frames (time)
    - 46x140 grayscale mouth-region crop
    - 1 channel
    """
    model = Sequential()

    # Spatio-temporal feature extraction (3D conv over time+space).
    model.add(Conv3D(128, 3, input_shape=(75,46,140,1), padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPool3D((1,2,2)))

    model.add(Conv3D(256, 3, padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPool3D((1,2,2)))

    model.add(Conv3D(75, 3, padding='same'))
    model.add(Activation('relu'))
    model.add(MaxPool3D((1,2,2)))

    # Flatten spatial dims per timestep so sequence layers can process time.
    model.add(TimeDistributed(Flatten()))

    # Sequence modeling (bidirectional recurrent layers).
    model.add(Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)))
    model.add(Dropout(.5))

    model.add(Bidirectional(LSTM(128, kernel_initializer='Orthogonal', return_sequences=True)))
    model.add(Dropout(.5))

    # Per-timestep character distribution (used with CTC decode).
    model.add(Dense(41, kernel_initializer='he_normal', activation='softmax'))

    # Load trained weights from `models/checkpoint`.
    base_dir = os.path.dirname(os.path.abspath(__file__))
    weights_path = os.path.abspath(os.path.join(base_dir, 'models', 'checkpoint'))

    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Model weights not found at {weights_path}")

    model.load_weights(weights_path)

    return model