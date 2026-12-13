import cv2
import numpy as np
from pathlib import Path
from importlib import import_module

# Resolve the Keras API dynamically so Pylance/Python do not report an unresolved
# tensorflow.keras import in environments that use standalone Keras.
try:
    keras_applications = import_module("tensorflow.keras.applications")
    keras_models = import_module("tensorflow.keras.models")
except ImportError:
    keras_applications = import_module("keras.applications")
    keras_models = import_module("keras.models")

EfficientNetB0 = keras_applications.EfficientNetB0
load_model = keras_models.load_model


# ==========================================
# PROJECT PATHS AND CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

VIDEO_MODEL_PATH = BASE_DIR / "models" / "best_video_model_fixed.h5"

IMG_SIZE = 224
SEQUENCE_LENGTH = 16


# ==========================================
# LOAD TRAINED VIDEO MODEL
# ==========================================

if not VIDEO_MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Video model not found: {VIDEO_MODEL_PATH}"
    )

video_model = load_model(
    str(VIDEO_MODEL_PATH),
    compile=False
)

print("TruthLens AI video model loaded successfully!")


# ==========================================
# LOAD EFFICIENTNET FEATURE EXTRACTOR
# ==========================================

feature_extractor = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(224, 224, 3)
)

feature_extractor.trainable = False

print("EfficientNetB0 feature extractor loaded successfully!")


# ==========================================
# EXTRACT FRAMES FROM VIDEO
# ==========================================

def extract_video_frames(video_path):

    video = cv2.VideoCapture(str(video_path))

    if not video.isOpened():
        raise ValueError("Unable to open the uploaded video.")

    total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = video.get(cv2.CAP_PROP_FPS)

    if total_frames <= 0:
        video.release()
        raise ValueError("The uploaded video contains no readable frames.")

    frame_positions = np.linspace(
        0,
        total_frames - 1,
        SEQUENCE_LENGTH,
        dtype=int
    )

    frames = []

    try:

        for position in frame_positions:

            video.set(cv2.CAP_PROP_POS_FRAMES, int(position))

            success, frame = video.read()

            if not success:
                continue

            # Convert BGR to RGB
            frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            # Resize frame
            frame = cv2.resize(
                frame,
                (IMG_SIZE, IMG_SIZE)
            )

            frames.append(frame)

    finally:
        video.release()

    if not frames:
        raise ValueError("No readable frames could be extracted.")

    # Repeat the last frame if fewer than 16 frames were extracted
    while len(frames) < SEQUENCE_LENGTH:
        frames.append(frames[-1].copy())

    frames = np.asarray(
        frames[:SEQUENCE_LENGTH],
        dtype=np.float32
    )

    return frames, total_frames, fps


# ==========================================
# VIDEO DEEPFAKE DETECTION
# ==========================================

def detect_video(video_path):

    # Extract 16 frames
    frames, total_frames, fps = extract_video_frames(video_path)

    # Extract EfficientNetB0 features
    features = feature_extractor.predict(
        frames,
        verbose=0
    )

    # Prepare input for LSTM
    features = np.expand_dims(
        features.astype(np.float32),
        axis=0
    )

    # Predict using trained LSTM model
    prediction = video_model.predict(
        features,
        verbose=0
    )

    fake_probability = float(
        prediction.reshape(-1)[0]
    )

    fake_probability = float(
        np.clip(fake_probability, 0.0, 1.0)
    )

    real_probability = 1.0 - fake_probability

    # Classification
    if fake_probability >= 0.5:

        result = "Potentially Fake"
        confidence = fake_probability

    else:

        result = "Potentially Real"
        confidence = real_probability

    # Return detection information
    return {
        "result": result,
        "confidence": round(confidence, 2),
        "real_probability": round(real_probability, 2),
        "fake_probability": round(fake_probability, 2),
        "frames_analyzed": len(frames),
        "total_frames": total_frames,
        "fps": round(float(fps), 2) if fps > 0 else 0
    }