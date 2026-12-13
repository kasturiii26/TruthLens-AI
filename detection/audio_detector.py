import os
import numpy as np
import librosa
import onnxruntime as ort

from pathlib import Path


# Locate the pretrained AASIST-L model
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "audio" / "aasist-l.onnx"

SAMPLE_RATE = 16000
AUDIO_LENGTH = 64600


# Load the model
session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

INPUT_NAME = session.get_inputs()[0].name
OUTPUT_NAME = session.get_outputs()[0].name


def prepare_audio(audio_path):

    # Load audio and convert it to 16 kHz mono
    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        mono=True
    )

    if len(audio) == 0:
        raise ValueError("The uploaded audio is empty.")

    audio = audio.astype(np.float32)

    # Match the model's required input length
    if len(audio) >= AUDIO_LENGTH:
        audio = audio[:AUDIO_LENGTH]
    else:
        repetitions = (AUDIO_LENGTH // len(audio)) + 1
        audio = np.tile(audio, repetitions)[:AUDIO_LENGTH]

    return audio.reshape(1, AUDIO_LENGTH)


def detect_audio(audio_path):

    try:

        # Prepare audio
        audio = prepare_audio(audio_path)

        # Run pretrained model
        logits = session.run(
            [OUTPUT_NAME],
            {INPUT_NAME: audio}
        )[0]

        # Convert logits into normalized model scores
        logits = logits[0]

        exp_scores = np.exp(logits - np.max(logits))
        scores = exp_scores / np.sum(exp_scores)

        # AASIST-L class mapping:
        # Index 0 = Spoof
        # Index 1 = Bonafide

        fake_score = float(scores[0]) * 100
        real_score = float(scores[1]) * 100

        # Detection result
        if fake_score >= real_score:
            result = "Potentially Fake"
        else:
            result = "Potentially Real"

        # Relative model confidence indicator
        highest_score = max(fake_score, real_score)

        if highest_score >= 85:
            reliability = "High"
        elif highest_score >= 65:
            reliability = "Moderate"
        else:
            reliability = "Low"

        return {
            "result": result,
            "fake_score": round(fake_score, 2),
            "real_score": round(real_score, 2),
            "reliability": reliability,
            "status": "success"
        }

    except Exception as e:

        return {
            "status": "error",
            "message": str(e)
        }