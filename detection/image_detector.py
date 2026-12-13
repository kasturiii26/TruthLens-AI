import numpy as np
import tensorflow as tf
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "models" / "image_deepfake_model.keras"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained image model not found: {MODEL_PATH}"
    )

model = tf.keras.models.load_model(MODEL_PATH)

print("TruthLens AI Image Model Loaded Successfully!")
print("Model output shape:", model.output_shape)


def predict_image(image_path):

    # Load and resize image
    image = tf.keras.utils.load_img(
        image_path,
        target_size=(224, 224)
    )

    # Convert image into an array
    image_array = tf.keras.utils.img_to_array(image)

    # Normalize image for MobileNetV2
    image_array = np.expand_dims(image_array, axis=0)

    image_array = tf.keras.applications.mobilenet_v2.preprocess_input(
        image_array
    )

    # Get model prediction
    raw_prediction = model.predict(
        image_array,
        verbose=0
    )[0][0]

    # IMPORTANT:
    # This assumes the model was trained with:
    # fake = 0
    # real = 1
    real_probability = float(raw_prediction)

    fake_probability = 1.0 - real_probability

    # Calculate percentages
    real_percentage = real_probability * 100
    fake_percentage = fake_probability * 100

    # Determine result from probabilities
    if fake_probability > real_probability:
        result = "Potentially Fake"
        confidence = fake_percentage
    else:
        result = "Potentially Real"
        confidence = real_percentage

    prediction = {
        "result": result,
        "confidence": round(confidence, 2),
        "real_probability": round(real_percentage, 2),
        "fake_probability": round(fake_percentage, 2)
    }

    print("\n========== IMAGE MODEL OUTPUT ==========")
    print("RAW MODEL OUTPUT:", raw_prediction)
    print("REAL PROBABILITY:", prediction["real_probability"])
    print("FAKE PROBABILITY:", prediction["fake_probability"])
    print("PREDICTION:", prediction["result"])
    print("CONFIDENCE:", prediction["confidence"])
    print("========================================\n")

    return prediction