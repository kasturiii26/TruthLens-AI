import os
from groq import Groq
from dotenv import load_dotenv


# ==========================================
# LOAD ENVIRONMENT VARIABLES
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

load_dotenv(os.path.join(BASE_DIR, ".env"))

api_key = os.getenv("GROQ_API_KEY")

client = Groq(api_key=api_key) if api_key else None


# ==========================================
# COMMON GROQ AI FUNCTION
# ==========================================

def generate_explanation(prompt):

    if client is None:
        return (
            "AI explanation unavailable. "
            "Please check your Groq API configuration."
        )

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-120b",

            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ],

            temperature=0.4,
            max_completion_tokens=900
        )

        return response.choices[0].message.content.strip()

    except Exception as error:

        print("GROQ AI ERROR:", error)

        return (
            "AI explanation could not be generated. "
            "Please try again later."
        )


# ==========================================
# IMAGE DETECTION EXPLANATION
# ==========================================

def generate_ai_explanation(
    result,
    confidence,
    real_probability,
    fake_probability
):

    prompt = f"""
You are TruthLens AI, an intelligent deepfake
detection explanation assistant.

IMAGE DETECTION RESULTS:

Prediction: {result}
Confidence: {confidence}%
Real Probability: {real_probability}%
Fake Probability: {fake_probability}%

Generate an automatic explanation for the user.

Include naturally:

1. What the prediction means.
2. Why the image model may have produced this result
   based on its learned image patterns.
3. What the probabilities indicate.
4. Recommendations for verifying the image.
5. Limitations of AI-based detection.

IMPORTANT INSTRUCTIONS:

- Write 3-4 clear paragraphs.
- Use simple professional English.
- Create numbered headings.
- Do not invent visual evidence.
- Do not claim that you personally inspected the image.
- Do not change the prediction or probabilities.
- If confidence is below 60%, explain that the result
  is inconclusive.
- Confidence is not verified accuracy.
"""

    return generate_explanation(prompt)


# ==========================================
# VIDEO DETECTION EXPLANATION
# ==========================================

def generate_video_explanation(
    result,
    confidence,
    real_probability,
    fake_probability,
    frames_analyzed,
    total_frames
):

    prompt = f"""
You are TruthLens AI, an intelligent video
deepfake detection explanation assistant.

VIDEO DETECTION RESULTS:

Prediction: {result}
Confidence: {confidence}%
Real Probability: {real_probability}%
Fake Probability: {fake_probability}%
Frames Analysed: {frames_analyzed}
Total Video Frames: {total_frames}

IMPORTANT SYSTEM INFORMATION:

The system extracts selected frames from the uploaded
video and analyses them using a trained image
classification model.

The system calculates average probabilities from
the analysed frames.

It does NOT use a dedicated video deepfake detection
model or perform temporal consistency analysis.

Generate an automatic explanation for the user.

Include naturally:

1. What the video prediction means.
2. How selected video frames were analysed.
3. What the real and fake probabilities indicate.
4. Why frame sampling can affect the prediction.
5. Recommendations for independently verifying
   the video.
6. Limitations of this detection approach.

IMPORTANT INSTRUCTIONS:

- Write 3-4 clear paragraphs.
- Use simple professional English.
- Create numbered headings.
- Do not invent visual evidence.
- Do not claim that you personally watched the video.
- Do not claim that individual frames were manipulated.
- Do not change the prediction or probabilities.
- If confidence is below 60%, explain that the result
  is inconclusive.
- Confidence is not verified accuracy.
- Mention that analysing selected frames may miss
  manipulation in other parts of the video.
"""

    return generate_explanation(prompt)


# ==========================================
# AUDIO DEEPFAKE DETECTION EXPLANATION
# ==========================================

def generate_audio_explanation(
    result,
    confidence,
    real_probability,
    fake_probability
):

    prompt = f"""
You are TruthLens AI, an intelligent AI audio
deepfake detection explanation assistant.

AUDIO DETECTION RESULTS:

Prediction: {result}
Confidence: {confidence}%
Real / Bonafide Score: {real_probability}%
Fake / Spoof Score: {fake_probability}%

IMPORTANT SYSTEM INFORMATION:

The audio detection module uses a pretrained
AASIST-L audio deepfake detection model.

The uploaded audio is converted to mono audio
and resampled to 16 kHz before model inference.

The model analyses audio patterns to distinguish
between potentially genuine speech and spoofed
or synthetic speech.

The displayed scores are model outputs and are
NOT calibrated probabilities.

Generate a detailed automatic explanation for
the user.

Include naturally:

1. Explain what the audio detection result means.
2. Explain how AI models analyse acoustic patterns
   to distinguish genuine and spoofed speech.
3. Explain what the real and fake scores indicate.
4. Discuss possible characteristics of synthetic
   or manipulated speech in general, without
   claiming that specific characteristics were
   found in this particular recording.
5. Recommend ways to independently verify the
   audio recording.
6. Explain the limitations of AI audio detection.

IMPORTANT INSTRUCTIONS:

- Write 4-5 informative paragraphs.
- Use simple, professional English.
- Create numbered headings.
- Do not invent audio characteristics.
- Do not claim that you personally listened to
  the uploaded recording.
- Do not claim that a specific voice is cloned
  unless independently established.
- Do not change the prediction or scores.
- If confidence is below 60%, explain that the
  result is inconclusive.
- Explain that confidence is not verified accuracy.
- Mention that audio compression, background noise,
  recording quality and unfamiliar audio sources
  may affect detection.
- Clearly explain that the result is an AI-based
  assessment, not absolute proof.
"""

    return generate_explanation(prompt)