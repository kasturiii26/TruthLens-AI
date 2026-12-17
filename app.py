from PIL import Image
from datetime import datetime
from dotenv import load_dotenv

import os
import uuid

from flask import (
    Flask, render_template, request, redirect,
    url_for, flash, session, send_from_directory
)

from werkzeug.security import (
    generate_password_hash, check_password_hash
)

from werkzeug.utils import secure_filename

import mysql.connector

from detection.image_detector import predict_image
from detection.video_detector import detect_video
from detection.audio_detector import detect_audio

from detection.ai_explainer import (
    generate_ai_explanation,
    generate_video_explanation,
    generate_audio_explanation
)


# ==========================================
# ENVIRONMENT CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

load_dotenv(os.path.join(BASE_DIR, ".env"))


# ==========================================
# FLASK CONFIGURATION
# ==========================================

app = Flask(__name__)

app.secret_key = os.getenv("FLASK_SECRET_KEY")

if not app.secret_key:
    raise RuntimeError("FLASK_SECRET_KEY is missing.")

UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

IMAGE_EXTENSIONS = {"jpg", "jpeg", "png"}
VIDEO_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
AUDIO_EXTENSIONS = {"wav", "mp3", "flac", "ogg", "m4a"}


# ==========================================
# DATABASE CONNECTION
# ==========================================

def get_db_connection():

    required_variables = [
        "DB_HOST",
        "DB_USER",
        "DB_PASSWORD",
        "DB_NAME"
    ]

    for variable in required_variables:

        if not os.getenv(variable):
            raise RuntimeError(
                f"Database environment variable {variable} is missing."
            )

    return mysql.connector.connect(
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT", 4000)),
        user=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        database=os.getenv("DB_NAME", "truthlens_ai"),
        ssl_verify_cert=True
    )


# ==========================================
# DATABASE CLEANUP
# ==========================================

def close_database(conn=None, cursor=None):

    try:

        if cursor:
            cursor.close()

    except Exception as error:
        print("CURSOR CLOSE ERROR:", error)

    try:

        if conn and conn.is_connected():
            conn.close()

    except Exception as error:
        print("DATABASE CLOSE ERROR:", error)


# ==========================================
# SAVE DETECTION HISTORY
# ==========================================

def save_detection_history(
    user_id,
    file_name,
    stored_file,
    detection_type,
    result,
    confidence,
    real_probability,
    fake_probability,
    explanation
):

    conn = None
    cursor = None

    try:

        if user_id is None:
            raise ValueError("Valid user ID is required.")

        conn = get_db_connection()
        cursor = conn.cursor()

        cursor.execute(
            """
            INSERT INTO detection_history
            (
                user_id,
                file_name,
                stored_file,
                detection_type,
                result,
                confidence,
                real_probability,
                fake_probability,
                explanation,
                analyzed_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                int(user_id),
                str(file_name),
                str(stored_file),
                str(detection_type),
                str(result),
                round(float(confidence), 2),
                round(float(real_probability), 2),
                round(float(fake_probability), 2),
                str(explanation or ""),
                datetime.now()
            )
        )

        conn.commit()

        print("DETECTION HISTORY SAVED!")

        return True

    except Exception as error:

        print("HISTORY SAVE ERROR:", error)

        if conn:
            try:
                conn.rollback()
            except Exception:
                pass

        return False

    finally:

        close_database(conn, cursor)


# ==========================================
# DETECTION STATISTICS
# ==========================================

def get_detection_statistics(user_id):

    statistics = {
        "total_analyses": 0,
        "fake_detected": 0,
        "real_detected": 0,
        "image_analyses": 0,
        "video_analyses": 0,
        "audio_analyses": 0
    }

    conn = None
    cursor = None

    try:

        conn = get_db_connection()

        cursor = conn.cursor(dictionary=True)

        cursor.execute(
            """
            SELECT

                COUNT(*) AS total_analyses,

                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(result) LIKE '%fake%'
                            THEN 1 ELSE 0
                        END
                    ), 0
                ) AS fake_detected,

                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(result) LIKE '%real%'
                            THEN 1 ELSE 0
                        END
                    ), 0
                ) AS real_detected,

                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(detection_type) = 'image'
                            THEN 1 ELSE 0
                        END
                    ), 0
                ) AS image_analyses,

                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(detection_type) = 'video'
                            THEN 1 ELSE 0
                        END
                    ), 0
                ) AS video_analyses,

                COALESCE(
                    SUM(
                        CASE
                            WHEN LOWER(detection_type) = 'audio'
                            THEN 1 ELSE 0
                        END
                    ), 0
                ) AS audio_analyses

            FROM detection_history

            WHERE user_id = %s
            """,
            (user_id,)
        )

        result = cursor.fetchone()

        if result:

            for key in statistics:

                statistics[key] = int(result[key] or 0)

    except Exception as error:

        print("STATISTICS ERROR:", error)

    finally:

        close_database(conn, cursor)

    return statistics


# ==========================================
# FILE VALIDATION
# ==========================================

def check_extension(filename, allowed_extensions):

    return (
        bool(filename)
        and "." in filename
        and filename.rsplit(".", 1)[1].lower()
        in allowed_extensions
    )


def allowed_image(filename):
    return check_extension(filename, IMAGE_EXTENSIONS)


def allowed_video(filename):
    return check_extension(filename, VIDEO_EXTENSIONS)


def allowed_audio(filename):
    return check_extension(filename, AUDIO_EXTENSIONS)


# ==========================================
# FILE SIZE
# ==========================================

def get_file_size(path, unit="KB"):

    size = os.path.getsize(path)

    if unit == "MB":
        return round(size / (1024 * 1024), 2)

    return round(size / 1024, 2)


# ==========================================
# RELIABILITY
# ==========================================

def get_reliability(confidence):

    if confidence >= 80:
        return "High", "green"

    elif confidence >= 60:
        return "Moderate", "orange"

    return "Low", "red"


# ==========================================
# HOME
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# REGISTRATION
# ==========================================

@app.route("/register", methods=["GET", "POST"])
def register():

    if request.method == "POST":

        username = request.form.get(
            "username", ""
        ).strip()

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get("password", "")

        confirm_password = request.form.get(
            "confirm_password", ""
        )

        if not username or not email or not password:

            flash("Please fill in all fields!")

            return redirect(url_for("register"))

        if password != confirm_password:

            flash("Passwords do not match!")

            return redirect(url_for("register"))

        if len(password) < 8:

            flash("Password must contain at least 8 characters.")

            return redirect(url_for("register"))

        hashed_password = generate_password_hash(password)

        conn = None
        cursor = None

        try:

            conn = get_db_connection()

            cursor = conn.cursor()

            cursor.execute(
                """
                INSERT INTO users (username, email, password)
                VALUES (%s, %s, %s)
                """,
                (username, email, hashed_password)
            )

            conn.commit()

            flash("Registration successful! Please login.")

            return redirect(url_for("login"))

        except mysql.connector.Error as error:

            print("REGISTRATION ERROR:", error)

            flash(
                "Registration failed. Please check your email "
                "or try again."
            )

        finally:

            close_database(conn, cursor)

    return render_template("register.html")


# ==========================================
# LOGIN
# ==========================================

@app.route("/login", methods=["GET", "POST"])
def login():

    if request.method == "POST":

        email = request.form.get(
            "email", ""
        ).strip().lower()

        password = request.form.get("password", "")

        conn = None
        cursor = None

        try:

            conn = get_db_connection()

            cursor = conn.cursor(dictionary=True)

            cursor.execute(
                "SELECT * FROM users WHERE email = %s",
                (email,)
            )

            user = cursor.fetchone()

            if user and check_password_hash(
                user["password"], password
            ):

                session.clear()

                session["user_id"] = user["id"]

                session["username"] = user["username"]

                return redirect(url_for("dashboard"))

            flash("Invalid email or password!")

        except Exception as error:

            print("LOGIN ERROR:", error)

            flash("Unable to login. Please try again.")

        finally:

            close_database(conn, cursor)

    return render_template("login.html")


# ==========================================
# DASHBOARD
# ==========================================

@app.route("/dashboard")
def dashboard():

    if "user_id" not in session:
        return redirect(url_for("login"))

    statistics = get_detection_statistics(
        session["user_id"]
    )

    return render_template(
        "dashboard.html",
        statistics=statistics
    )


# ==========================================
# IMAGE DETECTION PAGE
# ==========================================

@app.route("/image-detection")
def image_detection():

    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_template("image_detection.html")


# ==========================================
# IMAGE DETECTION
# ==========================================

@app.route("/detect-image", methods=["POST"])
def detect_image():

    if "user_id" not in session:
        return redirect(url_for("login"))

    if "image" not in request.files:

        flash("Please select an image!")

        return redirect(url_for("image_detection"))

    image = request.files["image"]

    if image.filename == "":

        flash("No image selected!")

        return redirect(url_for("image_detection"))

    original_name = secure_filename(image.filename)

    if not allowed_image(original_name):

        flash("Only JPG, JPEG and PNG images are allowed!")

        return redirect(url_for("image_detection"))

    try:

        extension = original_name.rsplit(".", 1)[1].lower()

        filename = str(uuid.uuid4()) + "." + extension

        image_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        image.save(image_path)

        # Verify image integrity

        with Image.open(image_path) as img:
            img.verify()

        # Extract image information

        with Image.open(image_path) as img:

            image_width, image_height = img.size

            image_format = img.format or extension.upper()

        # Run image detection model

        prediction = predict_image(image_path)

        real_probability = float(
            prediction["real_probability"]
        )

        fake_probability = float(
            prediction["fake_probability"]
        )

        if fake_probability > real_probability:

            result = "Potentially Fake"

            confidence = fake_probability

        else:

            result = "Potentially Real"

            confidence = real_probability

        confidence = round(confidence, 2)

        # Generate AI explanation

        explanation = generate_ai_explanation(
            result=result,
            confidence=confidence,
            real_probability=real_probability,
            fake_probability=fake_probability
        )

        # Save history

        save_detection_history(
            user_id=session["user_id"],
            file_name=original_name,
            stored_file=filename,
            detection_type="Image",
            result=result,
            confidence=confidence,
            real_probability=real_probability,
            fake_probability=fake_probability,
            explanation=explanation
        )

        file_size = get_file_size(image_path)

        analyzed_at = datetime.now().strftime(
            "%d %B %Y, %I:%M %p"
        )

        reliability, reliability_color = get_reliability(
            confidence
        )

        return render_template(
            "image_result.html",
            filename=filename,
            result=result,
            confidence=confidence,
            real_probability=real_probability,
            fake_probability=fake_probability,
            explanation=explanation,
            reliability=reliability,
            reliability_color=reliability_color,
            image_width=image_width,
            image_height=image_height,
            image_format=image_format,
            file_size=file_size,
            analyzed_at=analyzed_at
        )

    except Exception as error:

        print("IMAGE DETECTION ERROR:", error)

        flash("Image analysis failed. Please try another image.")

        return redirect(url_for("image_detection"))


# ==========================================
# VIDEO DETECTION PAGE
# ==========================================

@app.route(
    "/video-detection",
    endpoint="video_detection"
)
def video_detection():

    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_template("video_detection.html")


# ==========================================
# VIDEO DETECTION
# ==========================================

@app.route("/detect-video", methods=["POST"])
def detect_video_route():

    if "user_id" not in session:
        return redirect(url_for("login"))

    if "video" not in request.files:

        flash("Please select a video!")

        return redirect(url_for("video_detection"))

    video = request.files["video"]

    if video.filename == "":

        flash("No video selected!")

        return redirect(url_for("video_detection"))

    original_name = secure_filename(video.filename)

    if not allowed_video(original_name):

        flash("Only MP4, AVI, MOV, MKV and WEBM videos are allowed!")

        return redirect(url_for("video_detection"))

    try:

        extension = original_name.rsplit(".", 1)[1].lower()

        filename = str(uuid.uuid4()) + "." + extension

        video_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        video.save(video_path)

        # Run video detection model

        prediction = detect_video(video_path)

        result = prediction["result"]

        confidence = round(
            float(prediction["confidence"]) * 100, 2
        )

        real_probability = round(
            float(prediction["real_probability"]) * 100, 2
        )

        fake_probability = round(
            float(prediction["fake_probability"]) * 100, 2
        )

        frames_analyzed = prediction["frames_analyzed"]

        total_frames = prediction["total_frames"]

        fps = prediction["fps"]

        # Generate AI explanation

        explanation = generate_video_explanation(
            result=result,
            confidence=confidence,
            real_probability=real_probability,
            fake_probability=fake_probability,
            frames_analyzed=frames_analyzed,
            total_frames=total_frames
        )

        # Save history

        save_detection_history(
            user_id=session["user_id"],
            file_name=original_name,
            stored_file=filename,
            detection_type="Video",
            result=result,
            confidence=confidence,
            real_probability=real_probability,
            fake_probability=fake_probability,
            explanation=explanation
        )

        analyzed_at = datetime.now().strftime(
            "%d %B %Y, %I:%M %p"
        )

        file_size = get_file_size(video_path, "MB")

        reliability, reliability_color = get_reliability(
            confidence
        )

        return render_template(
            "video_result.html",
            filename=filename,
            result=result,
            confidence=confidence,
            real_probability=real_probability,
            fake_probability=fake_probability,
            explanation=explanation,
            reliability=reliability,
            reliability_color=reliability_color,
            frames_analyzed=frames_analyzed,
            total_frames=total_frames,
            fps=fps,
            file_size=file_size,
            analyzed_at=analyzed_at
        )

    except Exception as error:

        print("VIDEO DETECTION ERROR:", error)

        flash("Video analysis failed. Please try another video.")

        return redirect(url_for("video_detection"))


# ==========================================
# AUDIO DETECTION PAGE
# ==========================================

@app.route("/audio-detection")
def audio_detection():

    if "user_id" not in session:
        return redirect(url_for("login"))

    return render_template("audio_detection.html")


# ==========================================
# AUDIO DETECTION
# ==========================================

@app.route("/detect-audio", methods=["POST"])
def detect_audio_route():

    if "user_id" not in session:
        return redirect(url_for("login"))

    if "audio" not in request.files:

        flash("Please select an audio file!")

        return redirect(url_for("audio_detection"))

    audio = request.files["audio"]

    if audio.filename == "":

        flash("No audio file selected!")

        return redirect(url_for("audio_detection"))

    original_name = secure_filename(audio.filename)

    if not allowed_audio(original_name):

        flash("Only WAV, MP3, FLAC, OGG and M4A files are allowed!")

        return redirect(url_for("audio_detection"))

    try:

        extension = original_name.rsplit(".", 1)[1].lower()

        filename = str(uuid.uuid4()) + "." + extension

        audio_path = os.path.join(
            app.config["UPLOAD_FOLDER"],
            filename
        )

        audio.save(audio_path)

        # Run audio detection model

        prediction = detect_audio(audio_path)

        if prediction.get("status") == "error":

            print(
                "AUDIO MODEL ERROR:",
                prediction.get("message")
            )

            flash("Audio analysis failed. Please try another file.")

            return redirect(url_for("audio_detection"))

        result = prediction["result"]

        fake_score = float(prediction["fake_score"])

        real_score = float(prediction["real_score"])

        confidence = max(fake_score, real_score)

        reliability = prediction["reliability"]

        if reliability == "High":

            reliability_color = "green"

        elif reliability == "Moderate":

            reliability_color = "orange"

        else:

            reliability_color = "red"

        file_size = get_file_size(audio_path)

        analyzed_at = datetime.now().strftime(
            "%d %B %Y, %I:%M %p"
        )

        # Generate AI explanation

        explanation = generate_audio_explanation(
            result=result,
            confidence=confidence,
            real_probability=real_score,
            fake_probability=fake_score
        )

        # Save history

        save_detection_history(
            user_id=session["user_id"],
            file_name=original_name,
            stored_file=filename,
            detection_type="Audio",
            result=result,
            confidence=confidence,
            real_probability=real_score,
            fake_probability=fake_score,
            explanation=explanation
        )

        return render_template(
            "audio_result.html",
            filename=filename,
            result=result,
            confidence=confidence,
            fake_score=fake_score,
            real_score=real_score,
            reliability=reliability,
            reliability_color=reliability_color,
            file_size=file_size,
            analyzed_at=analyzed_at,
            explanation=explanation
        )

    except Exception as error:

        print("AUDIO DETECTION ERROR:", error)

        flash("Audio analysis failed. Please try another file.")

        return redirect(url_for("audio_detection"))


# ==========================================
# DETECTION HISTORY
# ==========================================

@app.route("/history")
def history():

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = None
    cursor = None

    try:

        conn = get_db_connection()

        cursor = conn.cursor(dictionary=True)

        cursor.execute(
            """
            SELECT *
            FROM detection_history
            WHERE user_id = %s
            ORDER BY analyzed_at DESC
            """,
            (session["user_id"],)
        )

        history_records = cursor.fetchall()

        return render_template(
            "history.html",
            history_records=history_records
        )

    except Exception as error:

        print("HISTORY FETCH ERROR:", error)

        flash("Unable to load detection history.")

        return redirect(url_for("dashboard"))

    finally:

        close_database(conn, cursor)


# ==========================================
# SERVE UPLOADED FILES SECURELY
# ==========================================

@app.route("/uploads/<filename>", endpoint="uploaded_image")
def uploaded_image(filename):

    if "user_id" not in session:
        return redirect(url_for("login"))

    conn = None
    cursor = None

    try:

        conn = get_db_connection()

        cursor = conn.cursor()

        cursor.execute(
            """
            SELECT id
            FROM detection_history
            WHERE stored_file = %s
            AND user_id = %s
            LIMIT 1
            """,
            (filename, session["user_id"])
        )

        record = cursor.fetchone()

        if not record:
            return "File not found or access denied.", 404

        return send_from_directory(
            app.config["UPLOAD_FOLDER"],
            filename
        )

    except Exception as error:

        print("UPLOAD ACCESS ERROR:", error)

        return "Unable to access file.", 500

    finally:

        close_database(conn, cursor)


# ==========================================
# LOGOUT
# ==========================================

@app.route("/logout")
def logout():

    session.clear()

    return redirect(url_for("login"))


# ==========================================
# FILE SIZE ERROR
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    flash("File is too large! Maximum upload size is 100 MB.")

    return redirect(
        request.referrer or url_for("dashboard")
    )


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    print("\n========== TRUTHLENS AI ROUTES ==========")

    print(app.url_map)

    print("=========================================\n")

    app.run(
        debug=True,
        use_reloader=False
    )