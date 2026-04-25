from __future__ import annotations

"""
Flask web app for Lip Reading inference.

Flow:
- `/home` (route `index`) shows sample selection + upload UI.
- On POST, we run `run_pipeline()`:
  - Create `generated/<job_id>/` for artifacts.
  - Create a browser-friendly preview MP4.
  - Preprocess frames into the model's expected tensor.
    - sample mode: uses dataset pipeline (`utils.load_data`) to match training.
    - upload mode: uses general preprocessing (`utils.load_video_upload`) for arbitrary videos.
  - Run model inference and decode with CTC to get final text.
  - Save a GIF of the model-input frames for visualization in the UI.
"""
import numpy as np
import os
import shutil
import subprocess
import uuid
from pathlib import Path

import numpy as np
import imageio
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash

from modelutil import load_model
from utils import load_data, load_video_upload, num_to_char

# Importing the libraries
import numpy as np
import joblib
import re, string
import requests

from flask import Flask, request, jsonify, render_template, url_for
from bs4 import BeautifulSoup
from flask import Flask, render_template, request, redirect, url_for
from flask_sqlalchemy import SQLAlchemy
from flask import session

from flask_migrate import Migrate

# -----------------------------
# Optional: reduce TF GPU warnings (CPU only)
# -----------------------------
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# Resolve paths relative to the project root (this file's directory).
BASE_DIR = Path(__file__).resolve().parent

# Folders shown in the "Sample Videos" dropdown.
SAMPLES_DIR_1 = BASE_DIR / "data" / "samples"
SAMPLES_DIR_2 = BASE_DIR / "data" / "s1"

# Uploaded videos and generated artifacts.
UPLOAD_DIR = BASE_DIR / "uploads"
GEN_DIR = BASE_DIR / "generated"
UPLOAD_DIR.mkdir(exist_ok=True)
GEN_DIR.mkdir(exist_ok=True)

app = Flask(__name__)
app.secret_key = "change_this_secret_key"




app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///users.db'
db = SQLAlchemy(app)

# # Initialize Flask-Migrate
migrate = Migrate(app, db)

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password = db.Column(db.String(120), nullable=False)



# Render the HTML file for home page
@app.route("/")
def homemain():
    return render_template("home.html")

@app.route("/homepage")
def homepage():
    return render_template("home.html")



    

# -----------------------------
# FFmpeg helper (PATH or imageio-ffmpeg)
# -----------------------------
def get_ffmpeg_exe() -> str | None:
    """Find FFmpeg from PATH or from `imageio-ffmpeg`."""
    ff = shutil.which("ffmpeg")
    if ff:
        return ff
    try:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        if ff and Path(ff).exists():
            return ff
    except Exception:
        pass
    return None

FFMPEG = get_ffmpeg_exe()

# -----------------------------
# Load model once (global cache)
# -----------------------------
_MODEL = None
def get_model():
    """Load the TensorFlow model once and cache it."""
    global _MODEL
    if _MODEL is None:
        _MODEL = load_model()
    return _MODEL

# -----------------------------
# Helpers
# -----------------------------
def list_videos(folder: Path):
    """Return supported video files from `folder`."""
    exts = ("*.mp4", "*.mpg", "*.avi", "*.mov", "*.mkv")
    files = []
    if folder.exists():
        for e in exts:
            files.extend(folder.glob(e))
    return sorted(files)

def safe_relpath(p: Path) -> str:
    """Convert an absolute path to a template-friendly path relative to BASE_DIR."""
    return str(p.relative_to(BASE_DIR)).replace("\\", "/")

def is_safe_sample_path(rel_path: str) -> Path | None:
    """Allow only files under data/samples or data/s1"""
    try:
        p = (BASE_DIR / rel_path).resolve()
    except Exception:
        return None
    if not p.exists() or not p.is_file():
        return None
    s1 = SAMPLES_DIR_1.resolve()
    s2 = SAMPLES_DIR_2.resolve()
    if s1 in p.parents or s2 in p.parents:
        return p
    return None

def to_uint8_frames(video_tensor_or_np) -> np.ndarray:
    """Convert standardized float frames to uint8 for GIF preview."""
    video_np = video_tensor_or_np.numpy() if tf.is_tensor(video_tensor_or_np) else np.asarray(video_tensor_or_np)

    # (T,H,W,1) -> (T,H,W)
    if video_np.ndim == 4 and video_np.shape[-1] == 1:
        video_np = video_np[..., 0]

    video_np = video_np.astype(np.float32)
    mn, mx = float(video_np.min()), float(video_np.max())

    if 0.0 <= mn and mx <= 1.0:
        frames_u8 = (video_np * 255.0).clip(0, 255).astype(np.uint8)
    else:
        if mx == mn:
            frames_u8 = np.zeros_like(video_np, dtype=np.uint8)
        else:
            frames_u8 = ((video_np - mn) / (mx - mn) * 255.0).clip(0, 255).astype(np.uint8)
    return frames_u8

def convert_to_mp4(input_path: Path, out_path: Path):
    """Create an MP4 preview for the browser (copy if already MP4)."""
    if input_path.suffix.lower() == ".mp4":
        shutil.copyfile(input_path, out_path)
        return

    if not FFMPEG:
        raise RuntimeError("FFmpeg not found. Install: conda install -c conda-forge ffmpeg OR pip install imageio-ffmpeg")

    cmd = [FFMPEG, "-y", "-i", str(input_path), "-vcodec", "libx264", str(out_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(res.stderr or "FFmpeg conversion failed without stderr.")

def run_pipeline(input_path: Path, job_id: str, mode: str):
    """
    Run preprocessing + inference + artifact generation for one request.

    `mode` controls which preprocessing path is used:
    - sample: use `load_data` (dataset mapping + original training crop)
    - upload: use `load_video_upload` (general mouth ROI + resize + frame-length fix)
    """
    job_dir = (GEN_DIR / job_id)
    job_dir.mkdir(parents=True, exist_ok=True)

    preview_mp4 = job_dir / "preview.mp4"
    model_gif = job_dir / "model.gif"

    # 1) Preview mp4 (for user)
    convert_to_mp4(input_path, preview_mp4)

    # 2) Preprocess video for the model
    # For samples, preserve original dataset mapping (data/s1)
    # so outputs stay consistent with training.
    if mode == "sample":
        # Use dataset pipeline to keep outputs consistent with training.
        video, _ann = load_data(tf.convert_to_tensor(str(input_path)))
    else:
        # For uploads, use mouth-ROI detection + resizing to model size.
        video = load_video_upload(str(input_path))

    # 3) Create GIF (what model sees)
    frames_u8 = to_uint8_frames(video)

    # Memory कमी करायचं असेल तर frames skip करा:
    # frames_u8 = frames_u8[::2]  # every 2nd frame only

    imageio.mimsave(str(model_gif), list(frames_u8), fps=10)

    # 4) Predict + Decode
    model = get_model()
    yhat = model.predict(tf.expand_dims(video, axis=0))
    input_len = [int(yhat.shape[1])]
    # CTC decoding turns frame-wise probabilities into a character sequence.
    decoded = tf.keras.backend.ctc_decode(yhat, input_length=input_len, greedy=True)[0][0].numpy()
    pred_text = tf.strings.reduce_join(num_to_char(decoded)).numpy().decode("utf-8")

    return {
        "frames_shape": str(video.shape),
        "frames_dtype": str(video.dtype),
        "pred_text": pred_text,
        "preview_url": url_for("media", job_id=job_id, filename="preview.mp4"),
        "gif_url": url_for("media", job_id=job_id, filename="model.gif"),
    }

# -----------------------------
# Routes
# -----------------------------
@app.route("/home", methods=["GET", "POST"])
def index():
    """Main UI page: select sample or upload, then run prediction."""
    sample_files = []
    sample_files += list_videos(SAMPLES_DIR_1)
    sample_files += list_videos(SAMPLES_DIR_2)
    samples = [{"name": f.name, "rel": safe_relpath(f)} for f in sample_files]

    result = None

    if request.method == "POST":
        mode = request.form.get("mode", "sample")

        try:
            if mode == "sample":
                rel = request.form.get("sample_rel", "")
                input_path = is_safe_sample_path(rel)
                if not input_path:
                    flash("Invalid sample selected.", "error")
                    return redirect(url_for("index"))

            else:
                # Save the uploaded file to disk (we run OpenCV preprocessing from a file path).
                file = request.files.get("video_file")
                if not file or file.filename.strip() == "":
                    flash("Please upload a video file.", "error")
                    return redirect(url_for("index"))

                ext = Path(file.filename).suffix.lower()
                if ext not in [".mp4", ".mpg", ".avi", ".mov", ".mkv"]:
                    flash("Unsupported file type. Use mp4/mpg/avi/mov/mkv.", "error")
                    return redirect(url_for("index"))

                upload_name = f"{uuid.uuid4().hex}{ext}"
                input_path = (UPLOAD_DIR / upload_name).resolve()
                file.save(str(input_path))

            job_id = uuid.uuid4().hex
            result = run_pipeline(input_path, job_id, mode)

        except Exception as e:
            flash(f"Error: {str(e)}", "error")
            return redirect(url_for("index"))

    return render_template("index.html", samples=samples, result=result)

@app.route("/media/<job_id>/<path:filename>")
def media(job_id, filename):
    """Serve files generated for a specific job_id (preview MP4, model-input GIF)."""
    job_dir = (GEN_DIR / job_id).resolve()
    return send_from_directory(job_dir, filename, as_attachment=False)



@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        full_name = request.form['full_name']
        email = request.form['email']
        username = request.form['username']
        password = request.form['password']

        # Check if the username or email already exists in the database
        existing_user = User.query.filter_by(username=username).first()
        if existing_user:
            return 'Username already exists!'
        existing_email = User.query.filter_by(email=email).first()
        if existing_email:
            return 'Email already exists!'

        # Create a new user instance and add it to the database
        new_user = User(full_name=full_name, email=email, username=username, password=password)
        db.session.add(new_user)
        db.session.commit()

       # return 'Registration successful!'

    #return render_template('registration.html')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        user = User.query.filter_by(username=username, password=password).first()
        if user:
            # Store the user's ID in the session
            session['user_id'] = user.id
            # Redirect the user to the home page
            return redirect(url_for('index'))
        else:
            message = 'Invalid username or password'
            return redirect(url_for('login'),comment_text =  {message})

    return render_template('login.html')

@app.route('/logout')
def logout():
    # Clear the session data
    session.clear()
    # Redirect the user to the login page
    return redirect(url_for('login'))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
