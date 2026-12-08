from __future__ import annotations

import base64
import io
import json
import os
import secrets
import sqlite3
import tempfile
import threading
import time
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import keras
import numpy as np
import tensorflow as tf
from itsdangerous import BadSignature, SignatureExpired, URLSafeTimedSerializer
from PIL import Image, ImageOps, UnidentifiedImageError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse
from starlette.routing import Route
from werkzeug.security import check_password_hash, generate_password_hash

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_PATH = BASE_DIR / "frontend.html"
MODEL_PATH = Path(os.environ.get("VERIFACT_MODEL_PATH", BASE_DIR / "resnet50_deepfake_best.keras"))
DB_PATH = Path(os.environ.get("VERIFACT_DB_PATH", BASE_DIR / "verifact.db"))

# Exact model parameters matching notebookf78cf3b35c.ipynb
IMG_SIZE = (224, 224)
CLASS_NAMES = ["Fake", "Real"]  # Index 0 = Fake, Index 1 = Real
REAL_THRESHOLD = 0.60
FAKE_THRESHOLD = 0.40
MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB
PREVIEW_MAX_SIDE = 640

HEAD_HIDDEN_LAYERS = [
    "global_average_pooling2d",
    "dense",
    "batch_normalization",
    "dropout",
    "dense_1",
]

ZONE_LABELS = [
    ["Top-Left", "Top-Center", "Top-Right"],
    ["Mid-Left", "Center", "Mid-Right"],
    ["Bottom-Left", "Bottom-Center", "Bottom-Right"],
]

ZONE_LABELS_I18N = {
    "en": {
        "Top-Left": "Top-Left",
        "Top-Center": "Top-Center",
        "Top-Right": "Top-Right",
        "Mid-Left": "Mid-Left",
        "Center": "Center",
        "Mid-Right": "Mid-Right",
        "Bottom-Left": "Bottom-Left",
        "Bottom-Center": "Bottom-Center",
        "Bottom-Right": "Bottom-Right",
    },
    "hi": {
        "Top-Left": "ऊपरी-बायाँ",
        "Top-Center": "ऊपरी-मध्य",
        "Top-Right": "ऊपरी-दायाँ",
        "Mid-Left": "मध्य-बायाँ",
        "Center": "केंद्र",
        "Mid-Right": "मध्य-दायाँ",
        "Bottom-Left": "निचला-बायाँ",
        "Bottom-Center": "निचला-मध्य",
        "Bottom-Right": "निचला-दायाँ",
    },
    "te": {
        "Top-Left": "పై-ఎడమ",
        "Top-Center": "పై-మధ్య",
        "Top-Right": "పై-కుడి",
        "Mid-Left": "మధ్య-ఎడమ",
        "Center": "కేంద్రం",
        "Mid-Right": "మధ్య-కుడి",
        "Bottom-Left": "కింది-ఎడమ",
        "Bottom-Center": "కింది-మధ్య",
        "Bottom-Right": "కింది-కుడి",
    },
}

TOKEN_MAX_AGE_SECONDS = 7 * 24 * 60 * 60
def _load_secret_key() -> str:
    """Env var wins; otherwise persist a generated key so sessions survive restarts."""
    env_key = os.environ.get("VERIFACT_SECRET_KEY")
    if env_key:
        return env_key
    key_file = Path(os.environ.get("VERIFACT_SECRET_FILE", BASE_DIR / ".verifact_secret"))
    if key_file.exists():
        return key_file.read_text().strip()
    key = secrets.token_hex(32)
    key_file.parent.mkdir(parents=True, exist_ok=True)
    key_file.write_text(key)
    try:
        key_file.chmod(0o600)
    except OSError:
        pass
    return key


SECRET_KEY = _load_secret_key()
token_serializer = URLSafeTimedSerializer(SECRET_KEY, salt="verifact-auth")

model: keras.Model | None = None
model_lock = threading.Lock()


def _strip_quantization_config(obj: Any) -> None:
    """Remove Keras >=3.13 quantization_config keys for Keras 3.12 compatibility."""
    if isinstance(obj, dict):
        obj.pop("quantization_config", None)
        for value in obj.values():
            _strip_quantization_config(value)
    elif isinstance(obj, list):
        for item in obj:
            _strip_quantization_config(item)


def load_deepfake_model(model_path: Path = MODEL_PATH) -> keras.Model:
    """Load the saved ResNet50 deepfake model and warm it up."""
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    try:
        loaded_model = keras.models.load_model(str(model_path), compile=False)
    except Exception as exc:
        if "quantization_config" not in str(exc):
            raise

        with zipfile.ZipFile(model_path, "r") as zin:
            config = json.loads(zin.read("config.json"))
            metadata = zin.read("metadata.json")
            weights = zin.read("model.weights.h5")

        _strip_quantization_config(config)

        with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
            tmp_path = Path(tmp.name)

        try:
            with zipfile.ZipFile(tmp_path, "w") as zout:
                zout.writestr("metadata.json", metadata)
                zout.writestr("config.json", json.dumps(config))
                zout.writestr("model.weights.h5", weights)
            loaded_model = keras.models.load_model(str(tmp_path), compile=False)
        finally:
            tmp_path.unlink(missing_ok=True)

    # Warm up both the full model graph and the Grad-CAM feature extractor.
    dummy_input = np.zeros((1, IMG_SIZE[0], IMG_SIZE[1], 3), dtype=np.float32)
    loaded_model(dummy_input, training=False)
    _compute_gradcam_tensors(loaded_model, dummy_input)
    return loaded_model


def init_db() -> None:
    """Initialize SQLite users and scan history tables."""
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scans (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_email TEXT NOT NULL,
                filename TEXT NOT NULL,
                classification TEXT NOT NULL,
                confidence REAL NOT NULL,
                prob_real REAL NOT NULL,
                prob_fake REAL NOT NULL,
                peak_region TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                thumbnail_b64 TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        conn.commit()


def _get_user_by_email(email: str) -> dict[str, Any] | None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        row = conn.execute(
            "SELECT id, name, email, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    return dict(row) if row else None


def _get_authenticated_user(request: Request) -> dict[str, Any] | None:
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    token = auth_header[len("Bearer ") :].strip()
    try:
        data = token_serializer.loads(token, max_age=TOKEN_MAX_AGE_SECONDS)
    except (BadSignature, SignatureExpired):
        return None
    user = _get_user_by_email(data["email"])
    if user is None:
        return None
    return {"name": user["name"], "email": user["email"]}


def _save_scan_record(
    user_email: str,
    filename: str,
    result: dict[str, Any],
    thumbnail_b64: str,
) -> int:
    meta = result["image_metadata"]
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            INSERT INTO scans (
                user_email, filename, classification, confidence,
                prob_real, prob_fake, peak_region, width, height, thumbnail_b64
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_email,
                filename,
                result["classification"],
                result["confidence"],
                result["probabilities"]["real"],
                result["probabilities"]["fake"],
                result["xai"]["peak_region"],
                meta["width"],
                meta["height"],
                thumbnail_b64,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)


def preprocess_image(image_bytes: bytes) -> np.ndarray:
    """Decode, orient, resize to (224, 224), and return float32 RGB array in [0, 255]."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img = img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
        arr = np.asarray(img, dtype=np.float32)
    return np.expand_dims(arr, axis=0)


def _cam_from_grads(conv_map: np.ndarray, grads: np.ndarray) -> np.ndarray:
    """Compute Grad-CAM++ spatial activation map normalized to [0, 1]."""
    grads_pos = np.maximum(grads, 0.0)
    grad_sq = grads * grads
    grad_cu = grad_sq * grads
    sum_conv = np.sum(conv_map * grad_cu, axis=(0, 1), keepdims=True)
    denom = 2.0 * grad_sq + sum_conv + 1e-8
    alpha = np.where(grads != 0.0, grad_sq / denom, 0.0)
    weights = np.sum(alpha * grads_pos, axis=(0, 1))

    # Fallback to vanilla Grad-CAM if Grad-CAM++ positive weights vanish
    if float(np.max(np.abs(weights))) < 1e-10:
        weights = np.mean(grads, axis=(0, 1))

    cam = np.sum(conv_map * weights, axis=-1)
    cam = np.maximum(cam, 0.0)
    max_val = float(np.max(cam))
    if max_val > 1e-8:
        cam = cam / max_val
    return cam.astype(np.float32)


def _compute_gradcam_tensors(
    loaded_model: keras.Model, batch: np.ndarray
) -> tuple[float, np.ndarray, np.ndarray]:
    """Run forward pass and compute Grad-CAM++ maps for Real (+logit) and Fake (-logit)."""
    x_pre = keras.applications.resnet50.preprocess_input(batch.copy())
    resnet_backbone = loaded_model.get_layer("resnet50")
    conv_out = resnet_backbone(x_pre, training=False)

    with tf.GradientTape(persistent=True) as tape:
        tape.watch(conv_out)
        h = conv_out
        for layer_name in HEAD_HIDDEN_LAYERS:
            h = loaded_model.get_layer(layer_name)(h, training=False)
        dense_out = loaded_model.get_layer("dense_2")
        logit = (tf.matmul(h, dense_out.kernel) + dense_out.bias)[0, 0]
        neg_logit = -logit
        prob_real_tensor = tf.sigmoid(logit)

    grads_real = tape.gradient(logit, conv_out)[0].numpy()
    grads_fake = tape.gradient(neg_logit, conv_out)[0].numpy()
    del tape

    conv_np = conv_out[0].numpy()
    prob_real = float(np.clip(prob_real_tensor.numpy(), 0.0, 1.0))
    cam_real = _cam_from_grads(conv_np, grads_real)
    cam_fake = _cam_from_grads(conv_np, grads_fake)
    return prob_real, cam_real, cam_fake


def _encode_pil_png_data_url(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG", optimize=True)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _encode_thumbnail_b64(pil_img: Image.Image) -> str:
    thumb = pil_img.copy()
    thumb.thumbnail((96, 96), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=75)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def _render_heatmap_rgba(cam_7x7: np.ndarray, size: tuple[int, int]) -> str:
    """Upsample 7x7 Grad-CAM++ map and encode as transparent-to-hot RGBA PNG."""
    cam_img = Image.fromarray(np.uint8(np.clip(cam_7x7, 0.0, 1.0) * 255.0), mode="L")
    cam_resized = cam_img.resize(size, Image.Resampling.BICUBIC)
    val = np.asarray(cam_resized, dtype=np.float32) / 255.0

    # Smooth thermal gradient: transparent blue -> cyan -> amber -> crimson -> warm white
    stops = np.array([0.0, 0.25, 0.50, 0.75, 1.0], dtype=np.float32)
    r = np.interp(val, stops, [16.0, 32.0, 245.0, 239.0, 255.0])
    g = np.interp(val, stops, [24.0, 155.0, 185.0, 68.0, 242.0])
    b = np.interp(val, stops, [64.0, 245.0, 32.0, 68.0, 200.0])
    # Suppress very low activations so background stays clean when overlaid
    alpha = np.where(val < 0.12, val * 180.0, 22.0 + (val ** 0.85) * 215.0)

    rgba = np.stack([r, g, b, np.clip(alpha, 0.0, 238.0)], axis=-1).astype(np.uint8)
    return _encode_pil_png_data_url(Image.fromarray(rgba, mode="RGBA"))


def _compute_ela_and_texture(
    preview_img: Image.Image,
) -> tuple[str, float, float, float]:
    """Compute Error Level Analysis (ELA) map, anomaly scores, and Laplacian sharpness."""
    jpeg_buf = io.BytesIO()
    preview_img.save(jpeg_buf, format="JPEG", quality=90)
    jpeg_buf.seek(0)
    with Image.open(jpeg_buf) as recompressed:
        recompressed_rgb = recompressed.convert("RGB")
        orig_arr = np.asarray(preview_img, dtype=np.float32)
        recomp_arr = np.asarray(recompressed_rgb, dtype=np.float32)

    diff = np.abs(orig_arr - recomp_arr)
    diff_mag = np.mean(diff, axis=-1)
    ela_mean_energy = round(float(np.mean(diff_mag)), 2)
    ela_peak_anomaly = round(float(np.percentile(diff_mag, 99.0)), 2)

    # Normalize ELA visually with adaptive amplification
    scale = max(float(np.percentile(diff_mag, 99.5)), 8.0)
    ela_norm = np.clip(diff_mag / scale, 0.0, 1.0)

    stops = np.array([0.0, 0.30, 0.65, 1.0], dtype=np.float32)
    r = np.interp(ela_norm, stops, [10.0, 36.0, 195.0, 255.0])
    g = np.interp(ela_norm, stops, [14.0, 130.0, 65.0, 225.0])
    b = np.interp(ela_norm, stops, [28.0, 215.0, 240.0, 130.0])
    ela_rgb = np.stack([r, g, b], axis=-1).astype(np.uint8)
    ela_data_url = _encode_pil_png_data_url(Image.fromarray(ela_rgb, mode="RGB"))

    # Discrete Laplacian variance on grayscale preview for texture/sharpness analysis
    gray = np.asarray(preview_img.convert("L"), dtype=np.float32)
    padded = np.pad(gray, 1, mode="edge")
    lap = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * padded[1:-1, 1:-1]
    )
    sharpness_index = round(float(np.var(lap)), 1)
    return ela_data_url, ela_mean_energy, ela_peak_anomaly, sharpness_index


def _compute_spatial_metrics(cam_7x7: np.ndarray) -> dict[str, Any]:
    """Summarize 7x7 Grad-CAM++ map into a 3x3 zone matrix and concentration stats."""
    cam_9x9 = np.asarray(
        Image.fromarray(np.uint8(np.clip(cam_7x7, 0.0, 1.0) * 255.0), mode="L").resize(
            (9, 9), Image.Resampling.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0

    grid_raw = np.zeros((3, 3), dtype=np.float32)
    for row in range(3):
        for col in range(3):
            patch = cam_9x9[row * 3 : (row + 1) * 3, col * 3 : (col + 1) * 3]
            grid_raw[row, col] = float(np.mean(patch))

    total = float(np.sum(grid_raw))
    if total > 1e-8:
        grid_pct = (grid_raw / total) * 100.0
    else:
        grid_pct = np.full((3, 3), 100.0 / 9.0, dtype=np.float32)

    peak_idx = int(np.argmax(grid_pct))
    peak_row, peak_col = divmod(peak_idx, 3)
    peak_region = ZONE_LABELS[peak_row][peak_col]

    # Center vs border focus ratio
    center_val = float(grid_raw[1, 1])
    border_vals = [
        float(grid_raw[r, c])
        for r in range(3)
        for c in range(3)
        if not (r == 1 and c == 1)
    ]
    border_mean = max(float(np.mean(border_vals)), 1e-6)
    center_focus_ratio = round(center_val / border_mean, 2)

    hotspot_coverage_pct = round(float(np.mean(cam_7x7 >= 0.50)) * 100.0, 1)
    attention_concentration = round(float(grid_pct[peak_row, peak_col]), 1)

    zone_grid = [
        {
            "id": ZONE_LABELS[r][c],
            "weight": round(float(grid_pct[r, c]), 1),
            "is_peak": (r == peak_row and c == peak_col),
        }
        for r in range(3)
        for c in range(3)
    ]

    return {
        "peak_region": peak_region,
        "zone_grid": zone_grid,
        "hotspot_coverage_pct": hotspot_coverage_pct,
        "attention_concentration_pct": attention_concentration,
        "center_focus_ratio": center_focus_ratio,
    }


def _build_explanations(
    classification: str,
    prob_real_pct: float,
    prob_fake_pct: float,
    peak_region: str,
    hotspot_coverage_pct: float,
    ela_mean_energy: float,
) -> dict[str, str]:
    reg_en = ZONE_LABELS_I18N["en"][peak_region]
    reg_hi = ZONE_LABELS_I18N["hi"][peak_region]
    reg_te = ZONE_LABELS_I18N["te"][peak_region]

    if classification == "REAL":
        return {
            "en": (
                f"ResNet50 classifies this image as genuine ({prob_real_pct:.1f}% Real vs {prob_fake_pct:.1f}% Fake). "
                f"Grad-CAM++ attention centered primarily on the {reg_en} zone ({hotspot_coverage_pct:.1f}% active area), "
                f"with an Error Level Analysis (ELA) residual mean of {ela_mean_energy:.2f}."
            ),
            "hi": (
                f"ResNet50 इस चित्र को असली मानता है (असली: {prob_real_pct:.1f}%, नकली: {prob_fake_pct:.1f}%)। "
                f"Grad-CAM++ हीटमैप मुख्य रूप से {reg_hi} क्षेत्र ({hotspot_coverage_pct:.1f}% सक्रिय क्षेत्र) पर केंद्रित रहा, "
                f"और ELA अवशिष्ट औसत {ela_mean_energy:.2f} रहा।"
            ),
            "te": (
                f"ResNet50 ఈ చిత్రాన్ని నిజమైనదిగా గుర్తించింది (నిజం: {prob_real_pct:.1f}%, నకిలీ: {prob_fake_pct:.1f}%). "
                f"Grad-CAM++ దృష్టి ప్రధానంగా {reg_te} ప్రాంతంపై ({hotspot_coverage_pct:.1f}% క్రియాశీల ప్రాంతం) కేంద్రీకృతమైంది, "
                f"మరియు ELA అవశేష సగటు {ela_mean_energy:.2f}గా ఉంది."
            ),
        }
    if classification == "FAKE":
        return {
            "en": (
                f"ResNet50 detected manipulation or synthetic artifacts ({prob_fake_pct:.1f}% Fake vs {prob_real_pct:.1f}% Real). "
                f"Grad-CAM++ localized the strongest anomaly cues in the {reg_en} region ({hotspot_coverage_pct:.1f}% high-attention coverage), "
                f"with an ELA compression residual of {ela_mean_energy:.2f}."
            ),
            "hi": (
                f"ResNet50 ने इस चित्र में हेरफेर या AI जनित संकेत पाए हैं (नकली: {prob_fake_pct:.1f}%, असली: {prob_real_pct:.1f}%)। "
                f"Grad-CAM++ ने सबसे मजबूत विसंगति संकेत {reg_hi} क्षेत्र ({hotspot_coverage_pct:.1f}% उच्च-ध्यान क्षेत्र) में दिखाए, "
                f"और ELA अवशिष्ट मान {ela_mean_energy:.2f} रहा।"
            ),
            "te": (
                f"ResNet50 ఈ చిత్రంలో మార్పులు లేదా AI సృష్టి సంకేతాలను గుర్తించింది (నకిలీ: {prob_fake_pct:.1f}%, నిజం: {prob_real_pct:.1f}%). "
                f"Grad-CAM++ అత్యధిక అసంగత సంకేతాలను {reg_te} ప్రాంతంలో ({hotspot_coverage_pct:.1f}% అధిక దృష్టి ప్రాంతం) చూపింది, "
                f"మరియు ELA విలువ {ela_mean_energy:.2f}గా ఉంది."
            ),
        }
    return {
        "en": (
            f"ResNet50 returned a borderline score ({prob_real_pct:.1f}% Real vs {prob_fake_pct:.1f}% Fake). "
            f"Grad-CAM++ focused mostly on the {reg_en} region ({hotspot_coverage_pct:.1f}% coverage, ELA residual {ela_mean_energy:.2f}); "
            f"inspect the heatmap and ELA tabs for closer manual verification."
        ),
        "hi": (
            f"ResNet50 का परिणाम सीमा रेखा पर है (असली: {prob_real_pct:.1f}%, नकली: {prob_fake_pct:.1f}%)। "
            f"Grad-CAM++ मुख्य रूप से {reg_hi} क्षेत्र ({hotspot_coverage_pct:.1f}% क्षेत्र, ELA {ela_mean_energy:.2f}) पर केंद्रित रहा; "
            f"सटीक जाँच के लिए हीटमैप और ELA दृश्य देखें।"
        ),
        "te": (
            f"ResNet50 ఫలితం సరిహద్దు స్థాయిలో ఉంది (నిజం: {prob_real_pct:.1f}%, నకిలీ: {prob_fake_pct:.1f}%). "
            f"Grad-CAM++ ప్రధానంగా {reg_te} ప్రాంతంపై ({hotspot_coverage_pct:.1f}% ప్రాంతం, ELA {ela_mean_energy:.2f}) దృష్టి పెట్టింది; "
            f"మరింత పరిశీలన కోసం హీట్‌మ్యాప్ మరియు ELA వీక్షణలను చూడండి."
        ),
    }


# ----------------------------------------------------------------------------
# Extra interpretability: occlusion sensitivity, deletion test, MC-dropout
# ----------------------------------------------------------------------------
GRID = 7                      # ResNet50 conv5 grid at 224px input
CELL = IMG_SIZE[0] // GRID    # 32px per cell, matches the CAM grid exactly
IMAGENET_MEAN_RGB = np.array([123.7, 116.8, 103.9], dtype=np.float32)
MC_SAMPLES = 30
DELETION_STEPS = [0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30]  # cells removed (of 49)


def _forward_logits(loaded_model: keras.Model, raw_batch: np.ndarray, mc_dropout: bool = False, chunk: int = 8) -> np.ndarray:
    """Raw 0-255 RGB batch -> Real logits, same path as Grad-CAM. Chunked to bound memory."""
    d = loaded_model.get_layer("dense_2")
    outs = []
    for i in range(0, len(raw_batch), chunk):
        x = keras.applications.resnet50.preprocess_input(raw_batch[i:i + chunk].copy())
        h = loaded_model.get_layer("resnet50")(x, training=False)
        for name in HEAD_HIDDEN_LAYERS:
            # BatchNorm stays in inference mode; only Dropout is stochastic.
            h = loaded_model.get_layer(name)(h, training=(mc_dropout and name == "dropout"))
        outs.append((tf.matmul(h, d.kernel) + d.bias).numpy().reshape(-1))
    return np.concatenate(outs)


_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy 2.x / 1.x


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _mask_cells(base: np.ndarray, cells: list[int]) -> np.ndarray:
    out = base.copy()
    for idx in cells:
        r, c = divmod(int(idx), GRID)
        out[r * CELL:(r + 1) * CELL, c * CELL:(c + 1) * CELL, :] = IMAGENET_MEAN_RGB
    return out


def _mc_dropout_uncertainty(loaded_model: keras.Model, batch: np.ndarray) -> dict[str, Any]:
    """Predictive spread from stochastic dropout passes (backbone runs once, head N times)."""
    x = keras.applications.resnet50.preprocess_input(batch.copy())
    feats = loaded_model.get_layer("resnet50")(x, training=False)
    feats = tf.repeat(feats, MC_SAMPLES, axis=0)
    h = feats
    for name in HEAD_HIDDEN_LAYERS:
        h = loaded_model.get_layer(name)(h, training=(name == "dropout"))
    d = loaded_model.get_layer("dense_2")
    probs = _sigmoid((tf.matmul(h, d.kernel) + d.bias).numpy().reshape(-1))
    lo, hi = float(np.percentile(probs, 5)), float(np.percentile(probs, 95))

    def bucket(p: float) -> str:
        return "REAL" if p >= REAL_THRESHOLD else "FAKE" if p <= FAKE_THRESHOLD else "UNCERTAIN"

    return {
        "samples": MC_SAMPLES,
        "mean_real_pct": round(float(np.mean(probs)) * 100, 2),
        "std_pct": round(float(np.std(probs)) * 100, 2),
        "ci_low_real_pct": round(lo * 100, 2),
        "ci_high_real_pct": round(hi * 100, 2),
        "stable": bucket(lo) == bucket(hi),
    }


def _occlusion_and_faithfulness(
    loaded_model: keras.Model,
    batch: np.ndarray,
    cam: np.ndarray,
    target_is_real: bool,
    prob_real: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Model-agnostic cross-check of the Grad-CAM map.

    * Occlusion: grey out each 32px cell, measure the drop in the predicted class.
    * Deletion: remove cells in CAM order vs random order; a faithful map makes
      the predicted-class probability fall faster than random removal.
    """
    base = batch[0]
    sign = 1.0 if target_is_real else -1.0

    def target_prob(logits: np.ndarray) -> np.ndarray:
        p = _sigmoid(logits)
        return p if target_is_real else 1.0 - p

    base_target = prob_real if target_is_real else 1.0 - prob_real

    # --- occlusion sensitivity (49 passes) ---
    occluded = np.stack([_mask_cells(base, [i]) for i in range(GRID * GRID)])
    occ_target = target_prob(_forward_logits(loaded_model, occluded))
    drop = np.maximum(base_target - occ_target, 0.0).reshape(GRID, GRID).astype(np.float32)
    occ_map = drop / drop.max() if drop.max() > 1e-6 else drop

    # --- deletion curves ---
    cam_order = list(np.argsort(-cam.reshape(-1)))
    rng = np.random.default_rng(7)
    rand_order = list(rng.permutation(GRID * GRID))

    def curve(order: list[int]) -> list[float]:
        imgs = np.stack([_mask_cells(base, order[:k]) for k in DELETION_STEPS])
        return [float(v) for v in target_prob(_forward_logits(loaded_model, imgs))]

    cam_curve, rand_curve = curve(cam_order), curve(rand_order)
    xs = np.array(DELETION_STEPS, dtype=np.float32) / (GRID * GRID)
    auc_cam = float(_trapezoid(cam_curve, xs))
    auc_rand = float(_trapezoid(rand_curve, xs))
    span = max(xs[-1], 1e-6)
    auc_cam, auc_rand = auc_cam / span, auc_rand / span  # mean prob across the sweep

    cam_flat, occ_flat = cam.reshape(-1), occ_map.reshape(-1)
    if np.std(cam_flat) > 1e-8 and np.std(occ_flat) > 1e-8:
        agreement = float(np.corrcoef(cam_flat, occ_flat)[0, 1])
    else:
        agreement = 0.0

    gap = auc_rand - auc_cam  # positive = CAM-guided deletion hurts more than random
    verdict = "faithful" if gap > 0.08 else "partial" if gap > 0.02 else "weak"

    return occ_map, {
        "steps_pct": [round(float(v) * 100, 1) for v in xs],
        "cam_curve_pct": [round(v * 100, 1) for v in cam_curve],
        "random_curve_pct": [round(v * 100, 1) for v in rand_curve],
        "auc_cam": round(float(auc_cam), 3),
        "auc_random": round(float(auc_rand), 3),
        "gap": round(float(gap), 3),
        "agreement_r": round(float(agreement), 2),
        "verdict": verdict,
    }


def predict_image(
    image_bytes: bytes, language: str = "en"
) -> tuple[dict[str, Any], str]:
    """Run ResNet50 inference, Grad-CAM++ XAI heatmaps, and ELA forensic analysis."""
    if model is None:
        raise RuntimeError("Model is not loaded.")

    with Image.open(io.BytesIO(image_bytes)) as raw_img:
        orig_format = raw_img.format or "UNKNOWN"
        oriented = ImageOps.exif_transpose(raw_img).convert("RGB")
        orig_w, orig_h = oriented.size

        preview_img = oriented.copy()
        preview_img.thumbnail((PREVIEW_MAX_SIDE, PREVIEW_MAX_SIDE), Image.Resampling.BILINEAR)
        prev_size = preview_img.size

        model_img = oriented.resize(IMG_SIZE, Image.Resampling.BILINEAR)
        batch = np.expand_dims(np.asarray(model_img, dtype=np.float32), axis=0)
        thumbnail_b64 = _encode_thumbnail_b64(oriented)

    with model_lock:
        prob_real, cam_real, cam_fake = _compute_gradcam_tensors(model, batch)

    prob_fake = 1.0 - prob_real

    if prob_real >= REAL_THRESHOLD:
        classification = "REAL"
        confidence = round(prob_real * 100.0, 2)
        cam_primary = cam_real
    elif prob_real <= FAKE_THRESHOLD:
        classification = "FAKE"
        confidence = round(prob_fake * 100.0, 2)
        cam_primary = cam_fake
    else:
        classification = "UNCERTAIN"
        confidence = round(max(prob_real, prob_fake) * 100.0, 2)
        cam_primary = cam_fake if prob_fake >= prob_real else cam_real

    target_is_real = cam_primary is cam_real
    with model_lock:
        uncertainty = _mc_dropout_uncertainty(model, batch)
        occ_map, faithfulness = _occlusion_and_faithfulness(
            model, batch, cam_primary, target_is_real, prob_real
        )
    heatmap_occlusion_url = _render_heatmap_rgba(occ_map, prev_size)

    heatmap_predicted_url = _render_heatmap_rgba(cam_primary, prev_size)
    heatmap_fake_url = _render_heatmap_rgba(cam_fake, prev_size)
    heatmap_real_url = _render_heatmap_rgba(cam_real, prev_size)
    ela_map_url, ela_mean, ela_peak, sharpness_index = _compute_ela_and_texture(preview_img)

    spatial = _compute_spatial_metrics(cam_primary)
    prob_real_pct = round(prob_real * 100.0, 2)
    prob_fake_pct = round(prob_fake * 100.0, 2)

    explanations = _build_explanations(
        classification=classification,
        prob_real_pct=prob_real_pct,
        prob_fake_pct=prob_fake_pct,
        peak_region=spatial["peak_region"],
        hotspot_coverage_pct=spatial["hotspot_coverage_pct"],
        ela_mean_energy=ela_mean,
    )
    lang = language if language in explanations else "en"

    result = {
        "classification": classification,
        "confidence": confidence,
        "probabilities": {
            "real": prob_real_pct,
            "fake": prob_fake_pct,
        },
        "raw_score": round(prob_real, 6),
        "model": MODEL_PATH.name,
        "explanation": explanations[lang],
        "explanations": explanations,
        "xai": {
            "method": "Grad-CAM++ + Occlusion + ELA",
            "heatmaps": {
                "predicted": heatmap_predicted_url,
                "fake": heatmap_fake_url,
                "real": heatmap_real_url,
                "ela": ela_map_url,
                "occlusion": heatmap_occlusion_url,
            },
            "uncertainty": uncertainty,
            "faithfulness": faithfulness,
            "peak_region": spatial["peak_region"],
            "zone_grid": spatial["zone_grid"],
            "hotspot_coverage_pct": spatial["hotspot_coverage_pct"],
            "attention_concentration_pct": spatial["attention_concentration_pct"],
            "center_focus_ratio": spatial["center_focus_ratio"],
            "ela_mean_energy": ela_mean,
            "ela_peak_anomaly": ela_peak,
            "sharpness_index": sharpness_index,
        },
        "image_metadata": {
            "width": orig_w,
            "height": orig_h,
            "format": orig_format,
            "file_size_kb": round(len(image_bytes) / 1024.0, 1),
        },
    }
    return result, thumbnail_b64


@asynccontextmanager
async def lifespan(_app: Starlette):
    global model
    init_db()
    model = load_deepfake_model()
    yield
    model = None


async def serve_frontend(_request: Request) -> HTMLResponse:
    if not FRONTEND_PATH.exists():
        return HTMLResponse("<h1>frontend.html not found</h1>", status_code=404)
    return HTMLResponse(FRONTEND_PATH.read_text(encoding="utf-8"))


async def health(_request: Request) -> JSONResponse:
    return JSONResponse(
        {
            "status": "ok",
            "model_loaded": model is not None,
            "model_file": MODEL_PATH.name,
            "input_size": list(IMG_SIZE),
            "class_mapping": CLASS_NAMES,
            "xai_enabled": True,
        }
    )


async def signup(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "invalidRequest"}, status_code=400)

    name = str(payload.get("name", "")).strip()
    email = str(payload.get("email", "")).strip().lower()
    password = str(payload.get("password", ""))

    if not name or not email or len(password) < 6:
        return JSONResponse({"error": "invalidSignupData"}, status_code=400)

    if _get_user_by_email(email) is not None:
        return JSONResponse({"error": "accountExists"}, status_code=409)

    password_hash = generate_password_hash(password)
    try:
        with sqlite3.connect(DB_PATH) as conn:
            conn.execute(
                "INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                (name, email, password_hash),
            )
            conn.commit()
    except sqlite3.IntegrityError:
        return JSONResponse({"error": "accountExists"}, status_code=409)

    return JSONResponse(
        {
            "message": "registrationSuccess",
            "user": {"name": name, "email": email},
        },
        status_code=201,
    )


async def login(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
    except Exception:
        return JSONResponse({"error": "invalidRequest"}, status_code=400)

    email = str(payload.get("email", "")).strip().lower()
    password = str(payload.get("password", ""))

    user = _get_user_by_email(email)
    if user is None or not check_password_hash(user["password_hash"], password):
        return JSONResponse({"error": "invalidLogin"}, status_code=401)

    token = token_serializer.dumps({"email": user["email"], "name": user["name"]})
    return JSONResponse(
        {
            "token": token,
            "user": {"name": user["name"], "email": user["email"]},
        }
    )


async def me(request: Request) -> JSONResponse:
    user = _get_authenticated_user(request)
    if user is None:
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    return JSONResponse({"user": user})


async def get_history(request: Request) -> JSONResponse:
    user = _get_authenticated_user(request)
    if user is None:
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, filename, classification, confidence, prob_real, prob_fake,
                   peak_region, width, height, thumbnail_b64, created_at
            FROM scans
            WHERE user_email = ?
            ORDER BY id DESC
            LIMIT 24
            """,
            (user["email"],),
        ).fetchall()

    return JSONResponse({"scans": [dict(r) for r in rows]})


async def delete_history_item(request: Request) -> JSONResponse:
    user = _get_authenticated_user(request)
    if user is None:
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    scan_id = request.path_params.get("scan_id")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "DELETE FROM scans WHERE id = ? AND user_email = ?",
            (scan_id, user["email"]),
        )
        conn.commit()
    return JSONResponse({"deleted": True})


async def clear_history(request: Request) -> JSONResponse:
    user = _get_authenticated_user(request)
    if user is None:
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("DELETE FROM scans WHERE user_email = ?", (user["email"],))
        conn.commit()
    return JSONResponse({"cleared": True})


RATE_WINDOW_S, RATE_MAX = 60, 20
_rate_hits: dict[str, list[float]] = {}


def _rate_limited(key: str) -> bool:
    now = time.monotonic()
    hits = [t for t in _rate_hits.get(key, []) if now - t < RATE_WINDOW_S]
    limited = len(hits) >= RATE_MAX
    if not limited:
        hits.append(now)
    _rate_hits[key] = hits
    return limited


async def analyze_image(request: Request) -> JSONResponse:
    client = request.client.host if request.client else "unknown"
    if _rate_limited(client):
        return JSONResponse({"error": "rateLimited"}, status_code=429)
    form = await request.form()
    upload = form.get("image")
    language = str(form.get("language") or "en").strip().lower()

    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "invalidImage"}, status_code=400)

    image_bytes = await upload.read()
    if not image_bytes:
        return JSONResponse({"error": "invalidImage"}, status_code=400)
    if len(image_bytes) > MAX_IMAGE_BYTES:
        return JSONResponse({"error": "sizeError"}, status_code=413)

    filename = getattr(upload, "filename", None) or "uploaded_image"

    try:
        result, thumbnail_b64 = await run_in_threadpool(predict_image, image_bytes, language)
    except UnidentifiedImageError:
        return JSONResponse({"error": "invalidImage"}, status_code=400)
    except Exception:
        return JSONResponse({"error": "analysisError"}, status_code=500)

    user = _get_authenticated_user(request)
    if user is not None:
        scan_id = _save_scan_record(user["email"], filename, result, thumbnail_b64)
        result["scan_id"] = scan_id

    return JSONResponse(result)


routes = [
    Route("/", serve_frontend, methods=["GET"]),
    Route("/api/health", health, methods=["GET"]),
    Route("/api/signup", signup, methods=["POST"]),
    Route("/api/login", login, methods=["POST"]),
    Route("/api/me", me, methods=["GET"]),
    Route("/api/history", get_history, methods=["GET"]),
    Route("/api/history", clear_history, methods=["DELETE"]),
    Route("/api/history/{scan_id:int}", delete_history_item, methods=["DELETE"]),
    Route("/api/analyze-image", analyze_image, methods=["POST"]),
]

app = Starlette(debug=False, routes=routes, lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend:app", host="127.0.0.1", port=5000, reload=False)
