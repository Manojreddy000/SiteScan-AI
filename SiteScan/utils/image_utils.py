"""Image loading, persistence, metadata extraction, and sample illustration helpers."""

from __future__ import annotations

import hashlib
import io
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from config import SAMPLE_IMAGES_DIR, UPLOADS_DIR


def load_pil_image(source: bytes | Path | str | Image.Image) -> Image.Image:
    """Load an image source into an EXIF-corrected RGB Pillow Image."""
    if isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source)
    elif isinstance(source, (bytes, bytearray)):
        with Image.open(io.BytesIO(source)) as opened:
            img = ImageOps.exif_transpose(opened).copy()
    else:
        with Image.open(Path(source)) as opened:
            img = ImageOps.exif_transpose(opened).copy()

    if img.mode != "RGB":
        if img.mode in ("RGBA", "LA") or (
            img.mode == "P" and "transparency" in img.info
        ):
            rgba = img.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[-1])
            img = background
        else:
            img = img.convert("RGB")
    return img


def pil_to_bgr_array(img: Image.Image) -> np.ndarray:
    """Convert an RGB PIL image to an OpenCV BGR numpy array."""
    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def pil_image_to_png_bytes(img: Image.Image) -> bytes:
    """Serialize a Pillow Image into PNG bytes for downloads and caching."""
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _dms_to_decimal(dms, ref: str) -> Optional[float]:
    """Convert EXIF GPS DMS rational tuple into signed decimal degrees."""
    try:
        vals = [float(v) for v in dms]
        dec = vals[0] + vals[1] / 60.0 + vals[2] / 3600.0
        if str(ref).upper() in ("S", "W"):
            dec = -dec
        if -180.0 <= dec <= 180.0:
            return round(dec, 6)
    except Exception:
        return None
    return None


def extract_exif_gps(file_bytes: bytes) -> Optional[Tuple[float, float]]:
    """Extract (latitude, longitude) from JPEG/PNG EXIF GPS tags if present."""
    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            exif = img.getexif()
            if not exif:
                return None
            gps_info = None
            # Standard EXIF GPS IFD pointer tag is 34853 (0x8825)
            try:
                gps_ifd = exif.get_ifd(34853)
                if gps_ifd:
                    gps_info = gps_ifd
            except Exception:
                gps_info = exif.get(34853)
            if not isinstance(gps_info, dict):
                return None
            lat_dms = gps_info.get(2)
            lat_ref = gps_info.get(1)
            lon_dms = gps_info.get(4)
            lon_ref = gps_info.get(3)
            if lat_dms and lat_ref and lon_dms and lon_ref:
                lat = _dms_to_decimal(lat_dms, lat_ref)
                lon = _dms_to_decimal(lon_dms, lon_ref)
                if lat is not None and lon is not None:
                    return lat, lon
    except Exception:
        return None
    return None


def save_uploaded_image(
    file_bytes: bytes,
    original_filename: str,
    target_dir: Optional[Path] = None,
) -> Path:
    """Persist an uploaded image under data/uploads/ with a collision-safe name."""
    dest_dir = Path(target_dir) if target_dir is not None else UPLOADS_DIR
    dest_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(original_filename).suffix.lower()
    if ext not in {".jpg", ".jpeg", ".png"}:
        ext = ".jpg"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    token = uuid.uuid4().hex[:8]
    safe_stem = "".join(
        ch if ch.isalnum() or ch in ("-", "_") else "_"
        for ch in Path(original_filename).stem
    )[:40]
    out_path = dest_dir / f"{stamp}_{safe_stem}_{token}{ext}"
    out_path.write_bytes(file_bytes)
    return out_path


def compute_image_quality(img: Image.Image) -> Dict[str, object]:
    """Compute objective OpenCV image quality diagnostics for user guidance."""
    bgr = pil_to_bgr_array(img)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    contrast = float(gray.std())
    width, height = img.size

    if blur_score < 40.0:
        sharpness_label = "Blurry (Low)"
    elif blur_score < 120.0:
        sharpness_label = "Moderate"
    else:
        sharpness_label = "Sharp"

    if brightness < 55.0:
        exposure_label = "Dark / Underexposed"
    elif brightness > 205.0:
        exposure_label = "Bright / Overexposed"
    else:
        exposure_label = "Balanced"

    return {
        "width": width,
        "height": height,
        "aspect_ratio": round(width / max(height, 1), 2),
        "blur_score": round(blur_score, 1),
        "sharpness_label": sharpness_label,
        "brightness": round(brightness, 1),
        "exposure_label": exposure_label,
        "contrast": round(contrast, 1),
    }


def compute_bytes_sha256(file_bytes: bytes) -> str:
    """Return short SHA-256 hash for deduplication keys in session state."""
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def ensure_sample_illustrations(output_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Generate clean architectural diagram images for explicit demo exploration.

    These are clearly stylized synthetic illustrations (NOT real disaster photos)
    used only when a user explicitly clicks 'Load Sample Demo Records'.
    """
    target = Path(output_dir) if output_dir is not None else SAMPLE_IMAGES_DIR
    target.mkdir(parents=True, exist_ok=True)
    files: Dict[str, Path] = {}

    specs: Dict[str, Tuple[str, str]] = {
        "No Damage": ("sample_no_damage.png", "Intact Structure"),
        "Minor Damage": ("sample_minor_damage.png", "Minor Facade Damage"),
        "Major Damage": ("sample_major_damage.png", "Major Structural Distress"),
        "Destroyed": ("sample_destroyed.png", "Severe / Collapsed Structure"),
    }

    for category, (fname, subtitle) in specs.items():
        fpath = target / fname
        files[category] = fpath
        if fpath.exists():
            continue

        w, h = 640, 420
        img = Image.new("RGB", (w, h), (226, 232, 240))
        draw = ImageDraw.Draw(img)

        # Sky gradient
        for y in range(280):
            t = y / 280.0
            r = int(148 + (226 - 148) * t)
            g = int(184 + (232 - 184) * t)
            b = int(224 + (240 - 224) * t)
            draw.line([(0, y), (w, y)], fill=(r, g, b))
        # Ground plane
        draw.rectangle([(0, 280), (w, h)], fill=(120, 128, 134))
        draw.rectangle([(0, 280), (w, 294)], fill=(90, 98, 105))

        if category == "No Damage":
            draw.rectangle([(150, 95), (490, 280)], fill=(241, 245, 249), outline=(71, 85, 105), width=3)
            draw.rectangle([(140, 82), (500, 98)], fill=(51, 65, 85))
            for row in range(3):
                for col in range(4):
                    x0 = 185 + col * 72
                    y0 = 118 + row * 48
                    draw.rectangle([(x0, y0), (x0 + 44, y0 + 30)], fill=(56, 130, 189), outline=(30, 58, 138), width=2)
            draw.rectangle([(296, 232), (344, 280)], fill=(71, 85, 105))

        elif category == "Minor Damage":
            draw.rectangle([(150, 95), (490, 280)], fill=(228, 224, 214), outline=(71, 85, 105), width=3)
            draw.rectangle([(140, 82), (500, 98)], fill=(71, 85, 105))
            for row in range(3):
                for col in range(4):
                    x0 = 185 + col * 72
                    y0 = 118 + row * 48
                    col_fill = (30, 41, 59) if (row == 1 and col == 2) else (72, 130, 175)
                    draw.rectangle([(x0, y0), (x0 + 44, y0 + 30)], fill=col_fill, outline=(51, 65, 85), width=2)
            # Superficial hairline cracks
            draw.line([(215, 102), (235, 145), (228, 175), (242, 200)], fill=(82, 82, 91), width=3)
            draw.line([(410, 190), (432, 225), (420, 260)], fill=(82, 82, 91), width=3)
            # Small debris on ground
            for dx, dy in [(170, 290), (200, 294), (445, 292), (465, 287)]:
                draw.rectangle([(dx, dy), (dx + 14, dy + 9)], fill=(100, 116, 139))

        elif category == "Major Damage":
            # Tilted / partially breached building
            draw.polygon([(155, 110), (470, 96), (485, 280), (145, 280)], fill=(185, 178, 168), outline=(55, 65, 81))
            draw.polygon([(140, 98), (330, 82), (345, 118), (138, 112)], fill=(71, 85, 105))
            # Collapsed corner breach
            draw.polygon([(360, 96), (470, 96), (485, 205), (410, 195), (380, 145)], fill=(52, 56, 62))
            for row in range(3):
                for col in range(3):
                    x0 = 180 + col * 68
                    y0 = 126 + row * 48
                    fill_c = (28, 32, 38) if (col == 2 or row == 0) else (90, 110, 128)
                    draw.rectangle([(x0, y0), (x0 + 40, y0 + 28)], fill=fill_c, outline=(40, 44, 52), width=2)
            # Deep structural cracks
            draw.line([(205, 112), (242, 172), (218, 224), (255, 278)], fill=(30, 30, 35), width=5)
            draw.line([(325, 120), (355, 185), (330, 260)], fill=(30, 30, 35), width=5)
            # Heavy rubble pile
            rubble = [(350, 240, 495, 310), (390, 215, 455, 275), (310, 272, 510, 320)]
            for box in rubble:
                draw.ellipse(box, fill=(88, 92, 98))
            for dx, dy in [(365, 262), (415, 248), (448, 274), (335, 286), (472, 290), (398, 295)]:
                draw.polygon([(dx, dy), (dx + 22, dy - 10), (dx + 28, dy + 12)], fill=(120, 124, 130))

        else:  # Destroyed
            # Heavily darker sky mood
            draw.rectangle([(0, 0), (w, 280)], fill=(96, 102, 112))
            # Collapsed rubble mound across footprint
            draw.polygon([(95, 295), (165, 200), (245, 220), (315, 172), (400, 208), (475, 185), (545, 295)], fill=(72, 74, 80))
            draw.polygon([(125, 295), (210, 225), (305, 198), (395, 232), (510, 295)], fill=(108, 105, 100))
            # Broken concrete slabs & rebar
            slabs = [
                [(175, 210), (295, 236), (288, 254), (168, 226)],
                [(310, 195), (435, 232), (425, 248), (300, 212)],
                [(240, 250), (370, 240), (374, 260), (244, 268)],
            ]
            for s in slabs:
                draw.polygon(s, fill=(148, 150, 154), outline=(45, 48, 52))
            for i in range(18):
                x0 = 130 + (i * 23) % 370
                y0 = 225 + (i * 17) % 65
                draw.line([(x0, y0), (x0 + 26, y0 - 24 + (i % 3) * 14)], fill=(40, 32, 30), width=3)
            for i in range(28):
                x0 = 110 + (i * 37) % 420
                y0 = 250 + (i * 19) % 58
                draw.rectangle([(x0, y0), (x0 + 18, y0 + 11)], fill=(64 + (i % 4) * 18, 66, 70))

        # Banner stamp marking it clearly as synthetic illustration
        draw.rectangle([(0, h - 54), (w, h)], fill=(15, 23, 42))
        draw.text((20, h - 42), f"SiteScan Sample Illustration  |  {subtitle}", fill=(248, 250, 252))
        draw.text((20, h - 22), "SYNTHETIC DIAGRAM FOR DEMO EXPLORATION ONLY (NOT A REAL PHOTO)", fill=(251, 146, 60))

        img.save(fpath, format="PNG")

    return files
