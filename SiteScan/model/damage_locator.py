"""Real-time OpenCV pixel-level damage localization and visual inspection overlays.

Generates deterministic, image-derived visual annotations for every uploaded
building photo:
    1. Annotated bounding-box callouts highlighting candidate affected zones
    2. Smooth fused visual distress heatmap overlay
    3. High-contrast crack / fracture & edge blueprint overlay

Note: These overlays identify visual anomalies (cracks, rubble texture, dark
cavities/breaches, sharp edge clusters) directly from pixel data as a
preliminary visual aid. They do NOT certify structural safety or replace an
on-site licensed structural engineer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config import DAMAGE_INFO
from utils.image_utils import load_pil_image, pil_to_bgr_array

cv2.setNumThreads(0)


@dataclass
class DetectedZone:
    """Single highlighted candidate damage zone inside a building image."""

    zone_id: int
    label: str
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in original image coords
    area_pct: float  # % of total image pixels
    distress_score: float  # 0.0 - 100.0
    crack_score: float
    rubble_score: float
    cavity_score: float
    description: str


@dataclass
class LocalizationResult:
    """All visual inspection overlays and structured zone detections."""

    annotated_image: Image.Image
    heatmap_overlay: Image.Image
    crack_edge_overlay: Image.Image
    zones: List[DetectedZone] = field(default_factory=list)
    affected_area_pct: float = 0.0
    crack_intensity_pct: float = 0.0
    rubble_intensity_pct: float = 0.0
    cavity_intensity_pct: float = 0.0
    summary_text: str = ""
    findings: List[str] = field(default_factory=list)


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _normalize_map(arr: np.ndarray, high_percentile: float = 98.5) -> np.ndarray:
    """Safely normalize a float map into [0, 1] without blowing up flat images."""
    clean = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    clean = np.maximum(clean, 0.0)
    ref = float(np.percentile(clean, high_percentile))
    if ref <= 1e-5:
        return np.zeros_like(clean, dtype=np.float32)
    return np.clip(clean / ref, 0.0, 1.0)


def _load_label_font(size: int = 14) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(candidate, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def _zone_color(score: float, predicted_class: str) -> Tuple[int, int, int]:
    """Return intuitive severity RGB color for a zone callout."""
    if predicted_class == "No Damage" and score < 55:
        return _hex_to_rgb("#16A34A")
    if score >= 78:
        return _hex_to_rgb("#DC2626")
    if score >= 60:
        return _hex_to_rgb("#F97316")
    return _hex_to_rgb("#EAB308")


def _classify_zone_type(
    crack_s: float, rubble_s: float, cavity_s: float
) -> Tuple[str, str]:
    """Determine dominant visual cue inside a detected region."""
    scores = {
        "crack": crack_s,
        "rubble": rubble_s,
        "cavity": cavity_s,
    }
    top_key = max(scores, key=scores.get)
    top_val = scores[top_key]
    spread = top_val - sorted(scores.values())[-2]

    if spread < 0.08:
        return (
            "Mixed Structural Distress",
            "Combination of fractured edges, rough texture, and shadowed openings.",
        )
    if top_key == "crack":
        return (
            "Crack / Fracture Cluster",
            "Concentrated sharp fissures, broken edges, or linear surface cracking.",
        )
    if top_key == "rubble":
        return (
            "Debris / Rubble Texture",
            "Irregular high-frequency surface chaos typical of collapsed masonry or debris.",
        )
    return (
        "Cavity / Possible Breach",
        "Dark recessed void or charred area adjacent to high-contrast structural edges.",
    )


def _draw_corner_box(
    draw: ImageDraw.ImageDraw,
    bbox: Tuple[int, int, int, int],
    color: Tuple[int, int, int],
    thickness: int = 3,
) -> None:
    """Draw a sleek bounding box with crisp tactical corner brackets."""
    x1, y1, x2, y2 = bbox
    draw.rectangle([x1, y1, x2, y2], outline=color, width=max(2, thickness - 1))
    blen = max(10, min(26, (x2 - x1) // 4, (y2 - y1) // 4))
    w = thickness + 2
    # Top-left
    draw.line([(x1, y1), (x1 + blen, y1)], fill=color, width=w)
    draw.line([(x1, y1), (x1, y1 + blen)], fill=color, width=w)
    # Top-right
    draw.line([(x2 - blen, y1), (x2, y1)], fill=color, width=w)
    draw.line([(x2, y1), (x2, y1 + blen)], fill=color, width=w)
    # Bottom-left
    draw.line([(x1, y2), (x1 + blen, y2)], fill=color, width=w)
    draw.line([(x1, y2 - blen), (x1, y2)], fill=color, width=w)
    # Bottom-right
    draw.line([(x2 - blen, y2), (x2, y2)], fill=color, width=w)
    draw.line([(x2, y2 - blen), (x2, y2)], fill=color, width=w)


def analyze_and_highlight_damage(
    source: bytes | str | Image.Image,
    predicted_class: str = "Minor Damage",
    sensitivity: float = 0.55,
    heatmap_opacity: float = 0.44,
    max_zones: int = 6,
    show_boxes: bool = True,
) -> LocalizationResult:
    """Detect and visually highlight candidate damaged regions in a building photo.

    Args:
        source: Image bytes, file path, or PIL Image.
        predicted_class: Classification label to calibrate display messaging.
        sensitivity: 0.25 (only most severe hotspots) to 0.85 (fine crack cues).
        heatmap_opacity: Blend strength for the attention heatmap overlay [0.15..0.80].
        max_zones: Maximum number of numbered bounding-box callouts.
        show_boxes: Whether to draw numbered bounding boxes on annotated_image.
    """
    sensitivity = float(np.clip(sensitivity, 0.20, 0.90))
    heatmap_opacity = float(np.clip(heatmap_opacity, 0.15, 0.80))

    pil_orig = load_pil_image(source)
    orig_w, orig_h = pil_orig.size
    orig_rgb = np.asarray(pil_orig, dtype=np.uint8)

    # Work at bounded resolution for fast, crisp interactive analysis
    max_side = 720
    scale = min(1.0, max_side / float(max(orig_w, orig_h)))
    work_w = max(96, int(round(orig_w * scale)))
    work_h = max(96, int(round(orig_h * scale)))

    bgr = pil_to_bgr_array(pil_orig)
    work_bgr = cv2.resize(bgr, (work_w, work_h), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2GRAY)
    gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

    # ------------------------------------------------------------------
    # Cue 1: Crack / Fissure & Sharp Fracture Density
    # Morphological black-hat reveals thin dark cracks on lighter masonry/concrete
    # ------------------------------------------------------------------
    k_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    blackhat = cv2.morphologyEx(gray_blur, cv2.MORPH_BLACKHAT, k_bh).astype(np.float32)
    edges_canny = cv2.Canny(gray_blur, 65, 165).astype(np.float32) / 255.0

    # Combine fine cracks + strong structural edge breaks
    crack_raw = 0.55 * _normalize_map(blackhat, 99.0) + 0.45 * cv2.GaussianBlur(
        edges_canny, (17, 17), 0
    )
    crack_map = _normalize_map(cv2.GaussianBlur(crack_raw, (21, 21), 0), 98.5)

    # ------------------------------------------------------------------
    # Cue 2: Rubble / Collapsed Texture Chaos
    # Local variance of Laplacian + Sobel gradient magnitude deviation
    # ------------------------------------------------------------------
    lap = np.abs(cv2.Laplacian(gray_blur, cv2.CV_32F, ksize=3))
    lap_energy = cv2.GaussianBlur(lap, (25, 25), 0)
    gx = cv2.Sobel(gray_blur, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_blur, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = cv2.magnitude(gx, gy)
    grad_mean = cv2.GaussianBlur(grad_mag, (25, 25), 0)
    grad_sq = cv2.GaussianBlur(grad_mag ** 2, (25, 25), 0)
    grad_std = np.sqrt(np.maximum(grad_sq - grad_mean ** 2, 0.0))

    rubble_raw = 0.55 * _normalize_map(lap_energy, 98.5) + 0.45 * _normalize_map(grad_std, 98.5)
    rubble_map = _normalize_map(rubble_raw, 98.5)

    # ------------------------------------------------------------------
    # Cue 3: Structural Cavity / Breach / Dark Opening near Edges
    # Multiplied by edge proximity so flat dark sky is suppressed
    # ------------------------------------------------------------------
    dark_mask = np.clip((95.0 - gray_blur.astype(np.float32)) / 95.0, 0.0, 1.0)
    edge_support = _normalize_map(cv2.GaussianBlur(edges_canny, (31, 31), 0), 96.0)
    cavity_raw = dark_mask * (0.25 + 0.75 * edge_support)
    cavity_map = _normalize_map(cv2.GaussianBlur(cavity_raw, (21, 21), 0), 98.5)

    # Fused visual distress map [0, 1]
    combined = 0.38 * crack_map + 0.38 * rubble_map + 0.24 * cavity_map
    combined = cv2.GaussianBlur(combined, (19, 19), 0)
    combined_norm = _normalize_map(combined, 99.0)

    # Smoothly feather outer frame margins so timestamps/watermarks/borders don't dominate
    margin_y = max(6, work_h // 20)
    margin_x = max(6, work_w // 28)
    vy = np.ones(work_h, dtype=np.float32)
    vx = np.ones(work_w, dtype=np.float32)
    vy[:margin_y] = np.linspace(0.25, 1.0, margin_y, dtype=np.float32)
    vy[-margin_y:] = np.linspace(1.0, 0.25, margin_y, dtype=np.float32)
    vx[:margin_x] = np.linspace(0.25, 1.0, margin_x, dtype=np.float32)
    vx[-margin_x:] = np.linspace(1.0, 0.25, margin_x, dtype=np.float32)
    combined_norm = combined_norm * np.outer(vy, vx)

    # Adaptive threshold mapped from sensitivity slider
    # Higher sensitivity -> lower threshold -> catches subtler cracks/debris
    thresh = float(np.clip(0.82 - 0.50 * sensitivity, 0.28, 0.74))
    binary_mask = (combined_norm >= thresh).astype(np.uint8) * 255
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, k_close)
    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, k_open)

    affected_area_pct = round(float(np.mean(binary_mask > 0)) * 100.0, 1)
    crack_intensity_pct = round(float(np.mean(crack_map > 0.45)) * 100.0, 1)
    rubble_intensity_pct = round(float(np.mean(rubble_map > 0.45)) * 100.0, 1)
    cavity_intensity_pct = round(float(np.mean(cavity_map > 0.45)) * 100.0, 1)

    # ------------------------------------------------------------------
    # Extract Top Connected Candidate Damage Zones
    # ------------------------------------------------------------------
    contours, _ = cv2.findContours(
        binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    total_work_px = float(work_w * work_h)
    min_blob_px = max(120.0, total_work_px * 0.008)
    raw_candidates: List[Dict[str, object]] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_blob_px:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        # Skip single giant box spanning almost the entire photo (unless collapsed)
        if w * h > total_work_px * 0.90 and len(contours) > 1:
            continue

        zone_mask = np.zeros((work_h, work_w), dtype=np.uint8)
        cv2.drawContours(zone_mask, [cnt], -1, 255, thickness=-1)
        m_bool = zone_mask > 0
        if not np.any(m_bool):
            continue

        c_s = float(np.mean(crack_map[m_bool]))
        r_s = float(np.mean(rubble_map[m_bool]))
        v_s = float(np.mean(cavity_map[m_bool]))
        distress_s = float(np.mean(combined_norm[m_bool])) * 100.0
        peak_s = float(np.percentile(combined_norm[m_bool], 90)) * 100.0
        score = round(min(99.0, 0.55 * distress_s + 0.45 * peak_s), 1)
        area_pct = round((area / total_work_px) * 100.0, 1)

        # Map back to original image pixel coordinates
        ox1 = int(np.clip(round(x / scale), 0, orig_w - 1))
        oy1 = int(np.clip(round(y / scale), 0, orig_h - 1))
        ox2 = int(np.clip(round((x + w) / scale), ox1 + 1, orig_w))
        oy2 = int(np.clip(round((y + h) / scale), oy1 + 1, orig_h))

        label, desc = _classify_zone_type(c_s, r_s, v_s)
        raw_candidates.append(
            {
                "bbox": (ox1, oy1, ox2, oy2),
                "area_pct": area_pct,
                "score": score,
                "crack_s": round(c_s * 100.0, 1),
                "rubble_s": round(r_s * 100.0, 1),
                "cavity_s": round(v_s * 100.0, 1),
                "label": label,
                "description": desc,
                "rank": score * (0.65 + 0.35 * min(area_pct / 15.0, 1.5)),
            }
        )

    raw_candidates.sort(key=lambda d: float(d["rank"]), reverse=True)
    zones: List[DetectedZone] = []
    for idx, c in enumerate(raw_candidates[:max_zones], start=1):
        zones.append(
            DetectedZone(
                zone_id=idx,
                label=str(c["label"]),
                bbox=c["bbox"],  # type: ignore[arg-type]
                area_pct=float(c["area_pct"]),
                distress_score=float(c["score"]),
                crack_score=float(c["crack_s"]),
                rubble_score=float(c["rubble_s"]),
                cavity_score=float(c["cavity_s"]),
                description=str(c["description"]),
            )
        )

    # ------------------------------------------------------------------
    # Render Output 1: Smooth Fused Heatmap Overlay
    # ------------------------------------------------------------------
    hm_full = cv2.resize(combined_norm, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
    hm_uint8 = np.uint8(np.clip(hm_full * 255.0, 0, 255))
    hm_color_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_TURBO)
    hm_color_rgb = cv2.cvtColor(hm_color_bgr, cv2.COLOR_BGR2RGB)
    # Weight overlay by local distress so clean sky/background stays natural
    alpha_map = np.clip((hm_full - 0.14) / 0.86, 0.0, 1.0)[..., None] * heatmap_opacity
    hm_blended = np.uint8(
        np.clip(orig_rgb.astype(np.float32) * (1.0 - alpha_map) + hm_color_rgb.astype(np.float32) * alpha_map, 0, 255)
    )
    heatmap_overlay = Image.fromarray(hm_blended)

    # ------------------------------------------------------------------
    # Render Output 2: High-Contrast Crack / Edge Blueprint Overlay
    # ------------------------------------------------------------------
    full_gray = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY)
    full_edges = cv2.Canny(cv2.GaussianBlur(full_gray, (5, 5), 0), 55, 145)
    k_full_bh = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 13))
    full_bh = cv2.morphologyEx(full_gray, cv2.MORPH_BLACKHAT, k_full_bh)
    crack_highlight = (full_bh > max(18, int(48 - 28 * sensitivity))).astype(np.uint8) * 255
    # Restrict highlights slightly toward higher-distress zones to reduce background clutter
    crack_mask_clean = cv2.bitwise_and(
        crack_highlight,
        (hm_full > max(0.20, thresh - 0.18)).astype(np.uint8) * 255,
    )
    # Dark navy base canvas with subtle luminance + glowing cyan edges + orange/red cracks
    blueprint = np.zeros_like(orig_rgb)
    lum = (full_gray.astype(np.float32) * 0.28).astype(np.uint8)
    blueprint[:, :, 0] = np.clip(lum + 10, 0, 255)
    blueprint[:, :, 1] = np.clip(lum + 18, 0, 255)
    blueprint[:, :, 2] = np.clip(lum + 34, 0, 255)
    # Structural edges in cool cyan
    e_bool = full_edges > 0
    blueprint[e_bool] = [56, 189, 248]
    # Candidate cracks/fractures dilated slightly in bright orange-red
    c_dilated = cv2.dilate(crack_mask_clean, np.ones((2, 2), np.uint8), iterations=1) > 0
    blueprint[c_dilated] = [249, 115, 22]
    crack_edge_overlay = Image.fromarray(blueprint)

    # ------------------------------------------------------------------
    # Render Output 3: Annotated Building Image with Numbered Zones
    # ------------------------------------------------------------------
    annotated_rgba = pil_orig.convert("RGBA")
    tint_layer = Image.new("RGBA", (orig_w, orig_h), (0, 0, 0, 0))
    tint_draw = ImageDraw.Draw(tint_layer)
    box_draw = ImageDraw.Draw(annotated_rgba)

    font_size = max(13, min(22, int(round(min(orig_w, orig_h) * 0.032))))
    font = _load_label_font(font_size)

    if show_boxes and zones:
        for z in zones:
            color = _zone_color(z.distress_score, predicted_class)
            x1, y1, x2, y2 = z.bbox
            tint_draw.rectangle([x1, y1, x2, y2], fill=(*color, 34))
            _draw_corner_box(box_draw, z.bbox, (*color, 255), thickness=max(2, int(font_size / 5)))

            tag = f"Z{z.zone_id}  {z.label} ({z.distress_score:.0f})"
            tb = box_draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pad_x, pad_y = 7, 4
            pill_x1 = max(2, min(x1, orig_w - tw - pad_x * 2 - 4))
            pill_y1 = y1 - th - pad_y * 2 - 3 if y1 > th + 14 else y1 + 3
            pill_x2 = pill_x1 + tw + pad_x * 2
            pill_y2 = pill_y1 + th + pad_y * 2
            box_draw.rounded_rectangle(
                [pill_x1, pill_y1, pill_x2, pill_y2],
                radius=5,
                fill=(15, 23, 42, 232),
                outline=(*color, 255),
                width=2,
            )
            box_draw.text((pill_x1 + pad_x, pill_y1 + pad_y - 1), tag, font=font, fill=(255, 255, 255, 255))

    annotated_rgba = Image.alpha_composite(annotated_rgba, tint_layer)
    # Draw crisp bottom-left legend bar with severity indicator
    bar_h = max(28, int(round(orig_h * 0.065)))
    bar_draw = ImageDraw.Draw(annotated_rgba)
    sev_meta = DAMAGE_INFO.get(predicted_class, {"color": "#F97316", "priority": "Review"})
    sev_rgb = _hex_to_rgb(str(sev_meta["color"]))
    bar_draw.rectangle([0, orig_h - bar_h, orig_w, orig_h], fill=(15, 23, 42, 215))
    bar_draw.rectangle([0, orig_h - bar_h, 6, orig_h], fill=(*sev_rgb, 255))
    legend_font = _load_label_font(max(11, int(bar_h * 0.42)))
    legend_txt = (
        f"SiteScan Visual Localization  |  {predicted_class}  |  "
        f"{len(zones)} Zone(s) Highlighted  |  {affected_area_pct:.1f}% Area Flagged"
    )
    bar_draw.text((14, orig_h - int(bar_h * 0.72)), legend_txt, font=legend_font, fill=(248, 250, 252, 255))
    annotated_image = annotated_rgba.convert("RGB")

    # Human-friendly visual findings summary
    findings: List[str] = []
    if zones:
        dominant = zones[0].label
        findings.append(
            f"Highlighted **{len(zones)} candidate affected region(s)** covering **{affected_area_pct:.1f}%** of the image frame."
        )
        findings.append(
            f"Strongest anomaly detected in **Zone 1 ({dominant}, score {zones[0].distress_score:.0f}/100)**."
        )
    else:
        findings.append(
            "No contiguous high-distress regions exceeded the current sensitivity threshold. Try increasing detection sensitivity to inspect subtle surface cues."
        )

    if crack_intensity_pct >= 18.0:
        findings.append(f"Elevated **crack / sharp fracture density** ({crack_intensity_pct:.1f}% of frame).")
    if rubble_intensity_pct >= 20.0:
        findings.append(f"Noticeable **high-chaos debris / rubble texture** ({rubble_intensity_pct:.1f}% of frame).")
    if cavity_intensity_pct >= 12.0:
        findings.append(f"Detected **dark cavities / potential breaches** near structural edges ({cavity_intensity_pct:.1f}% of frame).")

    summary_text = (
        f"Visual analysis flagged {len(zones)} candidate damaged zone(s) "
        f"({affected_area_pct:.1f}% flagged area; crack cue {crack_intensity_pct:.1f}%, "
        f"rubble cue {rubble_intensity_pct:.1f}%, cavity cue {cavity_intensity_pct:.1f}%)."
    )

    return LocalizationResult(
        annotated_image=annotated_image,
        heatmap_overlay=heatmap_overlay,
        crack_edge_overlay=crack_edge_overlay,
        zones=zones,
        affected_area_pct=affected_area_pct,
        crack_intensity_pct=crack_intensity_pct,
        rubble_intensity_pct=rubble_intensity_pct,
        cavity_intensity_pct=cavity_intensity_pct,
        summary_text=summary_text,
        findings=findings,
    )
