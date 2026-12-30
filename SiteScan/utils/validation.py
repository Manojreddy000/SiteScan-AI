"""Input validation utilities for uploaded images and form fields."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps, UnidentifiedImageError

from config import (
    ALLOWED_EXTENSIONS,
    MAX_FILE_SIZE_BYTES,
    MAX_FILE_SIZE_MB,
    MIN_IMAGE_DIM,
)


@dataclass
class ValidationResult:
    """Result of validating an uploaded image file."""

    is_valid: bool
    filename: str
    error_message: Optional[str] = None
    image_format: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    file_size_bytes: int = 0
    file_size_kb: float = 0.0
    mode: Optional[str] = None


def validate_image_bytes(
    filename: str,
    file_bytes: bytes,
    max_size_bytes: int = MAX_FILE_SIZE_BYTES,
) -> ValidationResult:
    """Validate uploaded image extension, file size, integrity, and dimensions."""
    clean_name = Path(filename or "").name.strip()
    if not clean_name:
        return ValidationResult(
            is_valid=False,
            filename="",
            error_message="Missing filename. Please upload a valid JPG, JPEG, or PNG image.",
        )

    ext = Path(clean_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(e.upper().lstrip(".") for e in ALLOWED_EXTENSIONS)
        return ValidationResult(
            is_valid=False,
            filename=clean_name,
            error_message=(
                f"Unsupported file format '{ext or 'unknown'}'. "
                f"Allowed formats: {allowed_str}."
            ),
        )

    if not file_bytes:
        return ValidationResult(
            is_valid=False,
            filename=clean_name,
            error_message="The uploaded file is empty (0 bytes).",
        )

    size_bytes = len(file_bytes)
    size_kb = round(size_bytes / 1024.0, 2)
    if size_bytes > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        return ValidationResult(
            is_valid=False,
            filename=clean_name,
            file_size_bytes=size_bytes,
            file_size_kb=size_kb,
            error_message=(
                f"File size ({size_bytes / (1024 * 1024):.2f} MB) exceeds the "
                f"{max_mb:.0f} MB maximum limit (default {MAX_FILE_SIZE_MB} MB)."
            ),
        )

    try:
        with Image.open(io.BytesIO(file_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(file_bytes)) as img:
            img_format = (img.format or "").upper()
            transposed = ImageOps.exif_transpose(img)
            width, height = transposed.size
            mode = transposed.mode
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return ValidationResult(
            is_valid=False,
            filename=clean_name,
            file_size_bytes=size_bytes,
            file_size_kb=size_kb,
            error_message=f"Corrupted or invalid image file: {exc}",
        )

    if img_format not in {"JPEG", "PNG", "JPG"}:
        return ValidationResult(
            is_valid=False,
            filename=clean_name,
            file_size_bytes=size_bytes,
            file_size_kb=size_kb,
            error_message=(
                f"File content is '{img_format or 'unknown'}', which does not match "
                "allowed image types (JPEG/PNG)."
            ),
        )

    if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
        return ValidationResult(
            is_valid=False,
            filename=clean_name,
            image_format=img_format,
            width=width,
            height=height,
            file_size_bytes=size_bytes,
            file_size_kb=size_kb,
            error_message=(
                f"Image resolution ({width}×{height} px) is too small. "
                f"Minimum required dimension is {MIN_IMAGE_DIM}×{MIN_IMAGE_DIM} px."
            ),
        )

    return ValidationResult(
        is_valid=True,
        filename=clean_name,
        image_format=img_format,
        width=width,
        height=height,
        file_size_bytes=size_bytes,
        file_size_kb=size_kb,
        mode=mode,
    )


def sanitize_text_input(text: str, max_length: int = 500) -> str:
    """Trim and length-cap plain user text input."""
    cleaned = (text or "").strip()
    if len(cleaned) > max_length:
        cleaned = cleaned[:max_length]
    return cleaned
