"""Professional A4 PDF assessment report generator using ReportLab."""

from __future__ import annotations

import io
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

from PIL import Image, ImageOps
from reportlab.graphics.shapes import Drawing, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import (
    APP_NAME,
    APP_TAGLINE,
    DAMAGE_CLASSES,
    DAMAGE_INFO,
    SAFETY_DISCLAIMER,
    THEME,
)


class ReportGenerationError(RuntimeError):
    """Raised when PDF report creation fails."""


def _hex_to_rl(hex_color: str) -> colors.Color:
    return colors.HexColor(hex_color)


def _prepare_image_stream(
    image_source: Optional[bytes | Path | str],
    max_width_px: int = 1000,
    max_height_px: int = 700,
) -> Optional[tuple[io.BytesIO, float, float]]:
    """Convert any image source into a ReportLab-safe RGB JPEG BytesIO with aspect dims."""
    if image_source is None:
        return None
    try:
        if isinstance(image_source, (bytes, bytearray)):
            pil_img = Image.open(io.BytesIO(image_source))
        else:
            p = Path(image_source)
            if not p.exists():
                return None
            pil_img = Image.open(p)

        pil_img = ImageOps.exif_transpose(pil_img).convert("RGB")
        pil_img.thumbnail((max_width_px, max_height_px), Image.Resampling.LANCZOS)
        w, h = pil_img.size
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=88)
        buf.seek(0)
        return buf, float(w), float(h)
    except Exception:
        return None


def _build_confidence_bar(confidence_pct: float, bar_color_hex: str, width_pt: float = 470) -> Drawing:
    """Create a horizontal vector progress bar for confidence display."""
    clamped = max(0.0, min(100.0, float(confidence_pct)))
    height_pt = 16.0
    d = Drawing(width_pt, height_pt)
    d.add(
        Rect(
            0,
            2,
            width_pt,
            12,
            rx=4,
            ry=4,
            fillColor=colors.HexColor("#E2E8F0"),
            strokeColor=None,
        )
    )
    fill_w = max(4.0, (clamped / 100.0) * width_pt) if clamped > 0 else 0.0
    if fill_w > 0:
        d.add(
            Rect(
                0,
                2,
                fill_w,
                12,
                rx=4,
                ry=4,
                fillColor=colors.HexColor(bar_color_hex),
                strokeColor=None,
            )
        )
    d.add(
        String(
            width_pt - 4,
            17 - 12,
            f"{clamped:.1f}%",
            fontName="Helvetica-Bold",
            fontSize=8.5,
            fillColor=colors.HexColor("#0F172A") if clamped < 85 else colors.white,
            textAnchor="end",
        )
    )
    return d


def _draw_footer(canvas, doc) -> None:
    """Draw consistent header/footer elements on every page."""
    canvas.saveState()
    page_w, _ = A4
    canvas.setStrokeColor(colors.HexColor("#CBD5E1"))
    canvas.setLineWidth(0.6)
    canvas.line(18 * mm, 14 * mm, page_w - 18 * mm, 14 * mm)

    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#64748B"))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    canvas.drawString(18 * mm, 9.5 * mm, f"{APP_NAME} Assessment Report  |  Generated {timestamp}")
    canvas.drawRightString(page_w - 18 * mm, 9.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def generate_assessment_pdf(
    assessment: Dict[str, Any],
    image_bytes: Optional[bytes] = None,
    annotated_image_bytes: Optional[bytes] = None,
    detected_zones: Optional[list] = None,
) -> bytes:
    """Generate a downloadable PDF bytes report for a single building assessment."""
    try:
        buffer = io.BytesIO()
        doc = SimpleDocTemplate(
            buffer,
            pagesize=A4,
            leftMargin=18 * mm,
            rightMargin=18 * mm,
            topMargin=14 * mm,
            bottomMargin=20 * mm,
            title=f"SiteScan Report - {assessment.get('assessment_code', 'Assessment')}",
            author=APP_NAME,
        )

        content_w = A4[0] - 36 * mm
        styles = getSampleStyleSheet()

        s_brand = ParagraphStyle(
            "BrandTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.white,
            alignment=0,
        )
        s_tagline = ParagraphStyle(
            "BrandTagline",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.5,
            leading=12,
            textColor=colors.HexColor("#CBD5E1"),
        )
        s_section = ParagraphStyle(
            "SectionHeading",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=_hex_to_rl(THEME["navy"]),
            spaceBefore=10,
            spaceAfter=4,
        )
        s_body = ParagraphStyle(
            "BodyTextClean",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13,
            textColor=colors.HexColor("#1E293B"),
        )
        s_small = ParagraphStyle(
            "SmallClean",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.0,
            leading=11,
            textColor=colors.HexColor("#475569"),
        )
        s_label = ParagraphStyle(
            "MetaLabel",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=8.2,
            textColor=colors.HexColor("#475569"),
        )

        story = []

        # ------------------------------------------------------------------
        # 1. Dark Navy Header Banner
        # ------------------------------------------------------------------
        code = str(assessment.get("assessment_code", f"ID-{assessment.get('id', 'N/A')}"))
        banner_tbl = Table(
            [
                [
                    Paragraph(f"{APP_NAME}", s_brand),
                    Paragraph(
                        f"<font color='#FDBA74' size='8'><b>ASSESSMENT REPORT</b></font><br/>"
                        f"<font color='#FFFFFF' size='11'><b>{code}</b></font>",
                        ParagraphStyle("RightCode", parent=s_body, alignment=2),
                    ),
                ],
                [
                    Paragraph(APP_TAGLINE, s_tagline),
                    Paragraph(
                        f"<font color='#CBD5E1' size='8'>"
                        f"{assessment.get('assessment_date', '')}  {assessment.get('assessment_time', '')}"
                        f"</font>",
                        ParagraphStyle("RightDate", parent=s_body, alignment=2),
                    ),
                ],
            ],
            colWidths=[content_w * 0.65, content_w * 0.35],
        )
        banner_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), _hex_to_rl(THEME["navy"])),
                    ("TOPPADDING", (0, 0), (-1, 0), 12),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                    ("TOPPADDING", (0, 1), (-1, 1), 1),
                    ("BOTTOMPADDING", (0, 1), (-1, 1), 12),
                    ("LEFTPADDING", (0, 0), (0, -1), 14),
                    ("RIGHTPADDING", (1, 0), (1, -1), 14),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("LINEBELOW", (0, -1), (-1, -1), 3, _hex_to_rl(THEME["accent"])),
                ]
            )
        )
        story.append(banner_tbl)
        story.append(Spacer(1, 8))

        # Optional Demo Mode Warning Banner
        is_demo = bool(assessment.get("is_demo", False))
        if is_demo:
            demo_tbl = Table(
                [
                    [
                        Paragraph(
                            "<b>DEMO / UNTRAINED PREVIEW RECORD:</b> This output was produced by "
                            "the deterministic OpenCV visual-feature heuristic because no trained "
                            "TensorFlow/Keras model was loaded. It is NOT a certified AI prediction.",
                            ParagraphStyle(
                                "DemoTxt",
                                parent=s_small,
                                textColor=colors.HexColor("#9A3412"),
                                fontSize=8.3,
                            ),
                        )
                    ]
                ],
                colWidths=[content_w],
            )
            demo_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FFF7ED")),
                        ("BOX", (0, 0), (-1, -1), 1.0, colors.HexColor("#F97316")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 10),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(demo_tbl)
            story.append(Spacer(1, 8))

        # ------------------------------------------------------------------
        # 2. Primary Damage Classification & Priority Highlight Card
        # ------------------------------------------------------------------
        pred_class = str(assessment.get("predicted_class", "Unknown"))
        info = DAMAGE_INFO.get(
            pred_class,
            {
                "color": "#64748B",
                "bg_color": "#F1F5F9",
                "text_color": "#334155",
                "severity": "Unknown",
                "priority": "Normal Priority",
                "recommended_action": "Manual visual review recommended.",
            },
        )
        conf_val = float(assessment.get("confidence_score", 0.0))
        severity = str(assessment.get("damage_severity", info["severity"]))
        priority = str(assessment.get("inspection_priority", info["priority"]))
        status = str(assessment.get("inspection_status", "Pending"))

        summary_card = Table(
            [
                [
                    Paragraph("PREDICTED DAMAGE CATEGORY", s_label),
                    Paragraph("CONFIDENCE", s_label),
                    Paragraph("DAMAGE SEVERITY", s_label),
                    Paragraph("EMERGENCY PRIORITY", s_label),
                ],
                [
                    Paragraph(
                        f"<font color='{info['text_color']}' size='13'><b>{pred_class}</b></font>",
                        s_body,
                    ),
                    Paragraph(
                        f"<font color='#0F172A' size='13'><b>{conf_val:.1f}%</b></font>",
                        s_body,
                    ),
                    Paragraph(f"<b>{severity}</b>", s_body),
                    Paragraph(
                        f"<font color='{info['color']}'><b>{priority}</b></font>",
                        s_body,
                    ),
                ],
            ],
            colWidths=[content_w * 0.30, content_w * 0.18, content_w * 0.24, content_w * 0.28],
        )
        summary_card.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), _hex_to_rl(str(info["bg_color"]))),
                    ("LINEBEFORE", (0, 0), (0, -1), 4, _hex_to_rl(str(info["color"]))),
                    ("BOX", (0, 0), (-1, -1), 0.7, _hex_to_rl(str(info["color"]))),
                    ("LEFTPADDING", (0, 0), (-1, -1), 9),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, 0), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, 0), 2),
                    ("TOPPADDING", (0, 1), (-1, 1), 1),
                    ("BOTTOMPADDING", (0, 1), (-1, 1), 9),
                ]
            )
        )
        story.append(summary_card)
        story.append(Spacer(1, 6))
        story.append(_build_confidence_bar(conf_val, str(info["color"]), width_pt=content_w))
        story.append(Spacer(1, 8))

        # ------------------------------------------------------------------
        # 3. Building Image + Assessment Metadata Side-by-Side
        # ------------------------------------------------------------------
        img_src = image_bytes if image_bytes is not None else assessment.get("stored_image_path")
        prepared_img = _prepare_image_stream(img_src)
        if prepared_img is not None:
            buf, orig_w, orig_h = prepared_img
            max_box_w = content_w * 0.50
            max_box_h = 68 * mm
            scale = min(max_box_w / orig_w, max_box_h / orig_h)
            img_flowable = RLImage(buf, width=orig_w * scale, height=orig_h * scale)
        else:
            img_flowable = Paragraph(
                "<i>Building image file unavailable for embedding.</i>", s_small
            )

        meta_rows = [
            ["Assessment ID", code],
            ["Filename", str(assessment.get("image_filename", "N/A"))],
            ["Date & Time", f"{assessment.get('assessment_date', '')}  {assessment.get('assessment_time', '')}"],
            ["Disaster Type", str(assessment.get("disaster_type", "Other / Unknown"))],
            ["Location / Site", str(assessment.get("location_label") or "Not specified")],
            ["Inspection Status", status],
            ["Model / Mode", "Demo Heuristic (Not AI)" if is_demo else str(assessment.get("model_name") or "Trained Model")],
            [
                "Image Details",
                f"{assessment.get('image_width', '?')}×{assessment.get('image_height', '?')} px  |  "
                f"{assessment.get('image_format', 'IMG')}",
            ],
        ]
        meta_tbl = Table(
            [[Paragraph(k, s_label), Paragraph(v, s_small)] for k, v in meta_rows],
            colWidths=[content_w * 0.18, content_w * 0.28],
        )
        meta_tbl.setStyle(
            TableStyle(
                [
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F8FAFC")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                    ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]
            )
        )

        story.append(Paragraph("Submitted Image & Assessment Details", s_section))
        split_tbl = Table(
            [[img_flowable, meta_tbl]],
            colWidths=[content_w * 0.52, content_w * 0.48],
        )
        split_tbl.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("ALIGN", (0, 0), (0, 0), "CENTER"),
                    ("BOX", (0, 0), (0, 0), 0.6, colors.HexColor("#CBD5E1")),
                    ("BACKGROUND", (0, 0), (0, 0), colors.HexColor("#F8FAFC")),
                    ("TOPPADDING", (0, 0), (0, 0), 5),
                    ("BOTTOMPADDING", (0, 0), (0, 0), 5),
                    ("LEFTPADDING", (1, 0), (1, 0), 8),
                ]
            )
        )
        story.append(split_tbl)
        story.append(Spacer(1, 8))

        # ------------------------------------------------------------------
        # 3b. Highlighted Damage Zones Visual Comparison (if available)
        # ------------------------------------------------------------------
        prep_annot = _prepare_image_stream(annotated_image_bytes) if annotated_image_bytes else None
        if prep_annot is not None:
            a_buf, aw, ah = prep_annot
            a_scale = min((content_w * 0.92) / aw, 64 * mm / ah)
            story.append(Paragraph("Highlighted Candidate Damage Regions (Visual Localization)", s_section))
            annot_flow = RLImage(a_buf, width=aw * a_scale, height=ah * a_scale)
            a_box = Table([[annot_flow]], colWidths=[content_w])
            a_box.setStyle(
                TableStyle(
                    [
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#CBD5E1")),
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                        ("TOPPADDING", (0, 0), (-1, -1), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                    ]
                )
            )
            story.append(a_box)
            story.append(Spacer(1, 5))

            if detected_zones:
                z_rows = [["Zone", "Visual Indicator", "Distress Score", "Area Share", "Notes"]]
                for z in detected_zones[:6]:
                    z_id = z.zone_id if hasattr(z, "zone_id") else z.get("zone_id", "")
                    z_lbl = z.label if hasattr(z, "label") else z.get("label", "")
                    z_sc = z.distress_score if hasattr(z, "distress_score") else z.get("distress_score", 0.0)
                    z_ar = z.area_pct if hasattr(z, "area_pct") else z.get("area_pct", 0.0)
                    z_ds = z.description if hasattr(z, "description") else z.get("description", "")
                    z_rows.append(
                        [
                            f"Z{z_id}",
                            Paragraph(f"<b>{z_lbl}</b>", s_small),
                            f"{float(z_sc):.0f}/100",
                            f"{float(z_ar):.1f}%",
                            Paragraph(str(z_ds), s_small),
                        ]
                    )
                z_tbl = Table(
                    z_rows,
                    colWidths=[content_w * 0.09, content_w * 0.25, content_w * 0.14, content_w * 0.12, content_w * 0.40],
                )
                z_tbl.setStyle(
                    TableStyle(
                        [
                            ("BACKGROUND", (0, 0), (-1, 0), _hex_to_rl(THEME["navy_light"])),
                            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                            ("FONTSIZE", (0, 0), (-1, -1), 7.8),
                            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                            ("ALIGN", (2, 1), (3, -1), "CENTER"),
                            ("TOPPADDING", (0, 0), (-1, -1), 4),
                            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                        ]
                    )
                )
                story.append(z_tbl)
            story.append(Spacer(1, 8))

        # ------------------------------------------------------------------
        # 4. Class Probability Distribution Table
        # ------------------------------------------------------------------
        probs = assessment.get("class_probabilities") or {}
        if isinstance(probs, dict) and probs:
            story.append(Paragraph("Classification Probability Breakdown", s_section))
            prob_rows = [["Damage Category", "Severity", "Probability", "Priority Level"]]
            for cls_name in DAMAGE_CLASSES:
                c_meta = DAMAGE_INFO[cls_name]
                p_val = float(probs.get(cls_name, 0.0))
                prob_rows.append(
                    [cls_name, str(c_meta["severity"]), f"{p_val:.2f}%", str(c_meta["priority"])]
                )
            p_tbl = Table(
                prob_rows,
                colWidths=[content_w * 0.28, content_w * 0.24, content_w * 0.20, content_w * 0.28],
            )
            p_style = [
                ("BACKGROUND", (0, 0), (-1, 0), _hex_to_rl(THEME["navy"])),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                ("ALIGN", (2, 1), (2, -1), "RIGHT"),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
            for row_idx, cls_name in enumerate(DAMAGE_CLASSES, start=1):
                if cls_name == pred_class:
                    p_style.append(
                        ("BACKGROUND", (0, row_idx), (-1, row_idx), _hex_to_rl(str(DAMAGE_INFO[cls_name]["bg_color"])))
                    )
                    p_style.append(("FONTNAME", (0, row_idx), (-1, row_idx), "Helvetica-Bold"))
            p_tbl.setStyle(TableStyle(p_style))
            story.append(p_tbl)
            story.append(Spacer(1, 8))

        # ------------------------------------------------------------------
        # 5. Recommended Action & Notes
        # ------------------------------------------------------------------
        story.append(Paragraph("Recommended Emergency Response Action", s_section))
        rec_action = str(assessment.get("recommended_action", info["recommended_action"]))
        rec_tbl = Table([[Paragraph(rec_action, s_body)]], colWidths=[content_w])
        rec_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F8FAFC")),
                    ("LINEBEFORE", (0, 0), (0, -1), 3, _hex_to_rl(str(info["color"]))),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(rec_tbl)

        # Inspection Window & Practical Safety Checklist
        window_txt = str(info.get("inspection_window", "As scheduled"))
        occ_txt = str(info.get("occupancy_guidance", "Follow local authority guidance"))
        checklist = info.get("safety_checklist") or []
        story.append(Spacer(1, 5))
        story.append(
            Paragraph(
                f"<b>Target Inspection Window:</b> {window_txt} &nbsp;|&nbsp; "
                f"<b>Occupancy Guidance:</b> {occ_txt}",
                s_small,
            )
        )
        if checklist:
            story.append(Spacer(1, 5))
            story.append(Paragraph("Immediate Post-Disaster Safety Checklist", s_section))
            bullets = "<br/>".join(f"• {item}" for item in checklist)
            story.append(Paragraph(bullets, s_small))

        user_notes = str(assessment.get("notes") or "").strip()
        inspector_notes = str(assessment.get("inspector_notes") or "").strip()
        if user_notes or inspector_notes:
            story.append(Spacer(1, 6))
            story.append(Paragraph("Field & Inspector Notes", s_section))
            notes_parts = []
            if user_notes:
                notes_parts.append(f"<b>Submission Notes:</b> {user_notes}")
            if inspector_notes:
                notes_parts.append(f"<b>Inspector Notes:</b> {inspector_notes}")
            story.append(Paragraph("<br/>".join(notes_parts), s_small))

        # Low confidence caution if applicable
        if bool(assessment.get("is_low_confidence", False)):
            story.append(Spacer(1, 8))
            low_tbl = Table(
                [
                    [
                        Paragraph(
                            "<b>LOW CONFIDENCE NOTICE:</b> The confidence score falls below the "
                            "recommended review threshold. Treat this classification with extra "
                            "caution and prioritize manual visual verification.",
                            ParagraphStyle(
                                "LowConfTxt", parent=s_small, textColor=colors.HexColor("#854D0E")
                            ),
                        )
                    ]
                ],
                colWidths=[content_w],
            )
            low_tbl.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#FEF9C3")),
                        ("BOX", (0, 0), (-1, -1), 0.7, colors.HexColor("#EAB308")),
                        ("LEFTPADDING", (0, 0), (-1, -1), 9),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                        ("TOPPADDING", (0, 0), (-1, -1), 6),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                    ]
                )
            )
            story.append(low_tbl)

        # ------------------------------------------------------------------
        # 6. Mandatory Safety Disclaimer
        # ------------------------------------------------------------------
        story.append(Spacer(1, 14))
        disc_tbl = Table(
            [
                [
                    Paragraph(
                        SAFETY_DISCLAIMER,
                        ParagraphStyle(
                            "DiscTxt",
                            parent=s_small,
                            fontSize=7.8,
                            leading=10.8,
                            textColor=colors.HexColor("#334155"),
                        ),
                    )
                ]
            ],
            colWidths=[content_w],
        )
        disc_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F1F5F9")),
                    ("BOX", (0, 0), (-1, -1), 0.8, colors.HexColor("#94A3B8")),
                    ("LINEBEFORE", (0, 0), (0, -1), 3.5, _hex_to_rl(THEME["navy"])),
                    ("LEFTPADDING", (0, 0), (-1, -1), 10),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                    ("TOPPADDING", (0, 0), (-1, -1), 8),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.append(disc_tbl)

        doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)
        return buffer.getvalue()
    except Exception as exc:
        raise ReportGenerationError(f"Failed to generate PDF report: {exc}") from exc
