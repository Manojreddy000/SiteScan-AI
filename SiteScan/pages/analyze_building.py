"""Modules 2, 3, 4 & 7: Multi-Image Upload, Damage Highlighting, Severity, Triage & PDF Reports."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import streamlit as st

from components.charts import make_probability_bar_chart
from components.dashboard_cards import (
    render_model_status_banner,
    render_page_hero,
    render_safety_disclaimer,
    render_section_header,
)
from config import (
    DAMAGE_INFO,
    DISASTER_TYPES,
    MAX_FILE_SIZE_MB,
    MIN_IMAGE_DIM,
)
from database.db_operations import create_assessment
from model.damage_locator import LocalizationResult, analyze_and_highlight_damage
from model.predict import DamagePredictor
from reports.report_generator import ReportGenerationError, generate_assessment_pdf
from utils.helpers import format_file_size, get_damage_meta
from utils.image_utils import (
    compute_bytes_sha256,
    compute_image_quality,
    extract_exif_gps,
    load_pil_image,
    pil_image_to_png_bytes,
    save_uploaded_image,
)
from utils.validation import sanitize_text_input, validate_image_bytes


def _ensure_state() -> None:
    if "staged_uploads" not in st.session_state:
        st.session_state["staged_uploads"] = {}
    if "dismissed_upload_keys" not in st.session_state:
        st.session_state["dismissed_upload_keys"] = set()
    if "last_analysis_results" not in st.session_state:
        st.session_state["last_analysis_results"] = []


def _sync_uploaded_files(uploaded_files) -> List[Dict[str, str]]:
    """Validate newly uploaded files, extract quality & EXIF GPS, and stage."""
    invalid_reports: List[Dict[str, str]] = []
    staged: Dict[str, Dict[str, Any]] = st.session_state["staged_uploads"]
    dismissed: set = st.session_state["dismissed_upload_keys"]

    active_keys = set()
    for uf in uploaded_files or []:
        raw_bytes = uf.getvalue()
        item_key = f"{uf.name}_{compute_bytes_sha256(raw_bytes)}"
        active_keys.add(item_key)

        if item_key in dismissed:
            continue
        if item_key in staged:
            continue

        val = validate_image_bytes(uf.name, raw_bytes)
        if not val.is_valid:
            invalid_reports.append(
                {
                    "filename": uf.name,
                    "error": val.error_message or "Invalid image file.",
                }
            )
            continue

        pil_img = load_pil_image(raw_bytes)
        quality = compute_image_quality(pil_img)
        gps = extract_exif_gps(raw_bytes)
        staged[item_key] = {
            "key": item_key,
            "filename": val.filename,
            "bytes": raw_bytes,
            "format": val.image_format,
            "width": val.width,
            "height": val.height,
            "file_size_kb": val.file_size_kb,
            "quality": quality,
            "gps": gps,
        }

    for existing_key in list(staged.keys()):
        if existing_key not in active_keys:
            staged.pop(existing_key, None)

    return invalid_reports


def _build_share_summary(payload: Dict[str, Any], loc: LocalizationResult) -> str:
    """Build a crisp copy-ready text summary for responders, family, or insurance."""
    code = payload.get("assessment_code", "PREVIEW")
    pred_class = payload.get("predicted_class", "Unknown")
    info = get_damage_meta(pred_class)
    conf = float(payload.get("confidence_score", 0.0))
    location = payload.get("location_label") or "Not specified"
    gps_line = ""
    if payload.get("latitude") is not None and payload.get("longitude") is not None:
        gps_line = f"\nGPS: {payload['latitude']:.5f}, {payload['longitude']:.5f}"
    zone_summary = ", ".join(f"Z{z.zone_id} ({z.label})" for z in loc.zones[:4]) or "None flagged"
    mode_tag = " [DEMO HEURISTIC]" if payload.get("is_demo") else " [AI MODEL]"

    return (
        f"SiteScan Building Assessment ({code}){mode_tag}\n"
        f"Location: {location}{gps_line}\n"
        f"Disaster Type: {payload.get('disaster_type', 'Other / Unknown')}\n"
        f"Damage Category: {pred_class} ({conf:.1f}%)\n"
        f"Severity: {payload.get('damage_severity', info['severity'])}\n"
        f"Inspection Priority: {payload.get('inspection_priority', info['priority'])}\n"
        f"Target Window: {info.get('inspection_window', 'As scheduled')}\n"
        f"Occupancy: {info.get('occupancy_guidance', 'Verify on-site')}\n"
        f"Highlighted Zones ({len(loc.zones)} | {loc.affected_area_pct:.1f}% area): {zone_summary}\n"
        f"Action: {payload.get('recommended_action', info['recommended_action'])}\n"
        "Disclaimer: Preliminary visual screening only — not structural certification."
    )


def render_analyze_building_page(predictor: DamagePredictor, model_status: Dict[str, Any]) -> None:
    """Render Image Upload, Damage Highlighting Studio, Severity, Triage & PDF export."""
    _ensure_state()

    render_page_hero(
        kicker="SiteScan Inspection Studio  •  Highlight, Classify & Prioritize",
        title="Analyze & Highlight Building Damage",
        subtitle=(
            "Upload any building photo to automatically detect visual damage cues, "
            "highlight affected areas with bounding boxes, heatmaps, and crack blueprints, "
            "classify severity, get safety checklists, and export shareable PDF reports."
        ),
    )

    render_model_status_banner(model_status)

    # ------------------------------------------------------------------
    # Step 1: Upload Building Images
    # ------------------------------------------------------------------
    render_section_header(
        "1. Upload Building Photographs",
        f"Supports JPG, JPEG, PNG  •  Max {MAX_FILE_SIZE_MB} MB per file  •  "
        f"Min resolution {MIN_IMAGE_DIM}×{MIN_IMAGE_DIM} px  •  Auto-reads EXIF GPS if present.",
    )

    uploaded_files = st.file_uploader(
        "Drop or select one or more post-disaster building images",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        help="Upload phone photos, drone shots, or satellite crops for instant visual inspection.",
        key="building_image_uploader",
    )

    invalid_reports = _sync_uploaded_files(uploaded_files)
    if invalid_reports:
        for inv in invalid_reports:
            st.error(f"**Rejected `{inv['filename']}`:** {inv['error']}")

    staged: Dict[str, Dict[str, Any]] = st.session_state["staged_uploads"]
    first_exif_gps: Optional[tuple[float, float]] = None

    if staged:
        hdr_c1, hdr_c2 = st.columns([3, 1])
        with hdr_c1:
            st.markdown(f"**Staged Valid Images ({len(staged)})**")
        with hdr_c2:
            if st.button("Clear All Staged", width="stretch"):
                st.session_state["dismissed_upload_keys"].update(staged.keys())
                st.session_state["staged_uploads"] = {}
                st.rerun()

        cols = st.columns(min(3, len(staged)))
        for idx, (item_key, item) in enumerate(list(staged.items())):
            if first_exif_gps is None and item.get("gps") is not None:
                first_exif_gps = item["gps"]
            with cols[idx % len(cols)]:
                with st.container(border=True):
                    st.image(item["bytes"], caption=item["filename"], width="stretch")
                    q = item["quality"]
                    gps_txt = (
                        f"  \n📍 GPS detected: `{item['gps'][0]:.4f}, {item['gps'][1]:.4f}`"
                        if item.get("gps")
                        else ""
                    )
                    st.caption(
                        f"**{item['format']}** • {item['width']}×{item['height']} px • "
                        f"{format_file_size(item['file_size_kb'])}  \n"
                        f"Sharpness: **{q['sharpness_label']}** • Exposure: **{q['exposure_label']}**"
                        f"{gps_txt}"
                    )
                    if st.button("Remove Image", key=f"rm_{item_key}", width="stretch"):
                        st.session_state["dismissed_upload_keys"].add(item_key)
                        st.session_state["staged_uploads"].pop(item_key, None)
                        st.rerun()
    else:
        st.caption("Upload a damaged or intact building photo above to launch the visual inspection studio.")

    st.markdown("<hr/>", unsafe_allow_html=True)

    # ------------------------------------------------------------------
    # Step 2: Context Metadata & Highlighting Controls
    # ------------------------------------------------------------------
    render_section_header(
        "2. Assessment Context & Detection Controls",
        "Add site details (and optional GPS coordinates to plot on the emergency map).",
    )
    m1, m2, m3 = st.columns([1.15, 1.45, 1.5])
    with m1:
        disaster_type = st.selectbox("Disaster Type", options=DISASTER_TYPES, index=0)
    with m2:
        location_label = st.text_input(
            "Location / Building Identifier",
            placeholder="e.g., Ward 7, Block B, Building 14",
        )
    with m3:
        notes = st.text_input(
            "Field Notes (Optional)",
            placeholder="e.g., Diagonal cracks on east wall after quake",
        )

    with st.expander("Optional: GPS Coordinates (for Map) & Visual Overlay Tuning"):
        g1, g2, g3, g4 = st.columns([1, 1, 1, 1])
        with g1:
            default_lat = f"{first_exif_gps[0]:.6f}" if first_exif_gps else ""
            lat_str = st.text_input(
                "Latitude",
                value=default_lat,
                placeholder="e.g., 17.3850",
                help="Auto-filled if the photo has EXIF GPS data.",
            )
        with g2:
            default_lon = f"{first_exif_gps[1]:.6f}" if first_exif_gps else ""
            lon_str = st.text_input(
                "Longitude",
                value=default_lon,
                placeholder="e.g., 78.4867",
            )
        with g3:
            init_sens = st.slider(
                "Highlight Sensitivity",
                min_value=0.25,
                max_value=0.85,
                value=0.55,
                step=0.05,
                key="an_init_sens",
                help="Higher values catch finer hairline cracks; lower values isolate only severe clusters.",
            )
        with g4:
            init_opacity = st.slider(
                "Heatmap Opacity",
                min_value=0.20,
                max_value=0.75,
                value=0.44,
                step=0.04,
                key="an_init_opacity",
            )

    def _parse_coord(raw: str, min_v: float, max_v: float) -> Optional[float]:
        txt = (raw or "").strip()
        if not txt:
            return None
        try:
            val = float(txt)
            return val if min_v <= val <= max_v else None
        except ValueError:
            return None

    manual_lat = _parse_coord(lat_str, -90.0, 90.0)
    manual_lon = _parse_coord(lon_str, -180.0, 180.0)
    if (lat_str.strip() and manual_lat is None) or (lon_str.strip() and manual_lon is None):
        st.warning("Ignoring invalid GPS coordinates. Enter decimal latitude (-90..90) and longitude (-180..180).")

    opt_c1, opt_c2, opt_c3 = st.columns([1.4, 1.5, 1.5])
    with opt_c1:
        save_to_db = st.checkbox("Save assessment to SQLite", value=True)
    with opt_c2:
        show_gradcam = st.checkbox(
            "Include Neural Grad-CAM",
            value=bool(model_status.get("model_loaded")),
            disabled=not bool(model_status.get("model_loaded")),
            help="Enabled automatically when a trained Keras model is loaded.",
        )
    with opt_c3:
        force_demo = False
        if model_status.get("model_loaded"):
            force_demo = st.checkbox(
                "Run OpenCV Heuristic Only",
                value=False,
                help="Compare untrained visual-cue preview against your trained AI model.",
            )

    run_clicked = st.button(
        f"🔍 Analyze & Highlight {len(staged)} Image(s)" if staged else "🔍 Analyze & Highlight Building Images",
        type="primary",
        disabled=(len(staged) == 0),
        width="stretch",
    )

    if run_clicked and staged:
        results_batch: List[Dict[str, Any]] = []
        clean_loc = sanitize_text_input(location_label, 160)
        clean_notes = sanitize_text_input(notes, 400)

        with st.spinner(f"Analyzing damage & highlighting affected areas across {len(staged)} image(s)..."):
            for item in staged.values():
                try:
                    pred = predictor.predict(item["bytes"], force_demo=force_demo)
                    loc_res = analyze_and_highlight_damage(
                        item["bytes"],
                        predicted_class=pred.predicted_class,
                        sensitivity=init_sens,
                        heatmap_opacity=init_opacity,
                        show_boxes=True,
                    )

                    img_lat = manual_lat
                    img_lon = manual_lon
                    if (img_lat is None or img_lon is None) and item.get("gps") is not None:
                        img_lat, img_lon = item["gps"]

                    saved_path = None
                    db_record = None
                    if save_to_db:
                        saved_path = save_uploaded_image(item["bytes"], item["filename"])
                        db_record = create_assessment(
                            image_filename=item["filename"],
                            predicted_class=pred.predicted_class,
                            confidence_score=pred.confidence_score,
                            class_probabilities=pred.class_probabilities,
                            stored_image_path=str(saved_path),
                            image_width=item["width"],
                            image_height=item["height"],
                            image_format=item["format"],
                            file_size_kb=item["file_size_kb"],
                            disaster_type=disaster_type,
                            location_label=clean_loc,
                            notes=clean_notes,
                            is_low_confidence=pred.is_low_confidence,
                            is_demo=pred.is_demo,
                            model_name=pred.model_name,
                            inference_time_ms=pred.inference_time_ms,
                            latitude=img_lat,
                            longitude=img_lon,
                            flagged_area_pct=loc_res.affected_area_pct,
                            zone_count=len(loc_res.zones),
                        )

                    gradcam_img = None
                    if show_gradcam and not pred.is_demo and predictor.model_loaded:
                        gradcam_img = predictor.generate_gradcam_overlay(item["bytes"])

                    report_payload = (
                        dict(db_record)
                        if db_record is not None
                        else {
                            "assessment_code": "UNSAVED-PREVIEW",
                            "image_filename": item["filename"],
                            "image_width": item["width"],
                            "image_height": item["height"],
                            "image_format": item["format"],
                            "file_size_kb": item["file_size_kb"],
                            "disaster_type": disaster_type,
                            "location_label": clean_loc,
                            "notes": clean_notes,
                            "predicted_class": pred.predicted_class,
                            "confidence_score": pred.confidence_score,
                            "class_probabilities": pred.class_probabilities,
                            "damage_severity": pred.damage_severity,
                            "inspection_priority": pred.inspection_priority,
                            "priority_rank": pred.priority_rank,
                            "recommended_action": pred.recommended_action,
                            "inspection_status": "Pending",
                            "is_low_confidence": pred.is_low_confidence,
                            "is_demo": pred.is_demo,
                            "model_name": pred.model_name,
                            "assessment_date": "Unsaved",
                            "assessment_time": "",
                            "latitude": img_lat,
                            "longitude": img_lon,
                            "flagged_area_pct": loc_res.affected_area_pct,
                            "zone_count": len(loc_res.zones),
                        }
                    )
                    results_batch.append(
                        {
                            "filename": item["filename"],
                            "image_bytes": item["bytes"],
                            "prediction": pred,
                            "report_payload": report_payload,
                            "saved_to_db": db_record is not None,
                            "gradcam_img": gradcam_img,
                        }
                    )
                except Exception as exc:
                    st.error(f"Analysis failed for **`{item['filename']}`**: {exc}")

        st.session_state["last_analysis_results"] = results_batch
        if results_batch:
            saved_msg = " and saved to SQLite." if save_to_db else " (preview only, not saved)."
            st.success(f"Completed damage detection & visual highlighting for {len(results_batch)} image(s){saved_msg}")

    # ------------------------------------------------------------------
    # Step 3: Interactive Inspection Studio Results
    # ------------------------------------------------------------------
    results: List[Dict[str, Any]] = st.session_state.get("last_analysis_results", [])
    if results:
        st.markdown("<hr/>", unsafe_allow_html=True)
        render_section_header(
            "3. Interactive Damage Inspection Results",
            "Use the sensitivity and opacity sliders inside each card to inspect fine cracks or isolate major affected zones.",
        )

        for idx, res in enumerate(results):
            pred = res["prediction"]
            payload = res["report_payload"]
            meta = get_damage_meta(pred.predicted_class)
            code = payload.get("assessment_code", "PREVIEW")

            with st.container(border=True):
                # Header Verdict Banner
                mode_badge = (
                    "<span style='background:#FFEDD5;color:#9A3412;border:1px solid #FDBA74;"
                    "padding:3px 10px;border-radius:999px;font-size:0.72rem;font-weight:700;'>"
                    "CV HEURISTIC PREVIEW (NOT TRAINED AI)</span>"
                    if pred.is_demo
                    else "<span style='background:#DCFCE7;color:#166534;border:1px solid #86EFAC;"
                    "padding:3px 10px;border-radius:999px;font-size:0.72rem;font-weight:700;'>"
                    "TRAINED AI MODEL</span>"
                )
                st.markdown(
                    f"""
                    <div class="ss-result-box" style="background:{meta['bg_color']};border:1px solid {meta['border_color']};border-left:6px solid {meta['color']};">
                        <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
                            <div>
                                <span style="font-size:1.42rem;font-weight:800;color:{meta['text_color']};">{meta['badge_icon']} {pred.predicted_class}</span>
                                <span style="margin-left:10px;font-size:0.84rem;font-weight:700;color:#334155;">•  {code}  •  {res['filename']}</span>
                            </div>
                            {mode_badge}
                        </div>
                        <div style="display:flex;gap:22px;flex-wrap:wrap;margin-top:9px;font-size:0.88rem;color:#1E293B;">
                            <span><b>Confidence:</b> {pred.confidence_score:.1f}%</span>
                            <span><b>Severity:</b> {pred.damage_severity}</span>
                            <span><b>Priority:</b> <span style="color:{meta['color']};font-weight:800;">{pred.inspection_priority}</span></span>
                            <span><b>Target Window:</b> {meta.get('inspection_window', 'As scheduled')}</span>
                            <span><b>Occupancy:</b> <b>{meta.get('occupancy_guidance', 'Verify on-site')}</b></span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                if pred.warning:
                    st.warning(pred.warning)

                # Interactive per-image overlay tuning sliders
                t1, t2, t3 = st.columns([1.2, 1.2, 1.0])
                with t1:
                    sens_val = st.slider(
                        "Damage Highlight Sensitivity",
                        min_value=0.25,
                        max_value=0.85,
                        value=float(st.session_state.get("an_init_sens", 0.55)),
                        step=0.05,
                        key=f"live_sens_{idx}_{code}",
                    )
                with t2:
                    opac_val = st.slider(
                        "Heatmap Opacity",
                        min_value=0.20,
                        max_value=0.75,
                        value=float(st.session_state.get("an_init_opacity", 0.44)),
                        step=0.04,
                        key=f"live_opac_{idx}_{code}",
                    )
                with t3:
                    show_boxes = st.checkbox(
                        "Show Zone Boxes & Labels",
                        value=True,
                        key=f"live_boxes_{idx}_{code}",
                    )

                loc = analyze_and_highlight_damage(
                    res["image_bytes"],
                    predicted_class=pred.predicted_class,
                    sensitivity=sens_val,
                    heatmap_opacity=opac_val,
                    show_boxes=show_boxes,
                )
                annot_bytes = pil_image_to_png_bytes(loc.annotated_image)

                left_col, right_col = st.columns([1.35, 1.15])
                with left_col:
                    tab_names = [
                        "🎯 Highlighted Zones",
                        "🔥 Distress Heatmap",
                        "🧊 Crack & Edge Map",
                        "📷 Original Photo",
                    ]
                    has_gc = res.get("gradcam_img") is not None
                    if has_gc:
                        tab_names.append("🧠 AI Grad-CAM")
                    view_tabs = st.tabs(tab_names)

                    with view_tabs[0]:
                        st.image(
                            loc.annotated_image,
                            caption=(
                                f"{len(loc.zones)} candidate affected zone(s) highlighted  •  "
                                f"{loc.affected_area_pct:.1f}% of image flagged"
                            ),
                            width="stretch",
                        )
                    with view_tabs[1]:
                        st.image(
                            loc.heatmap_overlay,
                            caption="Fused Visual Distress Heatmap (Blue = low cue, Yellow/Red = elevated anomaly)",
                            width="stretch",
                        )
                    with view_tabs[2]:
                        st.image(
                            loc.crack_edge_overlay,
                            caption="Blueprint Edge View — Cyan: structural edges  |  Orange: candidate cracks/fractures",
                            width="stretch",
                        )
                    with view_tabs[3]:
                        st.image(
                            res["image_bytes"],
                            caption=f"Original Submitted Image ({res['filename']})",
                            width="stretch",
                        )
                    if has_gc:
                        with view_tabs[4]:
                            st.image(
                                res["gradcam_img"],
                                caption="Neural Network Grad-CAM Attention Overlay",
                                width="stretch",
                            )

                with right_col:
                    # Quick Cue Strength Meters
                    st.markdown("**Detected Visual Damage Indicators**")
                    cm1, cm2, cm3 = st.columns(3)
                    cm1.metric("Crack Cues", f"{loc.crack_intensity_pct:.1f}%")
                    cm2.metric("Rubble / Chaos", f"{loc.rubble_intensity_pct:.1f}%")
                    cm3.metric("Dark Cavities", f"{loc.cavity_intensity_pct:.1f}%")

                    for f_line in loc.findings:
                        st.markdown(f"- {f_line}")

                    if loc.zones:
                        with st.expander(f"Inspect {len(loc.zones)} Highlighted Affected Zone(s)", expanded=True):
                            for z in loc.zones:
                                st.markdown(
                                    f"**Z{z.zone_id} — {z.label}**  "
                                    f"`Score: {z.distress_score:.0f}/100` • `Area: {z.area_pct:.1f}%`  \n"
                                    f"<span style='font-size:0.82rem;color:#475569;'>{z.description}</span>",
                                    unsafe_allow_html=True,
                                )

                    st.plotly_chart(
                        make_probability_bar_chart(
                            pred.class_probabilities,
                            predicted_class=pred.predicted_class,
                            height=190,
                        ),
                        width="stretch",
                        key=f"res_prob_chart_{idx}_{code}",
                    )

                # Action Plan, Interactive Safety Checklist & Downloads
                st.markdown("<div style='height:4px'></div>", unsafe_allow_html=True)
                act_l, act_r = st.columns([1.25, 1.0])
                with act_l:
                    st.markdown(f"**Recommended Action:** {pred.recommended_action}")
                    checklist = meta.get("safety_checklist") or []
                    if checklist:
                        with st.expander("✅ Immediate Safety & Action Checklist (Interactive)", expanded=True):
                            for ci, item_txt in enumerate(checklist):
                                st.checkbox(item_txt, key=f"chk_{idx}_{code}_{ci}")

                    with st.expander("📋 Copy-Ready Summary for Responders / Insurance"):
                        share_txt = _build_share_summary(payload, loc)
                        st.code(share_txt, language="text")

                    with st.expander("Technical Model / Feature Explanation"):
                        st.write(pred.explanation)
                        if pred.visual_features:
                            st.json(pred.visual_features)

                with act_r:
                    st.markdown("**Export & Share**")
                    try:
                        pdf_bytes = generate_assessment_pdf(
                            payload,
                            image_bytes=res["image_bytes"],
                            annotated_image_bytes=annot_bytes,
                            detected_zones=loc.zones,
                        )
                        st.download_button(
                            label=f"📄 Download Full PDF Report ({code})",
                            data=pdf_bytes,
                            file_name=f"SiteScan_Report_{code}.pdf",
                            mime="application/pdf",
                            type="primary",
                            key=f"dl_pdf_{idx}_{code}",
                            width="stretch",
                        )
                    except ReportGenerationError as exc:
                        st.error(f"Could not generate PDF report: {exc}")

                    st.download_button(
                        label="🖼️ Download Highlighted Image (PNG)",
                        data=annot_bytes,
                        file_name=f"SiteScan_Highlighted_{code}.png",
                        mime="image/png",
                        key=f"dl_png_{idx}_{code}",
                        width="stretch",
                    )

                    hm_bytes = pil_image_to_png_bytes(loc.heatmap_overlay)
                    st.download_button(
                        label="🔥 Download Heatmap Overlay (PNG)",
                        data=hm_bytes,
                        file_name=f"SiteScan_Heatmap_{code}.png",
                        mime="image/png",
                        key=f"dl_hm_{idx}_{code}",
                        width="stretch",
                    )

    # Severity Reference Legend
    with st.expander("Damage Severity, Timeframe & Priority Reference Guide"):
        leg_cols = st.columns(4)
        for col, cls_name in zip(leg_cols, DAMAGE_INFO.keys()):
            info = DAMAGE_INFO[cls_name]
            with col:
                st.markdown(
                    f"""
                    <div style="background:{info['bg_color']};border:1px solid {info['border_color']};border-top:4px solid {info['color']};border-radius:10px;padding:0.75rem;height:100%;">
                        <div style="font-weight:800;color:{info['text_color']};margin-bottom:3px;">{info['badge_icon']} {cls_name}</div>
                        <div style="font-size:0.76rem;font-weight:700;color:#0F172A;margin-bottom:2px;">{info['priority']}</div>
                        <div style="font-size:0.73rem;color:#475569;margin-bottom:5px;">Window: <b>{info['inspection_window']}</b></div>
                        <div style="font-size:0.76rem;color:#334155;">{info['recommended_action']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    render_safety_disclaimer()
