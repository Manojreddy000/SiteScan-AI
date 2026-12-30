# SiteScan – AI-Powered Post-Disaster Building Damage Assessment and Emergency Response Prioritization System

---

## 1. Abstract

After major natural disasters—such as earthquakes, floods, severe storms, wildfires, and landslides—emergency management teams must rapidly triage hundreds or thousands of structures with limited engineering personnel. **SiteScan** is a full-stack, AI-powered web application that assists preliminary visual damage assessment and inspection prioritization. Built using **Python, Streamlit, TensorFlow/Keras (MobileNetV2 Transfer Learning & Custom CNN), OpenCV, SQLite, Plotly, and ReportLab**, SiteScan accepts post-disaster building photographs, classifies visible damage into four standardized categories (*No Damage*, *Minor Damage*, *Major Damage*, *Destroyed*), assigns emergency inspection priorities, tracks assessment history in an auditable SQLite database, visualizes operational telemetry through interactive Plotly charts, and generates downloadable A4 PDF assessment reports.

---

## 2. Introduction

Manual post-disaster damage surveys are slow, labor-intensive, and difficult to coordinate across wide affected zones. Computer vision and deep learning enable faster initial visual screening of submitted field or aerial imagery so that limited structural engineers and search-and-rescue teams can focus on the highest-risk buildings first.

**Important Safety Notice:** SiteScan is a **preliminary visual triage and decision-support tool**. Its outputs **cannot certify structural safety, habitability, or engineering integrity**. Every damaged or questionable structure requires on-site inspection by a licensed structural engineer.

---

## 3. Problem Statement

Emergency responders face three core bottlenecks immediately after a disaster:
1. **Slow visual triage:** Sorting thousands of incoming building photos manually delays life-safety dispatch.
2. **Lack of standardized prioritization:** Ad-hoc spreadsheets make it difficult to rank *Destroyed* and *Major Damage* cases ahead of *Minor* or *No Damage* sites.
3. **Fragmented documentation:** Inspection records, images, status updates, and field reports are often scattered across emails and messaging apps without auditability.

---

## 4. Existing System

Traditional post-disaster screening relies on:
- Paper checklists or ad-hoc spreadsheets.
- Manual visual sorting of unindexed image folders.
- Delayed, manually formatted PDF or Word summary reports.
- No centralized audit trail tracking status transitions from *Pending* to *Inspected/Closed*.

---

## 5. Proposed System

**SiteScan** replaces fragmented workflows with a unified, modular web platform providing:
- Multi-image upload with strict validation (extension, size, corruption, resolution, and OpenCV image quality diagnostics).
- Genuine deep learning classification pipeline supporting **MobileNetV2 transfer learning** (two-stage frozen + fine-tuned) and a **custom CNN** alternative.
- Transparent, deterministic **Demo Preview Mode** when no trained model weights are present—explicitly labeled and never using random numbers or hardcoded confidences.
- Automated 4-level severity mapping and priority ranking (*Urgent*, *High*, *Normal*, *Low*).
- SQLite persistence with searchable history, CSV export, and full status-change audit logging.
- One-click downloadable **ReportLab PDF assessment reports** embedding the submitted building image, probability breakdown, priority guidance, and safety disclaimer.
- Interactive **Plotly analytics** for both operational records and genuine model evaluation metrics.

---

## 6. Project Objectives

1. Accept and validate JPG, JPEG, and PNG building photographs (single and batch uploads).
2. Classify visible damage into four categories: **No Damage**, **Minor Damage**, **Major Damage**, and **Destroyed**.
3. Provide a reproducible training and evaluation pipeline compatible with the public **xBD (xView2)** dataset.
4. Generate actionable emergency inspection priorities and track inspection statuses end-to-end.
5. Persist all records in SQLite with real-time dashboard KPIs (no hardcoded counts).
6. Produce professional, downloadable PDF assessment reports containing images, predictions, and safety disclaimers.
7. Maintain high code quality, modularity, error handling, and automated unit tests.

---

## 7. Technology Stack

| Layer | Technology |
| :--- | :--- |
| Programming Language | Python 3.9+ |
| Web Frontend | Streamlit |
| Backend Logic | Python (modular services) |
| Deep Learning / AI | TensorFlow 2.x & Keras 3 (MobileNetV2 Transfer Learning / Custom CNN) |
| Image Processing | OpenCV (`opencv-python-headless`) & Pillow |
| Data Processing | NumPy & Pandas |
| Evaluation Metrics | Scikit-learn (`accuracy`, `precision`, `recall`, `f1`, `confusion_matrix`) |
| Database | SQLite (WAL mode + foreign keys + status audit log) |
| Visualization | Plotly |
| PDF Generation | ReportLab |
| Automated Testing | Pytest |

---

## 8. System Architecture

```text
[User Uploads Building Images (JPG / JPEG / PNG)]
                    │
                    ▼
   [Validation & Quality Diagnostics]  (utils/validation.py, utils/image_utils.py)
   - Format, size (≤15 MB), integrity, min resolution (32×32)
   - Laplacian blur score, brightness & contrast diagnostics
                    │
                    ▼
      [Image Preprocessing Pipeline]   (model/preprocess.py)
   - EXIF orientation fix → RGB → Resize (224×224) → Normalize
                    │
                    ▼
    [AI Inference Engine / DamagePredictor]  (model/predict.py)
   - If trained model exists: MobileNetV2 / CNN softmax prediction + Grad-CAM
   - If missing: Clearly labeled deterministic OpenCV Demo Heuristic
                    │
                    ▼
   [Severity & Priority Mapping]  (config.py)
   - No Damage → Low | Minor → Normal | Major → High | Destroyed → Urgent
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
[SQLite Database]       [ReportLab PDF Generator]
- assessments table     - Embedded image + probabilities
- status_audit_log      - Action + mandatory disclaimer
        │
        ▼
[Streamlit Dashboard / Priority Queue / History / Plotly Analytics]
```

### Folder Structure

```text
SiteScan/
├── .streamlit/config.toml        # Theme, upload limits, custom sidebar config
├── app.py                        # Main Streamlit entrypoint
├── config.py                     # Central constants, class maps, theme, disclaimers
├── requirements.txt              # Python dependencies
├── README.md                     # Complete project documentation
├── pages/
│   ├── dashboard.py              # Module 1: Executive Dashboard
│   ├── analyze_building.py       # Modules 2–4 & 7: Upload, AI Detection, Severity & PDF
│   ├── emergency_priority.py     # Module 5: Emergency Prioritization Queue
│   ├── assessment_history.py     # Module 6: Searchable History & Audit Log
│   ├── analytics.py              # Module 8: Plotly Operational & Model Analytics
│   └── about.py                  # Project Info, Label Mapping, Training Guide & Cleanup
├── components/
│   ├── styles.py                 # Global dark-navy / white / orange CSS theme
│   ├── sidebar.py                # Branded navigation sidebar + live model status
│   ├── dashboard_cards.py        # KPI cards, hero header, status/disclaimer banners
│   └── charts.py                 # Reusable Plotly chart builders
├── model/
│   ├── preprocess.py             # Image preprocessing & OpenCV feature extraction
│   ├── train_model.py            # MobileNetV2 & Custom CNN Keras builders
│   ├── predict.py                # Inference engine, Demo fallback & Grad-CAM helper
│   └── saved_model/              # Place trained .keras/.h5 + evaluation JSONs here
├── training/
│   ├── dataset_preparation.py    # xBD polygon cropper + stratified train/val/test split
│   ├── train.py                  # End-to-end training CLI (class weights + fine-tuning)
│   └── evaluate.py               # Held-out test evaluation (Scikit-learn metrics)
├── database/
│   ├── db_connection.py          # SQLite schema & transactional context manager
│   └── db_operations.py          # CRUD, filtering, aggregates, audit log & export
├── reports/
│   └── report_generator.py       # Professional A4 ReportLab PDF builder
├── utils/
│   ├── image_utils.py            # Image loading, saving, quality metrics, sample diagrams
│   ├── validation.py             # Upload validation & text sanitization
│   └── helpers.py                # Formatting, badges, JSON artifact loading
├── assets/images/                # Static media assets
├── data/                         # Runtime SQLite DB, uploads/, sample_images/
└── tests/
    ├── test_database.py          # SQLite CRUD, audit log & aggregation tests
    ├── test_prediction.py        # Validation, Demo heuristic, Keras model & xBD tests
    └── test_reports.py           # ReportLab PDF generation tests
```

---

## 9. Module Descriptions

1. **Dashboard (`pages/dashboard.py`):** Displays live SQLite KPIs (Total, No Damage, Minor, Major, Destroyed, Active High/Urgent), donut chart, bar chart, priority chart, status breakdown, and recent assessment records. Includes a provenance toggle (*All / AI Only / Demo Only*) and an explicit button to load 4 synthetic reference diagrams into SQLite when testing an empty installation.
2. **Analyze Building (`pages/analyze_building.py`):** Supports multi-image JPG/JPEG/PNG uploads, validation, previews with remove buttons, image quality diagnostics, optional context fields (disaster type, location, notes), real-time classification, Grad-CAM overlay (when a real model is loaded), probability distribution charts, SQLite persistence, and immediate PDF download.
3. **Emergency Prioritization (`pages/emergency_priority.py`):** Ranks analyzed structures by severity (`priority_rank DESC, confidence_score DESC`), highlights active *Urgent Priority* alerts, provides search/filter controls, inline status update forms with inspector notes, and PDF exports.
4. **Assessment History (`pages/assessment_history.py`):** Full searchable/filterable browser over SQLite records with date-range filtering, CSV export, detailed image + probability view, status audit trail log, PDF download, and confirmed record deletion.
5. **Analytics (`pages/analytics.py`):** Two tabs: (a) Operational Plotly analytics (category distribution, statistics table, priorities, statuses, daily trend stacked bars, confidence histogram, disaster type counts); (b) Genuine AI Model Evaluation metrics loaded strictly from `evaluation_report.json` and `training_history.json` (never fabricated).
6. **About Project (`pages/about.py`):** Project abstract, architecture flow, xBD label mapping table, CLI training instructions, and demo-data cleanup utility.

---

## 10. Dataset Information & Label Mapping

SiteScan recommends the public **xBD (xView2) Building Damage Assessment Dataset**:
- Official site: https://xview2.org/
- License & access: Free academic/research registration on xView2.org.

### Label Mapping

| Official xBD `subtype` | SiteScan Category | Class Index | Severity | Emergency Priority | Recommended Action |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `no-damage` | **No Damage** | `0` | None / Minimal | Low Priority | Routine monitoring |
| `minor-damage` | **Minor Damage** | `1` | Minor | Normal Priority | Normal inspection |
| `major-damage` | **Major Damage** | `2` | Major | High Priority | High-priority professional inspection |
| `destroyed` | **Destroyed** | `3` | Critical / Destroyed | Urgent Priority | Urgent emergency assessment |
| `un-classified` | *Excluded* | — | — | — | Omitted from supervised training |

---

## 11. AI Model Explanation & Training Pipeline

SiteScan provides two genuine Keras architectures in `model/train_model.py`:

1. **MobileNetV2 Transfer Learning (Recommended):**
   - Pretrained ImageNet backbone (`include_top=False`), input size `224×224×3`, normalized to `[-1, 1]`.
   - Classification head: `GlobalAveragePooling2D → BatchNormalization → Dropout(0.35) → Dense(256, ReLU) → BatchNormalization → Dropout(0.21) → Dense(4, Softmax)`.
   - Two-stage training:
     - **Stage 1:** Frozen backbone warmup with Adam (`lr=1e-4`).
     - **Stage 2:** Unfreezes the top 35 layers (keeping BatchNorm frozen) and fine-tunes with lower learning rate (`lr=1e-5`).
2. **Custom Multi-Block CNN (Offline Alternative):**
   - 4 convolutional blocks (`32 → 64 → 128 → 256` filters) with BatchNorm, MaxPooling, Dropout, GlobalAveragePooling, and Softmax output, normalized to `[0, 1]`.

Both architectures include:
- In-graph **data augmentation** (`RandomFlip`, `RandomRotation`, `RandomZoom`, `RandomContrast`).
- **Class imbalance handling** via Scikit-learn `compute_class_weight("balanced", ...)`.
- Callbacks: `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau`, and `CSVLogger`.
- Honest held-out test evaluation generating `evaluation_report.json`, `confusion_matrix.json`, and `training_history.json`.

### Honest Missing-Model Behavior (Demo Preview Mode)
No pre-trained xBD weights are shipped in this repository, and **no fake accuracy metrics are claimed**. When `model/saved_model/` has no trained `.keras`/`.h5` file:
- SiteScan activates a clearly labeled **Demo / Untrained Preview Mode**.
- Instead of random predictions or hardcoded confidence scores, it computes a **deterministic OpenCV visual-feature heuristic** from actual image measurements (Canny edge density, Sobel gradient orientation entropy, Laplacian texture roughness, dark cavity/shadow ratio, low-saturation rubble dominance, and block-wise spatial irregularity).
- Every demo record is stored with `is_demo = 1` and prominently tagged across the UI and PDF reports.

---

## 12. Installation Instructions

```bash
# 1. Navigate to the SiteScan directory
cd SiteScan

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 13. Execution Commands

### Launch the Web Application

```bash
streamlit run app.py
```

The application opens locally at `http://localhost:8501`.

### Prepare Dataset & Train a Real Model

```bash
# Step 1: Extract building footprint crops from raw xBD (post-disaster images + JSON labels)
python -m training.dataset_preparation \
    --mode xbd \
    --input-dir /path/to/xbd/train \
    --output-dir data/prepared_dataset \
    --padding-ratio 0.25 \
    --min-crop-px 40

# Alternative: Split an already-sorted folder dataset
python -m training.dataset_preparation \
    --mode folders \
    --input-dir /path/to/class_folders \
    --output-dir data/prepared_dataset

# Step 2: Train MobileNetV2 Transfer Learning model
python -m training.train \
    --data-dir data/prepared_dataset \
    --arch mobilenetv2 \
    --epochs 20 \
    --fine-tune-epochs 10 \
    --batch-size 32

# Alternative: Train Custom CNN from scratch
python -m training.train \
    --data-dir data/prepared_dataset \
    --arch cnn \
    --epochs 30 \
    --batch-size 32

# Step 3: Evaluate trained model on held-out test set
python -m training.evaluate \
    --model-path model/saved_model/sitescan_mobilenetv2.keras \
    --test-dir data/prepared_dataset/test
```

Once training completes, restart `streamlit run app.py` — SiteScan automatically detects `model/saved_model/sitescan_mobilenetv2.keras` (or `sitescan_cnn.keras`) and switches from Demo Preview Mode to genuine AI inference.

---

## 14. Testing Instructions

Run the full automated unit-test suite:

```bash
pytest -v
```

Tests verify:
- `tests/test_database.py`: Schema init, CRUD, sequential codes, search/filter/sort, status updates & audit logs, aggregate summaries, demo cleanup, and invalid-input guards.
- `tests/test_prediction.py`: Image validation edge cases, preprocessing tensors, deterministic Demo heuristic, real Keras CNN save/load/predict + Grad-CAM overlay, WKT polygon parsing & xBD preparation split, and real Scikit-learn evaluation pipeline.
- `tests/test_reports.py`: ReportLab PDF generation with/without embedded images, Demo warning notice, low-confidence caution, and safety disclaimer.

---

## 15. Limitations

- **Preliminary visual screening only:** Computer vision cannot detect hidden interior distress, foundation settlement beneath grade, compromised rebar, or load-bearing instability.
- **No pre-trained xBD weights bundled:** Users must download xBD from `https://xview2.org/` and run `training/train.py` to produce genuine disaster-trained weights and real accuracy benchmarks.
- **Domain shift:** Models trained on overhead satellite crops (xBD) may lose accuracy on ground-level smartphone photos unless fine-tuned with street-level disaster imagery.
- **Single-image context:** Severe occlusion, darkness, smoke, or heavy blur reduces visual classification reliability.

---

## 16. Future Enhancements

- Fine-tune on combined **aerial (xBD)** and **ground-level** disaster datasets (e.g., CrisisMMD / MEDIC).
- Add **semantic segmentation / bounding-box localization** (U-Net / YOLOv8) to outline cracks and collapsed roofs directly.
- Integrate **GPS metadata extraction & interactive GIS map** (Folium / Deck.gl) plotting urgent inspection hotspots.
- Add **pre- vs post-disaster Siamese comparison** supporting paired xBD imagery.
- Support role-based authentication and PostgreSQL backend for multi-agency field deployments.
- Mobile-first offline PWA capture queue for low-connectivity disaster zones.
