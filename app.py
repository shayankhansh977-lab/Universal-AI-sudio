
import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
import plotly.express as px
import pandas as pd
import numpy as np
import hashlib
import json
import uuid

from sklearn.metrics import confusion_matrix

from ml_engine.automl import (
    get_excel_sheets,
    load_dataset,
    analyze_dataset,
    clean_dataset,
    detect_task,
    preprocess_dataset,
    train_models,
    export_model
)

from ml_engine.prediction_generator import generate_prediction_code
from ml_engine.package_exporter import create_project_zip

from cv_engine.batch_pipeline import CVBatchPipeline


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Universal AI Studio",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. CUSTOM CSS
# =====================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    --bg: #090D19;
    --purple: #9675FF;
    --cyan: #43D9E8;
    --text-primary: #F5F3FF;
    --text-secondary: #D1D9EB;
    --text-muted: #AAB6CE;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(112,76,220,.12), transparent 35%),
        radial-gradient(ellipse at 90% 10%, rgba(40,180,210,.08), transparent 30%),
        var(--bg);
    font-family: 'Inter', sans-serif;
    color: var(--text-primary) !important;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1500px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

/* =====================================================
   TEXT VISIBILITY
===================================================== */

.stApp p,
.stApp li,
.stApp label,
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {
    font-family: 'Inter', sans-serif;
    overflow-wrap: anywhere;
    word-break: normal;
}

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {
    color: #F5F3FF !important;
    opacity: 1 !important;
    font-weight: 700 !important;
}

.stApp [data-testid="stMarkdownContainer"] p,
.stApp [data-testid="stMarkdownContainer"] li {
    color: #E2E8F0 !important;
    opacity: 1 !important;
}

.stApp [data-testid="stWidgetLabel"],
.stApp [data-testid="stWidgetLabel"] p,
.stApp [data-testid="stWidgetLabel"] label {
    color: #F0F2FF !important;
    opacity: 1 !important;
    font-weight: 600 !important;
}

.stApp [data-testid="stCaptionContainer"],
.stApp [data-testid="stCaptionContainer"] p {
    color: #BFCBE0 !important;
    opacity: 1 !important;
}

.stApp strong,
.stApp b {
    color: #FFFFFF !important;
}

.stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stExpander"] summary p {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

/* Prevent text and columns from overflowing */

.stApp [data-testid="column"],
.stApp [data-testid="stHorizontalBlock"],
.stApp [data-testid="stVerticalBlock"] {
    min-width: 0 !important;
}

.stApp [data-testid="stMarkdownContainer"] {
    overflow-wrap: anywhere;
}

.stApp button,
.stApp [role="button"] {
    white-space: normal !important;
    overflow-wrap: anywhere !important;
}

/* =====================================================
   ALERTS
===================================================== */

.stApp [data-testid="stAlert"] {
    background: rgba(40, 65, 110, 0.30) !important;
    border: 1px solid rgba(120, 145, 220, 0.35) !important;
    border-radius: 12px !important;
}

.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] span {
    color: #F0F4FF !important;
    opacity: 1 !important;
}

/* =====================================================
   METRICS
===================================================== */

.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricLabel"] p {
    color: #C5D0E5 !important;
}

.stApp [data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

/* =====================================================
   INPUTS
===================================================== */

.stApp input,
.stApp textarea {
    color: #182033 !important;
    -webkit-text-fill-color: #182033 !important;
    background-color: #FFFFFF !important;
    border-radius: 8px !important;
}

/* Selectbox selected value */

.stApp [data-baseweb="select"] {
    color: #182033 !important;
}

.stApp [data-baseweb="select"] > div {
    color: #182033 !important;
    background-color: #FFFFFF !important;
}

.stApp [data-baseweb="select"] * {
    color: #182033 !important;
    -webkit-text-fill-color: #182033 !important;
}

/* Dropdown options */

[data-baseweb="popover"],
[data-baseweb="popover"] *,
[data-baseweb="menu"],
[data-baseweb="menu"] * {
    color: #182033 !important;
}

[data-baseweb="popover"] ul,
[data-baseweb="menu"] ul {
    background-color: #FFFFFF !important;
}

[data-baseweb="popover"] li,
[data-baseweb="menu"] li {
    background-color: #FFFFFF !important;
}

[data-baseweb="popover"] li:hover,
[data-baseweb="menu"] li:hover {
    background-color: #E9E5FF !important;
}

/* Number input */

.stApp [data-testid="stNumberInput"] button {
    color: #182033 !important;
}

/* =====================================================
   FILE UPLOADER
===================================================== */

.stApp [data-testid="stFileUploader"] {
    width: 100%;
    color: #FFFFFF !important;
}

.stApp [data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(
        135deg,
        #171F35,
        #202B48
    ) !important;
    border: 2px dashed #8976E8 !important;
    border-radius: 16px !important;
    padding: 25px !important;
    transition: all .25s ease !important;
}

.stApp [data-testid="stFileUploaderDropzone"]:hover {
    border-color: #43D9E8 !important;
    background: linear-gradient(
        135deg,
        #202944,
        #263653
    ) !important;
    box-shadow: 0 8px 25px rgba(100, 90, 220, .16);
}

.stApp [data-testid="stFileUploaderDropzone"] p,
.stApp [data-testid="stFileUploaderDropzone"] span,
.stApp [data-testid="stFileUploaderDropzone"] small,
.stApp [data-testid="stFileUploaderDropzone"] div {
    color: #F0F3FF !important;
    opacity: 1 !important;
}

/* Material upload icon */

.stApp [data-testid="stFileUploader"] .material-symbols-rounded,
.stApp [data-testid="stFileUploader"] [data-testid="stIconMaterial"] {
    font-family: "Material Symbols Rounded" !important;
    font-weight: normal !important;
    font-style: normal !important;
    font-size: 20px !important;
    line-height: 1 !important;
    letter-spacing: normal !important;
    text-transform: none !important;
    white-space: nowrap !important;
    word-wrap: normal !important;
    direction: ltr !important;
    -webkit-font-feature-settings: 'liga';
    -webkit-font-smoothing: antialiased;
}

.stApp [data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(
        100deg,
        #7657E8,
        #477DEB
    ) !important;
    border: 1px solid rgba(190, 175, 255, .35) !important;
    border-radius: 10px !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
    padding: 7px 18px !important;
}

.stApp [data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
    opacity: 1 !important;
}

.stApp [data-testid="stFileUploaderDropzone"] button:hover {
    background: linear-gradient(
        100deg,
        #947AFF,
        #43BBD9
    ) !important;
    border-color: #B9AAFF !important;
}

.stApp [data-testid="stFileUploader"] section,
.stApp [data-testid="stFileUploader"] section span,
.stApp [data-testid="stFileUploader"] section small {
    color: #E8EDFF !important;
    opacity: 1 !important;
}

.stApp [data-testid="stFileUploader"] label {
    color: #FFFFFF !important;
    font-weight: 600 !important;
}

.stApp [data-testid="stFileUploader"] input[type="file"] {
    color: transparent !important;
    background: transparent !important;
}

/* =====================================================
   DATAFRAMES
===================================================== */

.stApp [data-testid="stDataFrame"] {
    border: 1px solid rgba(145,160,205,.18);
    border-radius: 10px;
    overflow: hidden;
}

/* =====================================================
   BUTTONS
===================================================== */

.stButton > button {
    border-radius: 10px;
    border: 1px solid rgba(150,120,255,.35);
    background: linear-gradient(
        100deg,
        #7657E8,
        #477DEB
    );
    color: #FFFFFF !important;
    font-weight: 700;
    transition: .2s;
    min-height: 42px;
}

.stButton > button:hover {
    border-color: #A995FF;
    color: #FFFFFF !important;
    box-shadow: 0 5px 20px rgba(120,90,240,.25);
}

.stDownloadButton > button {
    color: #FFFFFF !important;
    background: linear-gradient(
        100deg,
        #7657E8,
        #477DEB
    ) !important;
}

.stDownloadButton > button * {
    color: #FFFFFF !important;
}

/* =====================================================
   SIDEBAR
===================================================== */

[data-testid="stSidebar"] {
    background: #0D1322;
    border-right: 1px solid rgba(150,160,200,.12);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] small,
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] {
    color: #E8EDFF !important;
    opacity: 1 !important;
}

[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    color: #BFCBE0 !important;
}

.brand {
    font-size: 23px;
    font-weight: 800;
    letter-spacing: -1px;
    background: linear-gradient(90deg,#B69AFF,#43D9E8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.brand-sub {
    color: #AAB6CE;
    font-size: 10px;
    letter-spacing: 2px;
    margin-top: 5px;
}

[data-testid="stSidebar"] [data-testid="stImage"] {
    margin: 4px 0 12px 0;
}

[data-testid="stSidebar"] [data-testid="stImage"] img {
    border-radius: 12px;
    border: 1px solid rgba(150,125,255,.22);
    box-shadow: 0 8px 28px rgba(75,65,190,.16);
}

/* =====================================================
   DASHBOARD COMPONENTS
===================================================== */

.hero {
    padding: 36px;
    border: 1px solid rgba(150,125,255,.25);
    border-radius: 22px;
    background:
        radial-gradient(circle at 85% 15%,rgba(60,190,220,.17),transparent 30%),
        linear-gradient(120deg,#1A1B38,#121C30);
    box-shadow: 0 15px 50px rgba(0,0,0,.18);
    margin-bottom: 28px;
}

.hero-tag {
    color: #BDAAFF;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.section-title {
    font-size: 19px;
    font-weight: 700;
    color: #F3F4FF !important;
    margin: 25px 0 5px;
}

.section-desc {
    color: #C0CBE0 !important;
    font-size: 12px;
    margin-bottom: 18px;
}

.glass-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(
        145deg,
        rgba(27,36,60,.92),
        rgba(16,23,41,.92)
    );
    border: 1px solid rgba(145,160,205,.15);
    border-radius: 17px;
    padding: 22px;
    min-height: 150px;
    box-shadow: 0 10px 30px rgba(0,0,0,.12);
    transform-style: preserve-3d;
    will-change: transform;
    transition:
        transform .18s ease,
        border-color .2s ease,
        box-shadow .2s ease;
}

.glass-card:hover {
    border-color: rgba(150,120,255,.65);
    box-shadow: 0 15px 35px rgba(100,80,220,.18);
}

.engine-card {
    min-height: 255px;
}

.metric-label {
    font-size: 11px;
    color: #C5D0E5 !important;
    font-weight: 600;
    letter-spacing: 1px;
}

.metric-value {
    font-size: 27px;
    color: #FFFFFF !important;
    font-weight: 800;
    margin-top: 12px;
}

.metric-note {
    font-size: 11px;
    color: #BFCBE0 !important;
    margin-top: 5px;
}

.engine-icon {
    font-size: 25px;
    margin-bottom: 13px;
    transform: translateZ(20px);
}

.engine-name {
    color: #F3F3FF !important;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 9px;
    transform: translateZ(15px);
}

.engine-desc {
    color: #C5CEE0 !important;
    font-size: 12px;
    line-height: 1.8;
    min-height: 65px;
}

.engine-tag {
    display: inline-block;
    color: #D5C9FF !important;
    background: rgba(150,117,255,.13);
    padding: 7px 10px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 700;
    margin-top: 12px;
}

.status-dot {
    color: #43D9A0 !important;
}

.footer {
    text-align: center;
    font-size: 10px;
    color: #BFCBE0 !important;
    padding: 30px 0 5px;
    letter-spacing: 1px;
}

/* =====================================================
   COMPUTER VISION
===================================================== */

.cv-panel {
    background: linear-gradient(145deg,#1B243C,#101729);
    border: 1px solid rgba(145,160,205,.18);
    border-radius: 16px;
    padding: 20px;
    margin: 12px 0;
}

.cv-panel-title {
    color: #BDAAFF;
    font-size: 13px;
    font-weight: 800;
    letter-spacing: 1px;
    margin-bottom: 8px;
}

.cv-muted {
    color: #C5CEE0;
    font-size: 12px;
    line-height: 1.7;
}

hr {
    border-color: rgba(145,160,205,.20);
}

@media (max-width: 768px) {
    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .hero {
        padding: 22px;
    }

    .glass-card {
        min-height: auto;
    }
}

@media (prefers-reduced-motion: reduce) {
    .glass-card, .hero, .stButton > button {
        transition: none !important;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. CURSOR SPOTLIGHT + 3D INTERACTION
# =====================================================

components.html("""
<script>
(function () {
    try {
        const doc = window.parent.document;
        const win = window.parent;

        if (doc.getElementById("uas-effects-style")) return;

        const spotlight = doc.createElement("div");
        spotlight.id = "uas-cursor-spotlight";

        Object.assign(spotlight.style, {
            position: "fixed",
            width: "380px",
            height: "380px",
            borderRadius: "50%",
            pointerEvents: "none",
            zIndex: "999999",
            background: "radial-gradient(circle, rgba(126,91,255,.13) 0%, rgba(55,190,220,.07) 35%, transparent 70%)",
            transform: "translate(-50%, -50%)",
            left: "-500px",
            top: "-500px",
            transition: "opacity .2s ease",
            opacity: "0"
        });

        doc.body.appendChild(spotlight);

        const style = doc.createElement("style");
        style.id = "uas-effects-style";

        style.textContent = `
            .glass-card.uas-clicked {
                animation: uasClick .35s ease;
            }

            @keyframes uasClick {
                0% { scale: 1; }
                45% { scale: .975; }
                100% { scale: 1; }
            }

            .glass-card {
                cursor: default;
            }
        `;

        doc.head.appendChild(style);

        let mouseX = -500;
        let mouseY = -500;
        let targetX = -500;
        let targetY = -500;

        function animateSpotlight() {
            mouseX += (targetX - mouseX) * .14;
            mouseY += (targetY - mouseY) * .14;

            spotlight.style.left = mouseX + "px";
            spotlight.style.top = mouseY + "px";

            win.requestAnimationFrame(animateSpotlight);
        }

        animateSpotlight();

        doc.addEventListener("mousemove", function (event) {
            targetX = event.clientX;
            targetY = event.clientY;
            spotlight.style.opacity = "1";
        });

        doc.addEventListener("mouseleave", function () {
            spotlight.style.opacity = "0";
        });

        function attachCardEffects() {
            const cards = doc.querySelectorAll(".glass-card");

            cards.forEach(function (card) {
                if (card.dataset.uasReady === "true") return;

                card.dataset.uasReady = "true";

                card.addEventListener("mousemove", function (event) {
                    const rect = card.getBoundingClientRect();

                    const x = (event.clientX - rect.left) / rect.width;
                    const y = (event.clientY - rect.top) / rect.height;

                    const rotateY = (x - .5) * 9;
                    const rotateX = (.5 - y) * 9;

                    card.style.transform =
                        "perspective(900px) rotateX(" + rotateX +
                        "deg) rotateY(" + rotateY +
                        "deg) translateY(-4px)";
                });

                card.addEventListener("mouseleave", function () {
                    card.style.transform =
                        "perspective(900px) rotateX(0deg) rotateY(0deg)";
                });

                card.addEventListener("click", function () {
                    card.classList.remove("uas-clicked");
                    void card.offsetWidth;
                    card.classList.add("uas-clicked");

                    win.setTimeout(function () {
                        card.classList.remove("uas-clicked");
                    }, 400);
                });
            });
        }

        attachCardEffects();

        const observer = new MutationObserver(function () {
            attachCardEffects();
        });

        observer.observe(doc.body, {
            childList: true,
            subtree: true
        });

    } catch (error) {
        console.warn("Universal AI Studio effects unavailable:", error);
    }
})();
</script>
""", height=0)


# =====================================================
# 4. SESSION STATE
# =====================================================

defaults = {
    "ml_dataset_signature": None,
    "ml_original_df": None,
    "ml_cleaned_df": None,
    "ml_clean_report": None,
    "ml_training_result": None,
    "ml_training_signature": None,
    "ml_dataset_count": 0,
    "ml_trained_count": 0,
    "ml_preprocessed_df": None,
    "ml_preprocessing_info": None,
    "ml_preprocessing_signature": None,

    # Computer Vision
    "cv_pipeline": None,
    "cv_model_loaded": False,
    "cv_model_name": None,
    "cv_model_task": "object_detection",
    "cv_model_path": None,
    "cv_batch_result": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def get_file_signature(uploaded_file):
    return hashlib.md5(uploaded_file.getvalue()).hexdigest()


def display_metric(label, value, note=""):
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def dataframe_download(df, filename, key):
    csv_data = df.to_csv(index=False).encode("utf-8-sig")

    st.download_button(
        "⬇ Download CSV",
        data=csv_data,
        file_name=filename,
        mime="text/csv",
        key=key,
        use_container_width=True
    )


def reset_dataset_results():
    st.session_state.ml_cleaned_df = None
    st.session_state.ml_clean_report = None

    st.session_state.ml_training_result = None
    st.session_state.ml_training_signature = None

    st.session_state.ml_preprocessed_df = None
    st.session_state.ml_preprocessing_info = None
    st.session_state.ml_preprocessing_signature = None


def normalize_scaling(scaling):
    if scaling == "No Scaling":
        return "None"
    return scaling


def get_model_info(result):
    return {
        "platform": "Universal AI Studio",
        "model_name": result["best_model_name"],
        "task": result["task"],
        "target_column": result["target_column"],
        "feature_columns": result["feature_columns"],
        "encoding": result["encoding"],
        "scaling": result["scaling"],
        "test_size": result["test_size"],
        "cross_validation_score": result["cv_score"],
        "metrics": result["best_metrics"]
    }


def get_prediction_code():
    return generate_prediction_code()


def safe_json(data):
    return json.dumps(data, indent=4, default=str)


def get_cv_pipeline():
    """Create the CV pipeline once per Streamlit session."""

    if st.session_state.cv_pipeline is None:
        st.session_state.cv_pipeline = CVBatchPipeline(
            work_dir="outputs/cv_pipeline",
            device="cpu",
            image_size=(640, 640),
            batch_size=16
        )

    return st.session_state.cv_pipeline


def save_uploaded_model(uploaded_model):
    """Save uploaded YOLO weights to a persistent project folder."""

    model_dir = Path("outputs/cv_uploaded_models")
    model_dir.mkdir(parents=True, exist_ok=True)

    safe_filename = Path(uploaded_model.name).name
    model_path = model_dir / safe_filename

    model_path.write_bytes(uploaded_model.getvalue())

    return str(model_path.resolve())


def save_uploaded_images(uploaded_images):
    """Save uploaded images into a unique folder."""

    upload_dir = (
        Path("outputs/cv_streamlit_uploads")
        / uuid.uuid4().hex
    )

    upload_dir.mkdir(parents=True, exist_ok=True)

    image_paths = []

    for uploaded_image in uploaded_images:

        filename = Path(uploaded_image.name).name
        destination = upload_dir / filename

        destination.write_bytes(uploaded_image.getvalue())

        image_paths.append(str(destination.resolve()))

    return image_paths


def get_report_path(reports, report_type):
    """Resolve a report path from the batch prediction result."""

    if not isinstance(reports, dict):
        return None

    value = reports.get(report_type)

    if not value:
        return None

    if isinstance(value, dict):
        value = value.get("path") or value.get("file")

    if not value:
        return None

    path = Path(str(value))

    if path.exists() and path.is_file():
        return path

    return None


def show_cv_batch_results(result):
    """Display batch prediction summary and per-image results."""

    if not isinstance(result, dict):
        st.warning("No valid prediction result is available.")
        return

    summary = result.get("summary", {})

    st.divider()
    st.subheader("Prediction Summary")

    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric(
            "Total Images",
            summary.get("total_images", 0)
        )

    with m2:
        st.metric(
            "Processed",
            summary.get("processed", 0)
        )

    with m3:
        st.metric(
            "Failed",
            summary.get("failed", 0)
        )

    with m4:
        st.metric(
            "Low Confidence",
            summary.get("low_confidence", 0)
        )

    st.caption(
        f"Logical batch size: {summary.get('batch_size', 0)} | "
        f"Batches processed: {summary.get('batches_processed', 0)}"
    )

    results = result.get("results", [])

    if not results:
        st.info("No individual prediction results were returned.")
        return

    st.subheader("Image Prediction Results")

    result_rows = []

    for item in results:

        result_rows.append({
            "Image": item.get("filename", ""),
            "Status": item.get("status", ""),
            "Success": item.get("success", False),
            "Predicted Class": item.get("predicted_class", ""),
            "Confidence": (
                round(float(item["confidence"]), 4)
                if item.get("confidence") is not None
                else None
            ),
            "Detections": item.get("detections_count", 0),
            "Error": item.get("error", "")
        })

    results_df = pd.DataFrame(result_rows)

    st.dataframe(
        results_df,
        use_container_width=True,
        hide_index=True
    )

    with st.expander("View annotated images"):

        annotated_items = [
            item for item in results
            if item.get("annotated_image_path")
        ]

        if not annotated_items:
            st.info("No annotated images were generated.")
        else:

            for index, item in enumerate(annotated_items):

                image_path = Path(
                    item["annotated_image_path"]
                )

                if image_path.exists():

                    st.markdown(
                        f"**{item.get('filename', f'Image {index + 1}')}**"
                    )

                    st.image(
                        str(image_path),
                        use_container_width=True
                    )

    reports = result.get("reports", {})

    st.subheader("Download Prediction Reports")

    report_col1, report_col2 = st.columns(2)

    with report_col1:

        json_path = get_report_path(reports, "json")

        if json_path:

            st.download_button(
                "⬇ Download JSON Report",
                data=json_path.read_bytes(),
                file_name="cv_batch_prediction_report.json",
                mime="application/json",
                key="cv_download_json",
                use_container_width=True
            )

        else:
            st.info("JSON report path is not available.")

    with report_col2:

        csv_path = get_report_path(reports, "csv")

        if csv_path:

            st.download_button(
                "⬇ Download CSV Report",
                data=csv_path.read_bytes(),
                file_name="cv_batch_prediction_report.csv",
                mime="text/csv",
                key="cv_download_csv",
                use_container_width=True
            )

        else:
            st.info("CSV report path is not available.")


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:

    BRAND_IMAGE = (
        Path(__file__).parent
        / "assets"
        / "universal_ai_studio_banner.png"
    )

    if BRAND_IMAGE.exists():
        st.image(
            str(BRAND_IMAGE),
            use_container_width=True
        )
    else:
        st.markdown(
            '<div class="brand">✦ UNIVERSAL AI</div>'
            '<div class="brand-sub">INTELLIGENCE STUDIO</div>',
            unsafe_allow_html=True
        )

    st.write("")
    st.divider()

    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        [
            "Dashboard",
            "Machine Learning",
            "Computer Vision",
            "Deep Learning"
        ],
        label_visibility="collapsed"
    )

    st.divider()

    st.caption("PLATFORM STATUS")

    st.markdown(
        '<span class="status-dot">●</span> System Online',
        unsafe_allow_html=True
    )

    st.caption("Universal AI Studio • v1.0")


# =====================================================
# 7. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <div class="hero-tag">
            ✦ YOUR AI DEVELOPMENT WORKSPACE
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Platform Overview</div>'
        '<div class="section-desc">A quick overview of your AI workspace.</div>',
        unsafe_allow_html=True
    )

    metrics = [
        ("AI ENGINES", "03", "Machine Learning • Computer Vision • Deep Learning"),
        (
            "TRAINED MODELS",
            str(st.session_state.ml_trained_count).zfill(2),
            "Models trained in this session"
        ),
        (
            "DATASETS",
            str(st.session_state.ml_dataset_count).zfill(2),
            "Datasets uploaded in this session"
        ),
        ("PLATFORM", "READY", "Development environment")
    ]

    columns = st.columns(4)

    for col, (label, value, note) in zip(columns, metrics):
        with col:
            display_metric(label, value, note)

    st.markdown(
        '<div class="section-title">Explore AI Engines</div>'
        '<div class="section-desc">Choose an engine to start working.</div>',
        unsafe_allow_html=True
    )

    engines = [
        (
            "📊",
            "Machine Learning",
            "Upload datasets, clean data, explore patterns, train models and export the best model.",
            "ENGINE AVAILABLE"
        ),
        (
            "👁️",
            "Computer Vision",
            "Upload YOLO models, detect objects and run batch image predictions.",
            "ENGINE AVAILABLE"
        ),
        (
            "🧠",
            "Deep Learning",
            "Build neural networks, train CNN models and use transfer learning.",
            "COMING IN NEXT DEVELOPMENT STAGE"
        )
    ]

    columns = st.columns(3)

    for col, (icon, name, description, tag) in zip(columns, engines):
        with col:
            st.markdown(f"""
            <div class="glass-card engine-card">
                <div class="engine-icon">{icon}</div>
                <div class="engine-name">{name} Engine</div>
                <div class="engine-desc">{description}</div>
                <div class="engine-tag">{tag}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">Workspace Activity</div>'
        '<div class="section-desc">Current platform development status.</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="glass-card">
        <div class="metric-label">UNIVERSAL AI STUDIO MVP</div>
        <div class="metric-note">
            Machine Learning and Computer Vision batch prediction
            workflows are available.
            Deep Learning is under development.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 8. MACHINE LEARNING ENGINE
# =====================================================

elif page == "Machine Learning":

    st.title("📊 Machine Learning Engine")

    st.caption(
        "Upload a dataset, clean and prepare the data, explore it, "
        "train multiple ML models and export the best-performing model."
    )

    st.divider()

    # =================================================
    # 01 DATASET UPLOAD
    # =================================================

    st.subheader("01 · Upload Dataset")

    st.write(
        "Choose a CSV or Excel file to begin your machine learning workflow."
    )

    uploaded_file = st.file_uploader(
        "Choose your dataset",
        type=["csv", "xlsx", "xls"],
        help="Supported formats: CSV, XLSX and XLS."
    )

    if uploaded_file is None:

        st.info(
            "No dataset uploaded yet. Upload a CSV or Excel file to get started."
        )

        st.markdown("""
        <div class="glass-card">
            <div class="metric-label">SUPPORTED FILE FORMATS</div>
            <div class="metric-value">CSV · XLSX · XLS</div>
            <div class="metric-note">
                Your dataset will be analyzed, cleaned, prepared and used for model training.
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:

        try:

            signature = get_file_signature(uploaded_file)

            # -----------------------------------------
            # EXCEL SHEET SELECTION
            # -----------------------------------------

            sheet_name = None

            if uploaded_file.name.lower().endswith((".xlsx", ".xls")):

                sheet_names = get_excel_sheets(uploaded_file)

                if not sheet_names:
                    st.error("No worksheets were found in this Excel file.")
                    st.stop()

                st.selectbox(
                    "Choose worksheet",
                    sheet_names,
                    key="ml_excel_sheet"
                )

                sheet_name = st.session_state.ml_excel_sheet

            dataset_key = (signature, sheet_name)

            # -----------------------------------------
            # RESET WHEN DATASET CHANGES
            # -----------------------------------------

            if dataset_key != st.session_state.ml_dataset_signature:

                st.session_state.ml_dataset_signature = dataset_key
                st.session_state.ml_original_df = None

                reset_dataset_results()

                st.session_state.ml_dataset_count += 1

            if st.session_state.ml_original_df is None:

                st.session_state.ml_original_df = load_dataset(
                    uploaded_file,
                    sheet_name=sheet_name
                )

            original_df = st.session_state.ml_original_df

            if original_df.empty:
                st.error("The uploaded dataset has no rows.")
                st.stop()

            if len(original_df.columns) < 1:
                st.error("No columns were found in this dataset.")
                st.stop()

            # =================================================
            # 02 DATASET PREVIEW
            # =================================================

            st.divider()
            st.subheader("02 · Dataset Preview")

            st.caption(
                f"File: {uploaded_file.name} | "
                f"{original_df.shape[0]} rows × "
                f"{original_df.shape[1]} columns"
            )

            st.write(
                "Here is a preview of the first 100 rows of your uploaded data."
            )

            st.dataframe(
                original_df.head(100),
                use_container_width=True
            )

            with st.expander("View all dataset rows"):
                st.dataframe(
                    original_df,
                    use_container_width=True
                )

            # =================================================
            # 03 DATASET ANALYSIS
            # =================================================

            st.divider()
            st.subheader("03 · Dataset Analysis")

            st.write(
                "Review the dataset size, missing values, duplicate rows and column details."
            )

            analysis = analyze_dataset(original_df)

            total_cells = original_df.shape[0] * original_df.shape[1]

            missing_percentage = (
                analysis["missing_values"] / total_cells * 100
                if total_cells > 0
                else 0
            )

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.metric("Total Rows", analysis["rows"])

            with c2:
                st.metric("Total Columns", analysis["columns"])

            with c3:
                st.metric("Missing Values", analysis["missing_values"])

            with c4:
                st.metric("Duplicate Rows", analysis["duplicates"])

            c5, c6 = st.columns(2)

            with c5:
                st.metric("Missing Data", f"{missing_percentage:.2f}%")

            with c6:
                st.metric(
                    "Memory Used",
                    f"{analysis['memory_usage']:.2f} MB"
                )

            st.markdown("**Column Details**")

            column_info = pd.DataFrame({
                "Column Name": original_df.columns,
                "Data Type": original_df.dtypes.astype(str).values,
                "Missing Values": original_df.isnull().sum().values,
                "Unique Values": original_df.nunique().values
            })

            st.dataframe(
                column_info,
                use_container_width=True
            )

            # =================================================
            # 04 DATA CLEANING
            # =================================================

            st.divider()
            st.subheader("04 · Data Cleaning")

            st.write(
                "Remove duplicate rows and completely empty rows or columns."
            )

            if st.button(
                "✨ Clean Dataset",
                key="clean_dataset_button"
            ):

                with st.spinner("Cleaning your dataset..."):

                    cleaned_df, report = clean_dataset(original_df)

                st.session_state.ml_cleaned_df = cleaned_df
                st.session_state.ml_clean_report = report

                st.session_state.ml_training_result = None
                st.session_state.ml_training_signature = None

                st.session_state.ml_preprocessed_df = None
                st.session_state.ml_preprocessing_info = None
                st.session_state.ml_preprocessing_signature = None

                st.success("Dataset cleaning completed successfully.")

            if st.session_state.ml_cleaned_df is not None:

                cleaned_df = st.session_state.ml_cleaned_df
                report = st.session_state.ml_clean_report

                st.markdown("**Cleaning Results**")

                r1, r2, r3, r4 = st.columns(4)

                with r1:
                    st.metric("Rows Before Cleaning", report["original_rows"])

                with r2:
                    st.metric("Rows After Cleaning", report["final_rows"])

                with r3:
                    st.metric("Duplicates Removed", report["duplicates_removed"])

                with r4:
                    st.metric("Empty Rows Removed", report["empty_rows_removed"])

                st.write(
                    "Completely empty columns removed:",
                    report["empty_columns_removed"]
                )

                st.markdown("**Cleaned Dataset Preview**")

                st.dataframe(
                    cleaned_df.head(100),
                    use_container_width=True
                )

                dataframe_download(
                    cleaned_df,
                    "cleaned_dataset.csv",
                    "download_cleaned_dataset"
                )

                active_df = cleaned_df

            else:

                active_df = original_df

                st.info(
                    "The original dataset is currently in use. "
                    "Click Clean Dataset to create and use a cleaned copy."
                )

            # =================================================
            # 05 DATA PREPROCESSING
            # =================================================

            st.divider()
            st.subheader("05 · Data Preprocessing")

            st.write(
                "Prepare your data for machine learning by encoding "
                "categorical columns and scaling numerical columns."
            )

            st.info(
                "This creates a separate ML-ready dataset. "
                "Your original and cleaned datasets remain unchanged."
            )

            preprocessing_signature = None

            if len(active_df.columns) < 2:

                st.warning(
                    "At least two columns are required for preprocessing."
                )

            else:

                preprocessing_target = st.selectbox(
                    "Choose the target column",
                    active_df.columns.tolist(),
                    key="preprocessing_target"
                )

                preprocessing_task = st.selectbox(
                    "Choose the target type",
                    ["Auto", "Classification", "Regression"],
                    key="preprocessing_task"
                )

                encoding_method = st.selectbox(
                    "Choose categorical encoding",
                    [
                        "One-Hot Encoding",
                        "Ordinal Encoding"
                    ],
                    key="preprocessing_encoding"
                )

                scaling_method = st.selectbox(
                    "Choose numerical scaling",
                    [
                        "StandardScaler",
                        "MinMaxScaler",
                        "No Scaling"
                    ],
                    key="preprocessing_scaling"
                )

                if active_df[preprocessing_target].notna().any():

                    detected_task = detect_task(
                        active_df[preprocessing_target].dropna()
                    )

                else:

                    detected_task = "Unknown"

                st.caption(
                    f"Automatically detected target type: {detected_task}"
                )

                preprocessing_signature = (
                    signature,
                    sheet_name,
                    bool(st.session_state.ml_cleaned_df is not None),
                    preprocessing_target,
                    preprocessing_task,
                    encoding_method,
                    scaling_method
                )

                if st.button(
                    "⚙️ Preprocess Dataset",
                    key="preprocess_dataset_button",
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "Preparing your dataset..."
                        ):

                            processed_df, preprocessing_info = (
                                preprocess_dataset(
                                    active_df,
                                    target_column=preprocessing_target,
                                    task=preprocessing_task,
                                    encoding=encoding_method,
                                    scaling=normalize_scaling(scaling_method)
                                )
                            )

                        st.session_state.ml_preprocessed_df = processed_df

                        st.session_state.ml_preprocessing_info = (
                            preprocessing_info
                        )

                        st.session_state.ml_preprocessing_signature = (
                            preprocessing_signature
                        )

                        st.success(
                            "Dataset preprocessing completed successfully."
                        )

                    except Exception as error:

                        st.error(
                            f"Preprocessing failed: {error}"
                        )

                if (
                    st.session_state.ml_preprocessed_df is not None
                    and st.session_state.ml_preprocessing_signature
                    == preprocessing_signature
                ):

                    processed_df = st.session_state.ml_preprocessed_df
                    info = st.session_state.ml_preprocessing_info

                    original_feature_count = len(
                        info.get("original_features", [])
                    )

                    processed_feature_count = len(
                        info.get("processed_features", [])
                    )

                    st.markdown("**Preprocessing Results**")

                    p1, p2, p3, p4 = st.columns(4)

                    with p1:
                        st.metric("Original Features", original_feature_count)

                    with p2:
                        st.metric("Prepared Features", processed_feature_count)

                    with p3:
                        st.metric("Encoding Method", info.get("encoding", encoding_method))

                    with p4:
                        st.metric("Scaling Method", scaling_method)

                    st.markdown("**ML-Ready Dataset Preview**")

                    st.dataframe(
                        processed_df.head(100),
                        use_container_width=True
                    )

                    target_mapping = info.get("target_mapping")

                    if target_mapping is not None:

                        st.markdown("**Target Label Mapping**")

                        mapping_df = pd.DataFrame(
                            list(target_mapping.items()),
                            columns=[
                                "Original Label",
                                "Encoded Value"
                            ]
                        )

                        st.dataframe(
                            mapping_df,
                            use_container_width=True,
                            hide_index=True
                        )

                    st.markdown("**Feature Preparation Details**")

                    st.write(
                        "Numerical columns:",
                        info.get("numeric_columns", [])
                    )

                    st.write(
                        "Categorical columns:",
                        info.get("categorical_columns", [])
                    )

                    st.caption(
                        f"Target: {info.get('target_column', preprocessing_target)} | "
                        f"Task: {info.get('task', preprocessing_task)} | "
                        f"Rows removed due to missing target: "
                        f"{info.get('removed_missing_target_rows', 0)}"
                    )

                    dataframe_download(
                        processed_df,
                        "preprocessed_dataset.csv",
                        "download_preprocessed_dataset"
                    )

                elif st.session_state.ml_preprocessed_df is not None:

                    st.warning(
                        "Your preprocessing settings have changed. "
                        "Click Preprocess Dataset again to create an updated result."
                    )

            # =================================================
            # 06 EXPLORATORY DATA ANALYSIS
            # =================================================

            st.divider()
            st.subheader("06 · Exploratory Data Analysis")

            st.write(
                "Explore data distributions and relationships between numerical features."
            )

            numeric_columns = active_df.select_dtypes(
                include=np.number
            ).columns.tolist()

            categorical_columns = active_df.select_dtypes(
                exclude=np.number
            ).columns.tolist()

            if numeric_columns:

                st.markdown("**Numerical Data Distribution**")

                selected_numeric = st.selectbox(
                    "Choose a numerical column",
                    numeric_columns,
                    key="eda_numeric_column"
                )

                fig = px.histogram(
                    active_df,
                    x=selected_numeric,
                    title=f"Distribution of {selected_numeric}",
                    template="plotly_dark",
                    marginal="box"
                )

                fig.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                if len(numeric_columns) >= 2:

                    st.markdown("**Feature Correlation Heatmap**")

                    corr = active_df[numeric_columns].corr()

                    fig_corr = px.imshow(
                        corr,
                        text_auto=True,
                        aspect="auto",
                        color_continuous_scale="Purples",
                        title="Correlation Between Numerical Features"
                    )

                    fig_corr.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_corr,
                        use_container_width=True
                    )

            if categorical_columns:

                st.markdown("**Categorical Data Distribution**")

                selected_category = st.selectbox(
                    "Choose a categorical column",
                    categorical_columns,
                    key="eda_category_column"
                )

                category_counts = (
                    active_df[selected_category]
                    .astype(str)
                    .value_counts()
                    .head(15)
                    .reset_index()
                )

                category_counts.columns = [
                    selected_category,
                    "Count"
                ]

                fig_cat = px.bar(
                    category_counts,
                    x=selected_category,
                    y="Count",
                    title=f"Distribution of {selected_category}",
                    template="plotly_dark"
                )

                fig_cat.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(
                    fig_cat,
                    use_container_width=True
                )

            if not numeric_columns and not categorical_columns:
                st.warning("No usable columns were found for EDA.")

            # =================================================
            # 07 AUTOML MODEL TRAINING
            # =================================================

            st.divider()
            st.subheader("07 · AutoML Model Training")

            st.write(
                "Choose the target column and task. AutoML will train "
                "and compare multiple algorithms to select the best model."
            )

            current_training_signature = None

            if len(active_df.columns) < 2:

                st.error(
                    "At least two columns are required for model training."
                )

            else:

                target_column = st.selectbox(
                    "Choose the target column",
                    active_df.columns.tolist(),
                    key="ml_target_column"
                )

                suggested_task = detect_task(
                    active_df[target_column].dropna()
                )

                selected_task = st.selectbox(
                    "Choose the machine learning task",
                    [
                        "Auto",
                        "Regression",
                        "Classification"
                    ],
                    key="ml_task"
                )

                st.caption(
                    f"Automatically detected task: {suggested_task}"
                )

                test_size = st.slider(
                    "Test data percentage",
                    min_value=10,
                    max_value=40,
                    value=20,
                    step=5,
                    key="ml_test_size"
                )

                st.markdown("**Model Training Preparation**")

                training_encoding = st.selectbox(
                    "Categorical encoding for training",
                    [
                        "One-Hot Encoding",
                        "Ordinal Encoding"
                    ],
                    key="training_encoding"
                )

                training_scaling = st.selectbox(
                    "Numerical scaling for training",
                    [
                        "StandardScaler",
                        "MinMaxScaler",
                        "No Scaling"
                    ],
                    key="training_scaling"
                )

                current_training_signature = (
                    signature,
                    sheet_name,
                    target_column,
                    selected_task,
                    test_size,
                    bool(st.session_state.ml_cleaned_df is not None),
                    training_encoding,
                    training_scaling
                )

                if st.button(
                    "🚀 Train and Compare Models",
                    key="start_training",
                    use_container_width=True
                ):

                    st.session_state.ml_training_result = None
                    st.session_state.ml_training_signature = None

                    try:

                        with st.spinner(
                            "Training and comparing machine learning models..."
                        ):

                            result = train_models(
                                active_df,
                                target_column,
                                selected_task,
                                test_size=test_size / 100,
                                encoding=training_encoding,
                                scaling=normalize_scaling(training_scaling)
                            )

                        st.session_state.ml_training_result = result

                        st.session_state.ml_training_signature = (
                            current_training_signature
                        )

                        st.session_state.ml_trained_count += 1

                        st.success(
                            "Model training completed successfully."
                        )

                    except Exception as error:

                        st.session_state.ml_training_result = None
                        st.session_state.ml_training_signature = None

                        st.error(
                            f"Model training failed: {error}"
                        )

            # =================================================
            # 08 MODEL PERFORMANCE
            # =================================================

            result = st.session_state.ml_training_result

            if (
                result is not None
                and current_training_signature is not None
                and st.session_state.ml_training_signature
                == current_training_signature
            ):

                st.divider()
                st.subheader("08 · Model Performance")

                st.markdown(f"""
                <div class="glass-card">
                    <div class="metric-label">BEST MODEL SELECTED</div>
                    <div class="metric-value">
                        {result['best_model_name']}
                    </div>
                    <div class="metric-note">
                        Task: {result['task']}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("**Algorithm Comparison**")

                st.write(
                    "Compare the performance of the trained algorithms below."
                )

                st.dataframe(
                    result["comparison"],
                    use_container_width=True,
                    hide_index=True
                )

                metrics = result["best_metrics"]

                if result["task"] == "Regression":

                    m1, m2, m3 = st.columns(3)

                    with m1:
                        st.metric(
                            "R² Score",
                            f"{metrics['r2_score']:.4f}"
                        )

                    with m2:
                        st.metric(
                            "Mean Absolute Error",
                            f"{metrics['mae']:.4f}"
                        )

                    with m3:
                        st.metric(
                            "Root Mean Squared Error",
                            f"{metrics['rmse']:.4f}"
                        )

                    prediction_df = pd.DataFrame({
                        "Actual Value": result["y_test"],
                        "Predicted Value": result["y_pred"]
                    })

                    fig_prediction = px.scatter(
                        prediction_df,
                        x="Actual Value",
                        y="Predicted Value",
                        title="Actual Values vs Predicted Values",
                        template="plotly_dark"
                    )

                    fig_prediction.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_prediction,
                        use_container_width=True
                    )

                    st.markdown("**Prediction Evaluation Results**")

                    st.dataframe(
                        prediction_df,
                        use_container_width=True
                    )

                else:

                    m1, m2, m3, m4 = st.columns(4)

                    with m1:
                        st.metric(
                            "Accuracy",
                            f"{metrics['accuracy']:.4f}"
                        )

                    with m2:
                        st.metric(
                            "Precision",
                            f"{metrics['precision']:.4f}"
                        )

                    with m3:
                        st.metric(
                            "Recall",
                            f"{metrics['recall']:.4f}"
                        )

                    with m4:
                        st.metric(
                            "F1 Score",
                            f"{metrics['f1_score']:.4f}"
                        )

                    encoder = result["label_encoder"]

                    labels = (
                        np.arange(len(encoder.classes_))
                        if encoder is not None
                        else None
                    )

                    cm = confusion_matrix(
                        result["y_test"],
                        result["y_pred"],
                        labels=labels
                    )

                    display_labels = (
                        encoder.classes_.tolist()
                        if encoder is not None
                        else None
                    )

                    fig_cm = px.imshow(
                        cm,
                        x=display_labels,
                        y=display_labels,
                        text_auto=True,
                        color_continuous_scale="Purples",
                        title="Confusion Matrix",
                        labels={
                            "x": "Predicted Label",
                            "y": "Actual Label"
                        }
                    )

                    fig_cm.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(
                        fig_cm,
                        use_container_width=True
                    )

                # =================================================
                # 09 EXPORT CENTER
                # =================================================

                st.divider()
                st.subheader("09 · Export Center")

                st.write(
                    "Download your best trained model, its prediction script, "
                    "model details or the complete project package."
                )

                try:

                    model_buffer = export_model(result)

                    prediction_code = get_prediction_code()

                    model_info = get_model_info(result)

                    model_info_json = safe_json(model_info)

                    valid_preprocessed_df = None

                    if (
                        st.session_state.ml_preprocessed_df is not None
                        and st.session_state.ml_preprocessing_signature
                        == preprocessing_signature
                    ):

                        valid_preprocessed_df = (
                            st.session_state.ml_preprocessed_df
                        )

                    valid_cleaned_df = st.session_state.ml_cleaned_df

                    zip_buffer = create_project_zip(
                        cleaned_df=valid_cleaned_df,
                        preprocessed_df=valid_preprocessed_df,
                        model_buffer=model_buffer,
                        model_info=model_info,
                        prediction_code=prediction_code
                    )

                    st.markdown("**Download Individual Files**")

                    export_col1, export_col2 = st.columns(2)

                    with export_col1:

                        st.download_button(
                            "⬇ Download Trained Model",
                            data=model_buffer.getvalue(),
                            file_name="trained_model.joblib",
                            mime="application/octet-stream",
                            key="download_trained_model",
                            use_container_width=True
                        )

                        st.download_button(
                            "⬇ Download Prediction Script",
                            data=prediction_code,
                            file_name="prediction.py",
                            mime="text/x-python",
                            key="download_prediction_code",
                            use_container_width=True
                        )

                    with export_col2:

                        st.download_button(
                            "⬇ Download Model Details",
                            data=model_info_json,
                            file_name="model_info.json",
                            mime="application/json",
                            key="download_model_info",
                            use_container_width=True
                        )

                        st.download_button(
                            "⬇ Download Complete ML Project",
                            data=zip_buffer.getvalue(),
                            file_name="Generated_ML_Project.zip",
                            mime="application/zip",
                            key="download_complete_project",
                            use_container_width=True
                        )

                    st.success(
                        "Your trained model and project package are ready to download."
                    )

                    with st.expander("View Model Details"):
                        st.json(model_info)

                    st.caption(
                        "The complete ZIP package contains the trained model, "
                        "prediction script, model details, README and requirements. "
                        "Cleaned and preprocessed datasets are included when available."
                    )

                except Exception as error:

                    st.error(
                        f"Model export failed: {error}"
                    )

            elif result is not None:

                st.warning(
                    "Your dataset or training settings have changed. "
                    "Train the models again to refresh the results."
                )

        except Exception as error:

            st.error(
                f"Dataset processing failed: {error}"
            )


# =====================================================
# 9. COMPUTER VISION ENGINE
# =====================================================

elif page == "Computer Vision":

    st.title("👁️ Computer Vision Engine")

    st.caption(
        "Load a computer vision model, upload images and perform "
        "batch predictions with annotated outputs."
    )

    st.divider()

    # =================================================
    # 01 MODEL CONFIGURATION
    # =================================================

    st.subheader("01 · Model Configuration")

    st.write(
        "Upload your trained or pretrained Ultralytics YOLO model."
    )

    cv_task_options = {
        "Object Detection": "object_detection",
        "Image Segmentation": "segmentation",
        "Object Tracking": "object_tracking"
    }

    model_col1, model_col2 = st.columns(2)

    with model_col1:

        selected_cv_task_label = st.selectbox(
            "Select Computer Vision Task",
            list(cv_task_options.keys()),
            key="cv_task_selector"
        )

    selected_cv_task = cv_task_options[selected_cv_task_label]

    with model_col2:

        st.selectbox(
            "Execution Device",
            ["CPU"],
            disabled=True,
            key="cv_device_selector"
        )

    uploaded_cv_model = st.file_uploader(
        "Upload YOLO Model (.pt)",
        type=["pt"],
        key="cv_model_uploader",
        help="Upload a compatible Ultralytics YOLO model."
    )

    if uploaded_cv_model is not None:

        st.info(
            f"Selected model: {uploaded_cv_model.name}"
        )

        if st.button(
            "Load Computer Vision Model",
            key="cv_load_model",
            use_container_width=True
        ):

            try:

                with st.spinner("Loading Computer Vision model..."):

                    model_path = save_uploaded_model(uploaded_cv_model)

                    pipeline = get_cv_pipeline()

                    load_result = pipeline.load_prediction_model(
                        model_path=model_path,
                        task=selected_cv_task
                    )

                    if (
                        isinstance(load_result, dict)
                        and load_result.get("success") is False
                    ):
                        raise RuntimeError(
                            load_result.get("error", "Model loading failed.")
                        )

                    st.session_state.cv_model_loaded = True
                    st.session_state.cv_model_name = uploaded_cv_model.name
                    st.session_state.cv_model_path = model_path
                    st.session_state.cv_model_task = selected_cv_task
                    st.session_state.cv_batch_result = None

                st.success(
                    f"Model loaded successfully: {uploaded_cv_model.name}"
                )

            except Exception as error:

                st.session_state.cv_model_loaded = False

                st.error(
                    f"Model loading failed: {error}"
                )

    if st.session_state.cv_model_loaded:

        st.success(
            f"Active Model: {st.session_state.cv_model_name}"
        )

        st.caption(
            f"Task: {st.session_state.cv_model_task} | Device: CPU"
        )

    else:

        st.warning(
            "No Computer Vision model is currently loaded. "
            "Upload a YOLO .pt model and click Load Computer Vision Model."
        )

    # =================================================
    # 02 BATCH IMAGE UPLOAD
    # =================================================

    st.divider()
    st.subheader("02 · Batch Image Upload")

    st.write(
        "Upload multiple images together. Supported image formats: "
        "JPG, JPEG, PNG, BMP, WEBP, TIF and TIFF."
    )

    uploaded_cv_images = st.file_uploader(
        "Choose images for prediction",
        type=[
            "jpg",
            "jpeg",
            "png",
            "bmp",
            "webp",
            "tif",
            "tiff"
        ],
        accept_multiple_files=True,
        key="cv_batch_image_uploader"
    )

    if uploaded_cv_images:

        st.success(
            f"{len(uploaded_cv_images)} image(s) selected."
        )

        with st.expander("Preview uploaded images"):

            preview_columns = st.columns(3)

            for index, uploaded_image in enumerate(uploaded_cv_images):

                with preview_columns[index % 3]:

                    st.image(
                        uploaded_image,
                        caption=uploaded_image.name,
                        use_container_width=True
                    )

    else:

        st.info(
            "Upload one or more images to prepare a batch prediction."
        )

    # =================================================
    # 03 PREDICTION SETTINGS
    # =================================================

    st.divider()
    st.subheader("03 · Prediction Settings")

    settings_col1, settings_col2 = st.columns(2)

    with settings_col1:

        cv_confidence = st.slider(
            "Detection Confidence Threshold",
            min_value=0.05,
            max_value=0.95,
            value=0.25,
            step=0.05,
            key="cv_confidence"
        )

        cv_image_size = st.select_slider(
            "Image Processing Size",
            options=[320, 416, 512, 640, 768, 960, 1024, 1280],
            value=640,
            key="cv_image_size"
        )

    with settings_col2:

        cv_batch_size = st.slider(
            "Logical Batch Size",
            min_value=1,
            max_value=64,
            value=16,
            step=1,
            key="cv_batch_size"
        )

        cv_min_confidence = st.slider(
            "Minimum Confidence for Result Flag",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key="cv_min_confidence"
        )

    st.caption(
        "The batch size controls progress grouping. Images are processed "
        "sequentially to keep CPU and memory usage manageable."
    )

    # =================================================
    # 04 RUN BATCH PREDICTION
    # =================================================

    st.divider()
    st.subheader("04 · Run Batch Prediction")

    prediction_disabled = (
        not st.session_state.cv_model_loaded
        or not uploaded_cv_images
    )

    if st.button(
        "🚀 Start Batch Prediction",
        key="cv_start_batch_prediction",
        use_container_width=True,
        disabled=prediction_disabled
    ):

        try:

            with st.spinner(
                "Running Computer Vision predictions..."
            ):

                pipeline = get_cv_pipeline()

                pipeline.set_batch_size(cv_batch_size)

                image_paths = save_uploaded_images(
                    uploaded_cv_images
                )

                batch_result = pipeline.predict_batch(
                    images=image_paths,
                    confidence=cv_confidence,
                    image_size=cv_image_size,
                    min_confidence=cv_min_confidence,
                    save_annotated=True
                )

                if not isinstance(batch_result, dict):
                    raise RuntimeError(
                        "The batch prediction pipeline returned an invalid result."
                    )

                if batch_result.get("success") is False:
                    raise RuntimeError(
                        batch_result.get("error", "Batch prediction failed.")
                    )

                st.session_state.cv_batch_result = batch_result

            st.success(
                "Batch prediction process completed."
            )

        except Exception as error:

            st.error(
                f"Batch prediction failed: {error}"
            )

    # =================================================
    # 05 PREDICTION RESULTS
    # =================================================

    if st.session_state.cv_batch_result is not None:

        show_cv_batch_results(
            st.session_state.cv_batch_result
        )

    # =================================================
    # 06 WORKSPACE INFORMATION
    # =================================================

    st.divider()
    st.subheader("05 · Computer Vision Workspace")

    st.markdown("""
    <div class="cv-panel">
        <div class="cv-panel-title">SUPPORTED WORKFLOW</div>
        <div class="cv-muted">
            1. Upload a compatible YOLO model.<br>
            2. Select the Computer Vision task.<br>
            3. Upload multiple images.<br>
            4. Configure prediction settings.<br>
            5. Run batch prediction.<br>
            6. Review annotated images and download reports.
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.caption(
        "Current interface supports Ultralytics YOLO image prediction. "
        "Classification checkpoint loading, video prediction and training "
        "will be integrated in their respective development stages."
    )


# =====================================================
# 10. DEEP LEARNING
# =====================================================

elif page == "Deep Learning":

    st.title("🧠 Deep Learning Engine")

    st.write(
        "Build and train neural networks."
    )

    st.info(
        "The Deep Learning Engine will be added in the next development stage."
    )


# =====================================================
# 11. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    UNIVERSAL AI STUDIO • INTELLIGENCE WITHOUT LIMITS
</div>
""", unsafe_allow_html=True)
