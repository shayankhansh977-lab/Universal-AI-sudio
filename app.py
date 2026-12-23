
import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
import plotly.express as px
import pandas as pd
import numpy as np
import hashlib
import json
import uuid
import zipfile
import shutil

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
from cv_engine.workflow_manager import CVWorkflowManager
from cv_engine.prediction_engine import CVPredictionEngine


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
    padding-top: 2rem;
    padding-bottom: 2rem;
}

.stApp p, .stApp li, .stApp label,
.stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stApp h5, .stApp h6 {
    font-family: 'Inter', sans-serif;
    overflow-wrap: anywhere;
}

.stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stApp h5, .stApp h6 {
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

.stApp strong, .stApp b {
    color: #FFFFFF !important;
}

.stApp [data-testid="stExpander"] summary,
.stApp [data-testid="stExpander"] summary p {
    color: #FFFFFF !important;
}

.stApp [data-testid="column"],
.stApp [data-testid="stHorizontalBlock"],
.stApp [data-testid="stVerticalBlock"] {
    min-width: 0 !important;
}

.stApp button, .stApp [role="button"] {
    white-space: normal !important;
    overflow-wrap: anywhere !important;
}

.stApp [data-testid="stAlert"] {
    background: rgba(40,65,110,.30) !important;
    border: 1px solid rgba(120,145,220,.35) !important;
    border-radius: 12px !important;
}

.stApp [data-testid="stAlert"] p,
.stApp [data-testid="stAlert"] span {
    color: #F0F4FF !important;
}

.stApp [data-testid="stMetricLabel"],
.stApp [data-testid="stMetricLabel"] p {
    color: #C5D0E5 !important;
}

.stApp [data-testid="stMetricValue"] {
    color: #FFFFFF !important;
}

.stApp input, .stApp textarea {
    color: #182033 !important;
    -webkit-text-fill-color: #182033 !important;
    background-color: #FFFFFF !important;
    border-radius: 8px !important;
}

.stApp [data-baseweb="select"] > div {
    color: #182033 !important;
    background-color: #FFFFFF !important;
}

.stApp [data-baseweb="select"] * {
    color: #182033 !important;
    -webkit-text-fill-color: #182033 !important;
}

[data-baseweb="popover"] *,
[data-baseweb="menu"] * {
    color: #182033 !important;
}

[data-baseweb="popover"] ul,
[data-baseweb="menu"] ul,
[data-baseweb="popover"] li,
[data-baseweb="menu"] li {
    background-color: #FFFFFF !important;
}

[data-baseweb="popover"] li:hover,
[data-baseweb="menu"] li:hover {
    background-color: #E9E5FF !important;
}

.stApp [data-testid="stFileUploader"] {
    width: 100%;
    color: #FFFFFF !important;
}

.stApp [data-testid="stFileUploaderDropzone"] {
    background: linear-gradient(135deg,#171F35,#202B48) !important;
    border: 2px dashed #8976E8 !important;
    border-radius: 16px !important;
    padding: 20px !important;
}

.stApp [data-testid="stFileUploaderDropzone"] p,
.stApp [data-testid="stFileUploaderDropzone"] span,
.stApp [data-testid="stFileUploaderDropzone"] small,
.stApp [data-testid="stFileUploaderDropzone"] div {
    color: #F0F3FF !important;
}

.stApp [data-testid="stFileUploaderDropzone"] button {
    background: linear-gradient(100deg,#7657E8,#477DEB) !important;
    border: 1px solid rgba(190,175,255,.35) !important;
    border-radius: 10px !important;
    color: #FFFFFF !important;
    font-weight: 700 !important;
}

.stApp [data-testid="stFileUploaderDropzone"] button * {
    color: #FFFFFF !important;
}

.stApp [data-testid="stDataFrame"] {
    border: 1px solid rgba(145,160,205,.18);
    border-radius: 10px;
    overflow: hidden;
}

.stButton > button {
    border-radius: 10px;
    border: 1px solid rgba(150,120,255,.35);
    background: linear-gradient(100deg,#7657E8,#477DEB);
    color: #FFFFFF !important;
    font-weight: 700;
    min-height: 42px;
}

.stButton > button:hover {
    border-color: #A995FF;
    box-shadow: 0 5px 20px rgba(120,90,240,.25);
}

.stDownloadButton > button {
    color: #FFFFFF !important;
    background: linear-gradient(100deg,#7657E8,#477DEB) !important;
}

.stDownloadButton > button * {
    color: #FFFFFF !important;
}

[data-testid="stSidebar"] {
    background: #0D1322;
    border-right: 1px solid rgba(150,160,200,.12);
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] label,
[data-testid="stSidebar"] small {
    color: #E8EDFF !important;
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

.hero {
    padding: 30px;
    border: 1px solid rgba(150,125,255,.25);
    border-radius: 22px;
    background:
        radial-gradient(circle at 85% 15%,rgba(60,190,220,.17),transparent 30%),
        linear-gradient(120deg,#1A1B38,#121C30);
    box-shadow: 0 15px 50px rgba(0,0,0,.18);
    margin-bottom: 20px;
}

.hero-tag {
    color: #BDAAFF;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 30px;
    font-weight: 800;
    margin-top: 10px;
}

.hero-desc {
    color: #C5CEE0;
    font-size: 13px;
    margin-top: 8px;
}

.section-title {
    font-size: 19px;
    font-weight: 700;
    color: #F3F4FF !important;
    margin: 18px 0 5px;
}

.section-desc {
    color: #C0CBE0 !important;
    font-size: 12px;
    margin-bottom: 12px;
}

.glass-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(145deg,rgba(27,36,60,.92),rgba(16,23,41,.92));
    border: 1px solid rgba(145,160,205,.15);
    border-radius: 17px;
    padding: 20px;
    min-height: 135px;
    box-shadow: 0 10px 30px rgba(0,0,0,.12);
    transition: transform .18s ease,border-color .2s ease;
}

.glass-card:hover {
    border-color: rgba(150,120,255,.65);
    transform: translateY(-2px);
}

.engine-card {
    min-height: 225px;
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
}

.engine-name {
    color: #F3F3FF !important;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 9px;
}

.engine-desc {
    color: #C5CEE0 !important;
    font-size: 12px;
    line-height: 1.7;
    min-height: 60px;
}

.engine-tag {
    display: inline-block;
    color: #D5C9FF !important;
    background: rgba(150,117,255,.13);
    padding: 7px 10px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 700;
    margin-top: 10px;
}

.status-dot {
    color: #43D9A0 !important;
}

.cv-panel {
    background: linear-gradient(145deg,#1B243C,#101729);
    border: 1px solid rgba(145,160,205,.18);
    border-radius: 16px;
    padding: 16px;
    margin: 6px 0;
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

.footer {
    text-align: center;
    font-size: 10px;
    color: #BFCBE0 !important;
    padding: 22px 0 5px;
    letter-spacing: 1px;
}

hr {
    border-color: rgba(145,160,205,.20);
}

@media (max-width:768px) {
    .block-container {
        padding-left:1rem;
        padding-right:1rem;
    }
    .hero {
        padding:22px;
    }
    .hero-title {
        font-size:24px;
    }
    .glass-card {
        min-height:auto;
    }
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. CURSOR EFFECTS
# =====================================================

components.html("""
<script>
(function () {
    try {
        const doc = window.parent.document;
        if (doc.getElementById("uas-effects-style")) return;
        const style = doc.createElement("style");
        style.id = "uas-effects-style";
        style.textContent = `
            .glass-card { transition: transform .18s ease; }
            .glass-card:hover { transform: translateY(-2px); }
        `;
        doc.head.appendChild(style);
    } catch (error) {
        console.warn("UI effects unavailable:", error);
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
    "cv_pipeline": None,
    "cv_model_loaded": False,
    "cv_model_name": None,
    "cv_model_task": "object_detection",
    "cv_model_path": None,
    "cv_batch_result": None,
    "cv_workflow_manager": None,
    "cv_raw_dataset_path": None,
    "cv_raw_dataset_name": None,
    "cv_dataset_result": None,
    "cv_dataset_signature": None,
    "cv_training_result": None,
    "cv_evaluation_result": None,
    "cv_export_result": None,
    "cv_package_result": None,
    "cv_prediction_engine": None,
    "cv_video_result": None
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
    st.download_button(
        "⬇ Download CSV",
        data=df.to_csv(index=False).encode("utf-8-sig"),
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
    return "None" if scaling == "No Scaling" else scaling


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


def safe_json(data):
    return json.dumps(data, indent=4, default=str)


def get_prediction_code():
    return generate_prediction_code()


def get_cv_pipeline():
    if st.session_state.cv_pipeline is None:
        st.session_state.cv_pipeline = CVBatchPipeline(
            work_dir="outputs/cv_pipeline",
            device="cpu",
            image_size=(640, 640),
            batch_size=16
        )
    return st.session_state.cv_pipeline


def get_cv_workflow_manager():
    if st.session_state.cv_workflow_manager is None:
        st.session_state.cv_workflow_manager = CVWorkflowManager(
            work_dir="outputs/cv_workflow",
            device="cpu"
        )
    return st.session_state.cv_workflow_manager


def clear_cv_ui_results():
    st.session_state.cv_dataset_result = None
    st.session_state.cv_dataset_signature = None
    st.session_state.cv_training_result = None
    st.session_state.cv_evaluation_result = None
    st.session_state.cv_export_result = None
    st.session_state.cv_package_result = None
    st.session_state.cv_batch_result = None
    st.session_state.cv_video_result = None


def clear_cv_prediction_model():
    st.session_state.cv_model_loaded = False
    st.session_state.cv_model_name = None
    st.session_state.cv_model_path = None
    st.session_state.cv_prediction_engine = None
    st.session_state.cv_batch_result = None
    st.session_state.cv_video_result = None
    st.session_state.cv_pipeline = None


def save_uploaded_model(uploaded_model):
    model_dir = Path("outputs/cv_uploaded_models")
    model_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{uuid.uuid4().hex}_{Path(uploaded_model.name).name}"
    model_path = model_dir / filename
    model_path.write_bytes(uploaded_model.getvalue())

    return str(model_path.resolve())


def save_uploaded_images(uploaded_images):
    upload_dir = Path("outputs/cv_streamlit_uploads") / uuid.uuid4().hex
    upload_dir.mkdir(parents=True, exist_ok=True)

    paths = []

    for uploaded in uploaded_images:
        filename = Path(uploaded.name).name
        destination = upload_dir / filename

        if destination.exists():
            destination = upload_dir / f"{uuid.uuid4().hex}_{filename}"

        destination.write_bytes(uploaded.getvalue())
        paths.append(str(destination.resolve()))

    return paths


def extract_raw_dataset_zip(zip_path, destination):
    zip_path = Path(zip_path).resolve()
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)

    max_files = 100000
    max_size = 10 * 1024 * 1024 * 1024
    total_size = 0
    extracted = 0

    with zipfile.ZipFile(zip_path, "r") as archive:
        members = archive.infolist()

        if len(members) > max_files:
            raise ValueError("ZIP contains too many files.")

        for member in members:
            if member.is_dir():
                continue

            mode = (member.external_attr >> 16) & 0o170000

            if mode == 0o120000:
                raise ValueError("Symbolic links are not allowed in dataset ZIPs.")

            target = (destination / member.filename).resolve()

            if not target.is_relative_to(destination):
                raise ValueError("Unsafe ZIP path detected.")

            total_size += member.file_size

            if total_size > max_size:
                raise ValueError("ZIP exceeds the 10 GB extraction limit.")

            target.parent.mkdir(parents=True, exist_ok=True)

            with archive.open(member, "r") as source:
                with target.open("wb") as output:
                    shutil.copyfileobj(source, output)

            extracted += 1

    if extracted == 0:
        raise ValueError("ZIP does not contain any files.")

    return extracted


def save_raw_dataset_uploads(uploaded_files):
    if not uploaded_files:
        raise ValueError("Upload images or one ZIP dataset.")

    upload_dir = Path("outputs/cv_raw_uploads") / uuid.uuid4().hex
    upload_dir.mkdir(parents=True, exist_ok=True)

    zip_files = [
        item for item in uploaded_files
        if Path(item.name).suffix.lower() == ".zip"
    ]

    if zip_files:
        if len(uploaded_files) != 1:
            raise ValueError("Upload one ZIP file separately from images.")

        zip_path = upload_dir / Path(zip_files[0].name).name
        zip_path.write_bytes(zip_files[0].getvalue())

        extracted_dir = upload_dir / "extracted_dataset"
        count = extract_raw_dataset_zip(zip_path, extracted_dir)

        return str(extracted_dir.resolve()), f"{zip_files[0].name} ({count} files extracted)"

    supported = {
        ".jpg", ".jpeg", ".png", ".bmp",
        ".webp", ".tif", ".tiff"
    }

    count = 0

    for uploaded in uploaded_files:
        filename = Path(uploaded.name).name

        if Path(filename).suffix.lower() not in supported:
            continue

        destination = upload_dir / filename

        if destination.exists():
            destination = upload_dir / f"{uuid.uuid4().hex}_{filename}"

        destination.write_bytes(uploaded.getvalue())
        count += 1

    if count == 0:
        raise ValueError("No supported image files were uploaded.")

    return str(upload_dir.resolve()), f"{count} images"


def find_result_path(result, keys):
    if not isinstance(result, dict):
        return None

    for key in keys:
        value = result.get(key)

        if isinstance(value, (str, Path)):
            path = Path(value)

            if path.exists() and path.is_file():
                return path

    nested = result.get("result")

    if isinstance(nested, dict):
        return find_result_path(nested, keys)

    return None


def find_file_recursively(directory, filename):
    directory = Path(directory)

    if not directory.exists() or not directory.is_dir():
        return None

    matches = list(directory.rglob(filename))
    return matches[0] if matches else None


def find_model_recursively(directory):
    directory = Path(directory)

    if not directory.exists() or not directory.is_dir():
        return None

    preferred = [
        "best.pt",
        "last.pt",
        "model.pt"
    ]

    for filename in preferred:
        match = find_file_recursively(directory, filename)

        if match:
            return match

    matches = list(directory.rglob("*.pt"))
    return matches[0] if matches else None


def get_report_path(reports, report_type):
    if not isinstance(reports, dict):
        return None

    value = reports.get(report_type)

    if isinstance(value, dict):
        value = value.get("path") or value.get("file")

    if not value:
        return None

    path = Path(str(value))

    return path if path.exists() and path.is_file() else None


def show_cv_batch_results(result):
    if not isinstance(result, dict):
        st.warning("No valid prediction result is available.")
        return

    summary = result.get("summary", {})

    if not isinstance(summary, dict):
        summary = {}

    st.divider()
    st.subheader("Prediction Summary")

    columns = st.columns(4)

    metrics = [
        ("Total Images", summary.get("total_images", 0)),
        ("Processed", summary.get("processed", 0)),
        ("Failed", summary.get("failed", 0)),
        ("Low Confidence", summary.get("low_confidence", 0))
    ]

    for col, (label, value) in zip(columns, metrics):
        with col:
            st.metric(label, value)

    st.caption(
        f"Logical batch size: {summary.get('batch_size', 0)} | "
        f"Batches processed: {summary.get('batches_processed', 0)}"
    )

    results = result.get("results", [])

    if not results:
        st.info("No individual prediction results were returned.")
        return

    rows = []

    for item in results:
        rows.append({
            "Image": item.get("filename", ""),
            "Status": item.get("status", ""),
            "Success": item.get("success", False),
            "Predicted Class": item.get("predicted_class", ""),
            "Confidence": item.get("confidence"),
            "Detections": item.get("detections_count", 0),
            "Error": item.get("error", "")
        })

    st.subheader("Image Prediction Results")

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True
    )

    with st.expander("View annotated images"):
        annotated = [
            item for item in results
            if item.get("annotated_image_path")
        ]

        if not annotated:
            st.info("No annotated images were generated.")
        else:
            for item in annotated:
                image_path = Path(item["annotated_image_path"])

                if image_path.exists():
                    st.markdown(f"**{item.get('filename', 'Image')}**")
                    st.image(str(image_path), use_container_width=True)

    reports = result.get("reports", {})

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


# =====================================================
# 6. SIDEBAR
# =====================================================

with st.sidebar:
    brand_image = (
        Path(__file__).parent
        / "assets"
        / "universal_ai_studio_banner.png"
    )

    if brand_image.exists():
        st.image(str(brand_image), use_container_width=True)
    else:
        st.markdown(
            '<div class="brand">✦ UNIVERSAL AI</div>'
            '<div class="brand-sub">INTELLIGENCE STUDIO</div>',
            unsafe_allow_html=True
        )

    st.divider()
    st.caption("WORKSPACE")

    page = st.radio(
        "Navigation",
        ["Dashboard", "Machine Learning", "Computer Vision", "Deep Learning"],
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
        <div class="hero-tag">✦ YOUR AI DEVELOPMENT WORKSPACE</div>
        <div class="hero-title">Universal AI Studio</div>
        <div class="hero-desc">
            Build, train, evaluate and deploy intelligent machine learning
            and computer vision models from one workspace.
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
        ("TRAINED MODELS", str(st.session_state.ml_trained_count).zfill(2), "ML models trained in this session"),
        ("DATASETS", str(st.session_state.ml_dataset_count).zfill(2), "ML datasets uploaded in this session"),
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
            "Automatically annotate image datasets, train YOLO models, evaluate and export them.",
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
            Machine Learning training and Computer Vision dataset preparation,
            training, evaluation, export and prediction workflows are available.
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
    st.subheader("01 · Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose your dataset",
        type=["csv", "xlsx", "xls"],
        key="ml_dataset_uploader"
    )

    if uploaded_file is None:
        st.info("Upload a CSV or Excel dataset to get started.")

    else:
        try:
            signature = get_file_signature(uploaded_file)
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

            st.divider()
            st.subheader("02 · Dataset Preview")

            st.caption(
                f"File: {uploaded_file.name} | "
                f"{original_df.shape[0]} rows × {original_df.shape[1]} columns"
            )

            st.dataframe(
                original_df.head(100),
                use_container_width=True
            )

            with st.expander("View all dataset rows"):
                st.dataframe(original_df, use_container_width=True)

            st.divider()
            st.subheader("03 · Dataset Analysis")

            analysis = analyze_dataset(original_df)
            total_cells = original_df.shape[0] * original_df.shape[1]

            missing_percentage = (
                analysis["missing_values"] / total_cells * 100
                if total_cells else 0
            )

            columns = st.columns(4)

            analysis_metrics = [
                ("Total Rows", analysis["rows"]),
                ("Total Columns", analysis["columns"]),
                ("Missing Values", analysis["missing_values"]),
                ("Duplicate Rows", analysis["duplicates"])
            ]

            for col, (label, value) in zip(columns, analysis_metrics):
                with col:
                    st.metric(label, value)

            c1, c2 = st.columns(2)

            with c1:
                st.metric("Missing Data", f"{missing_percentage:.2f}%")

            with c2:
                st.metric("Memory Used", f"{analysis['memory_usage']:.2f} MB")

            column_info = pd.DataFrame({
                "Column Name": original_df.columns,
                "Data Type": original_df.dtypes.astype(str).values,
                "Missing Values": original_df.isnull().sum().values,
                "Unique Values": original_df.nunique().values
            })

            st.dataframe(column_info, use_container_width=True)

            st.divider()
            st.subheader("04 · Data Cleaning")

            if st.button("✨ Clean Dataset", key="clean_dataset_button"):
                with st.spinner("Cleaning your dataset..."):
                    cleaned_df, report = clean_dataset(original_df)

                st.session_state.ml_cleaned_df = cleaned_df
                st.session_state.ml_clean_report = report
                st.session_state.ml_training_result = None
                st.session_state.ml_training_signature = None
                st.session_state.ml_preprocessed_df = None
                st.session_state.ml_preprocessing_info = None
                st.session_state.ml_preprocessing_signature = None

                st.success("Dataset cleaning completed.")

            if st.session_state.ml_cleaned_df is not None:
                cleaned_df = st.session_state.ml_cleaned_df
                report = st.session_state.ml_clean_report

                columns = st.columns(4)

                report_metrics = [
                    ("Rows Before", report["original_rows"]),
                    ("Rows After", report["final_rows"]),
                    ("Duplicates Removed", report["duplicates_removed"]),
                    ("Empty Rows Removed", report["empty_rows_removed"])
                ]

                for col, (label, value) in zip(columns, report_metrics):
                    with col:
                        st.metric(label, value)

                st.write("Empty columns removed:", report["empty_columns_removed"])
                st.dataframe(cleaned_df.head(100), use_container_width=True)

                dataframe_download(
                    cleaned_df,
                    "cleaned_dataset.csv",
                    "download_cleaned_dataset"
                )

                active_df = cleaned_df

            else:
                active_df = original_df
                st.info("Original dataset is in use. Clean it to create a cleaned copy.")

            st.divider()
            st.subheader("05 · Data Preprocessing")

            st.info(
                "Preprocessing creates a separate ML-ready dataset. "
                "The original and cleaned datasets remain unchanged."
            )

            preprocessing_signature = None

            if len(active_df.columns) < 2:
                st.warning("At least two columns are required.")

            else:
                preprocessing_target = st.selectbox(
                    "Target column",
                    active_df.columns.tolist(),
                    key="preprocessing_target"
                )

                preprocessing_task = st.selectbox(
                    "Target type",
                    ["Auto", "Classification", "Regression"],
                    key="preprocessing_task"
                )

                encoding_method = st.selectbox(
                    "Categorical encoding",
                    ["One-Hot Encoding", "Ordinal Encoding"],
                    key="preprocessing_encoding"
                )

                scaling_method = st.selectbox(
                    "Numerical scaling",
                    ["StandardScaler", "MinMaxScaler", "No Scaling"],
                    key="preprocessing_scaling"
                )

                detected_task = (
                    detect_task(active_df[preprocessing_target].dropna())
                    if active_df[preprocessing_target].notna().any()
                    else "Unknown"
                )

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
                    key="preprocess_dataset_button"
                ):
                    try:
                        with st.spinner("Preparing your dataset..."):
                            processed_df, preprocessing_info = preprocess_dataset(
                                active_df,
                                target_column=preprocessing_target,
                                task=preprocessing_task,
                                encoding=encoding_method,
                                scaling=normalize_scaling(scaling_method)
                            )

                        st.session_state.ml_preprocessed_df = processed_df
                        st.session_state.ml_preprocessing_info = preprocessing_info
                        st.session_state.ml_preprocessing_signature = preprocessing_signature

                        st.success("Preprocessing completed.")

                    except Exception as error:
                        st.error(f"Preprocessing failed: {error}")

                if (
                    st.session_state.ml_preprocessed_df is not None
                    and st.session_state.ml_preprocessing_signature == preprocessing_signature
                ):
                    processed_df = st.session_state.ml_preprocessed_df
                    info = st.session_state.ml_preprocessing_info

                    columns = st.columns(4)

                    details = [
                        ("Original Features", len(info.get("original_features", []))),
                        ("Prepared Features", len(info.get("processed_features", []))),
                        ("Encoding", info.get("encoding", encoding_method)),
                        ("Scaling", scaling_method)
                    ]

                    for col, (label, value) in zip(columns, details):
                        with col:
                            st.metric(label, value)

                    st.dataframe(processed_df.head(100), use_container_width=True)

                    target_mapping = info.get("target_mapping")

                    if target_mapping is not None:
                        mapping_df = pd.DataFrame(
                            list(target_mapping.items()),
                            columns=["Original Label", "Encoded Value"]
                        )

                        st.dataframe(
                            mapping_df,
                            use_container_width=True,
                            hide_index=True
                        )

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
                    st.warning("Preprocessing settings changed. Run preprocessing again.")

            st.divider()
            st.subheader("06 · Exploratory Data Analysis")

            numeric_columns = active_df.select_dtypes(
                include=np.number
            ).columns.tolist()

            categorical_columns = active_df.select_dtypes(
                exclude=np.number
            ).columns.tolist()

            if numeric_columns:
                selected_numeric = st.selectbox(
                    "Numerical column",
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

                st.plotly_chart(fig, use_container_width=True)

                if len(numeric_columns) >= 2:
                    corr = active_df[numeric_columns].corr()

                    fig_corr = px.imshow(
                        corr,
                        text_auto=True,
                        aspect="auto",
                        color_continuous_scale="Purples",
                        title="Feature Correlation Heatmap"
                    )

                    fig_corr.update_layout(
                        paper_bgcolor="rgba(0,0,0,0)",
                        plot_bgcolor="rgba(0,0,0,0)"
                    )

                    st.plotly_chart(fig_corr, use_container_width=True)

            if categorical_columns:
                selected_category = st.selectbox(
                    "Categorical column",
                    categorical_columns,
                    key="eda_category_column"
                )

                counts = (
                    active_df[selected_category]
                    .astype(str)
                    .value_counts()
                    .head(15)
                    .reset_index()
                )

                counts.columns = [selected_category, "Count"]

                fig_cat = px.bar(
                    counts,
                    x=selected_category,
                    y="Count",
                    title=f"Distribution of {selected_category}",
                    template="plotly_dark"
                )

                fig_cat.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)"
                )

                st.plotly_chart(fig_cat, use_container_width=True)

            st.divider()
            st.subheader("07 · AutoML Model Training")

            current_training_signature = None

            if len(active_df.columns) < 2:
                st.error("At least two columns are required for training.")

            else:
                target_column = st.selectbox(
                    "Target column",
                    active_df.columns.tolist(),
                    key="ml_target_column"
                )

                suggested_task = detect_task(active_df[target_column].dropna())

                selected_task = st.selectbox(
                    "Machine learning task",
                    ["Auto", "Regression", "Classification"],
                    key="ml_task"
                )

                st.caption(f"Automatically detected task: {suggested_task}")

                test_size = st.slider(
                    "Test data percentage",
                    10, 40, 20, 5,
                    key="ml_test_size"
                )

                training_encoding = st.selectbox(
                    "Categorical encoding for training",
                    ["One-Hot Encoding", "Ordinal Encoding"],
                    key="training_encoding"
                )

                training_scaling = st.selectbox(
                    "Numerical scaling for training",
                    ["StandardScaler", "MinMaxScaler", "No Scaling"],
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
                        with st.spinner("Training and comparing ML models..."):
                            result = train_models(
                                active_df,
                                target_column,
                                selected_task,
                                test_size=test_size / 100,
                                encoding=training_encoding,
                                scaling=normalize_scaling(training_scaling)
                            )

                        st.session_state.ml_training_result = result
                        st.session_state.ml_training_signature = current_training_signature
                        st.session_state.ml_trained_count += 1

                        st.success("Model training completed.")

                    except Exception as error:
                        st.session_state.ml_training_result = None
                        st.session_state.ml_training_signature = None
                        st.error(f"Model training failed: {error}")

            result = st.session_state.ml_training_result

            if (
                result is not None
                and current_training_signature is not None
                and st.session_state.ml_training_signature == current_training_signature
            ):
                st.divider()
                st.subheader("08 · Model Performance")

                st.markdown(f"""
                <div class="glass-card">
                    <div class="metric-label">BEST MODEL SELECTED</div>
                    <div class="metric-value">{result['best_model_name']}</div>
                    <div class="metric-note">Task: {result['task']}</div>
                </div>
                """, unsafe_allow_html=True)

                st.dataframe(
                    result["comparison"],
                    use_container_width=True,
                    hide_index=True
                )

                metrics = result["best_metrics"]

                if result["task"] == "Regression":
                    columns = st.columns(3)

                    regression_metrics = [
                        ("R² Score", metrics["r2_score"]),
                        ("MAE", metrics["mae"]),
                        ("RMSE", metrics["rmse"])
                    ]

                    for col, (label, value) in zip(columns, regression_metrics):
                        with col:
                            st.metric(label, f"{value:.4f}")

                    prediction_df = pd.DataFrame({
                        "Actual Value": result["y_test"],
                        "Predicted Value": result["y_pred"]
                    })

                    fig = px.scatter(
                        prediction_df,
                        x="Actual Value",
                        y="Predicted Value",
                        title="Actual vs Predicted Values",
                        template="plotly_dark"
                    )

                    st.plotly_chart(fig, use_container_width=True)
                    st.dataframe(prediction_df, use_container_width=True)

                else:
                    columns = st.columns(4)

                    classification_metrics = [
                        ("Accuracy", metrics["accuracy"]),
                        ("Precision", metrics["precision"]),
                        ("Recall", metrics["recall"]),
                        ("F1 Score", metrics["f1_score"])
                    ]

                    for col, (label, value) in zip(columns, classification_metrics):
                        with col:
                            st.metric(label, f"{value:.4f}")

                    encoder = result["label_encoder"]

                    labels = (
                        np.arange(len(encoder.classes_))
                        if encoder is not None else None
                    )

                    cm = confusion_matrix(
                        result["y_test"],
                        result["y_pred"],
                        labels=labels
                    )

                    display_labels = (
                        encoder.classes_.tolist()
                        if encoder is not None else None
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

                    st.plotly_chart(fig_cm, use_container_width=True)

                st.divider()
                st.subheader("09 · Export Center")

                try:
                    model_buffer = export_model(result)
                    prediction_code = get_prediction_code()
                    model_info = get_model_info(result)
                    model_info_json = safe_json(model_info)

                    valid_preprocessed_df = None

                    if (
                        st.session_state.ml_preprocessed_df is not None
                        and st.session_state.ml_preprocessing_signature == preprocessing_signature
                    ):
                        valid_preprocessed_df = st.session_state.ml_preprocessed_df

                    zip_buffer = create_project_zip(
                        cleaned_df=st.session_state.ml_cleaned_df,
                        preprocessed_df=valid_preprocessed_df,
                        model_buffer=model_buffer,
                        model_info=model_info,
                        prediction_code=prediction_code
                    )

                    col1, col2 = st.columns(2)

                    with col1:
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

                    with col2:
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

                    with st.expander("View Model Details"):
                        st.json(model_info)

                except Exception as error:
                    st.error(f"Model export failed: {error}")

            elif result is not None:
                st.warning("Dataset or training settings changed. Train again.")

        except Exception as error:
            st.error(f"Dataset processing failed: {error}")


# =====================================================
# 9. COMPUTER VISION ENGINE
# =====================================================

elif page == "Computer Vision":
    st.title("👁️ Computer Vision Engine")

    st.caption(
        "Raw dataset annotation, YOLO training, evaluation, model export, "
        "portable packaging and image/video prediction."
    )

    manager = get_cv_workflow_manager()

    # -------------------------------------------------
    # 01 RAW DATASET UPLOAD
    # -------------------------------------------------

    st.subheader("01 · Raw Dataset Upload")

    st.write(
        "Upload multiple raw images or one ZIP containing your image dataset."
    )

    raw_uploads = st.file_uploader(
        "Upload raw images or ZIP dataset",
        type=[
            "jpg", "jpeg", "png", "bmp",
            "webp", "tif", "tiff", "zip"
        ],
        accept_multiple_files=True,
        key="cv_raw_dataset_uploader"
    )

    if raw_uploads:
        st.caption(f"{len(raw_uploads)} file(s) selected.")

        if st.button(
            "Save Raw Dataset",
            key="cv_save_raw_dataset",
            use_container_width=True
        ):
            try:
                with st.spinner("Saving raw dataset..."):
                    raw_path, raw_name = save_raw_dataset_uploads(raw_uploads)

                    # Reset old workflow so previous data cannot be trained accidentally.
                    manager.reset_workflow(delete_outputs=True)

                    st.session_state.cv_workflow_manager = manager
                    clear_cv_ui_results()
                    clear_cv_prediction_model()

                    st.session_state.cv_raw_dataset_path = raw_path
                    st.session_state.cv_raw_dataset_name = raw_name

                st.success(f"Raw dataset saved: {raw_name}")
                st.rerun()

            except Exception as error:
                st.error(f"Dataset upload failed: {error}")

    if st.session_state.cv_raw_dataset_path:
        raw_path = Path(st.session_state.cv_raw_dataset_path)

        if raw_path.exists():
            st.success(
                f"Active dataset: {st.session_state.cv_raw_dataset_name}"
            )
            st.caption(str(raw_path))
        else:
            st.error("The saved raw dataset directory no longer exists.")
            st.session_state.cv_raw_dataset_path = None
            st.session_state.cv_raw_dataset_name = None

    # -------------------------------------------------
    # 02 AUTOMATIC ANNOTATION
    # -------------------------------------------------

    st.divider()
    st.subheader("02 · Automatic Annotation")

    st.write(
        "Generate YOLO bounding-box labels using the pretrained YOLO model."
    )

    st.info(
        "The default pretrained YOLO model recognizes supported COCO classes. "
        "It cannot automatically invent labels for completely new custom classes. "
        "Generated annotations should be reviewed before important applications."
    )

    annotation_col1, annotation_col2 = st.columns(2)

    with annotation_col1:
        annotation_confidence = st.slider(
            "Annotation Confidence",
            0.05, 0.95, 0.25, 0.05,
            key="cv_annotation_confidence"
        )

        validation_ratio = st.slider(
            "Validation Split",
            0.10, 0.40, 0.20, 0.05,
            key="cv_validation_ratio"
        )

    with annotation_col2:
        test_ratio = st.slider(
            "Test Split",
            0.05, 0.30, 0.10, 0.05,
            key="cv_test_ratio"
        )

        project_name = st.text_input(
            "Dataset Name",
            value="custom_cv_dataset",
            key="cv_dataset_project_name"
        )

    if validation_ratio + test_ratio >= 1:
        st.error("Validation and test splits must add up to less than 100%.")

    current_dataset_signature = (
        st.session_state.cv_raw_dataset_path,
        annotation_confidence,
        validation_ratio,
        test_ratio,
        project_name.strip()
    )

    prepared_signature_matches = (
        st.session_state.cv_dataset_signature == current_dataset_signature
    )

    prepare_disabled = (
        not st.session_state.cv_raw_dataset_path
        or validation_ratio + test_ratio >= 1
        or not project_name.strip()
    )

    if st.button(
        "✨ Generate Annotations and Prepare Dataset",
        key="cv_prepare_dataset",
        disabled=prepare_disabled,
        use_container_width=True
    ):
        try:
            with st.spinner(
                "Annotating images and preparing the YOLO dataset. "
                "CPU processing may take time..."
            ):
                dataset_result = manager.prepare_dataset(
                    raw_dataset_path=st.session_state.cv_raw_dataset_path,
                    confidence=annotation_confidence,
                    val_ratio=validation_ratio,
                    test_ratio=test_ratio,
                    project_name=project_name.strip()
                )

            if isinstance(dataset_result, dict) and dataset_result.get("success") is False:
                raise RuntimeError(
                    dataset_result.get("error", "Dataset preparation failed.")
                )

            st.session_state.cv_dataset_result = dataset_result
            st.session_state.cv_dataset_signature = current_dataset_signature
            st.session_state.cv_training_result = None
            st.session_state.cv_evaluation_result = None
            st.session_state.cv_export_result = None
            st.session_state.cv_package_result = None

            st.success("Automatic annotation and dataset preparation completed.")
            st.rerun()

        except Exception as error:
            st.error(f"Dataset preparation failed: {error}")

    if st.session_state.cv_dataset_result:
        dataset_result = st.session_state.cv_dataset_result

        if prepared_signature_matches:
            st.success("Prepared dataset matches the current annotation settings.")
        else:
            st.warning(
                "Annotation settings have changed. Generate the dataset again "
                "before training."
            )

        st.json(dataset_result)

        yaml_path = dataset_result.get("data_yaml")

        if yaml_path and Path(yaml_path).exists():
            st.success("YOLO dataset configuration is ready.")
            st.code(str(yaml_path))

        report_path = dataset_result.get("report_path")

        if report_path and Path(report_path).exists():
            report_file = Path(report_path)

            st.download_button(
                "⬇ Download Dataset Report",
                data=report_file.read_bytes(),
                file_name="cv_dataset_report.json",
                mime="application/json",
                key="cv_download_dataset_report"
            )

    # -------------------------------------------------
    # 03 MODEL TRAINING
    # -------------------------------------------------

    st.divider()
    st.subheader("03 · Custom YOLO Model Training")

    training_col1, training_col2 = st.columns(2)

    with training_col1:
        training_model = st.selectbox(
            "Base YOLO Model",
            ["yolo11n.pt", "yolo11s.pt"],
            key="cv_training_model"
        )

        training_epochs = st.number_input(
            "Training Epochs",
            min_value=1,
            max_value=300,
            value=5,
            step=1,
            key="cv_training_epochs"
        )

    with training_col2:
        training_image_size = st.selectbox(
            "Training Image Size",
            [160, 224, 320, 416, 512, 640],
            index=2,
            key="cv_training_image_size"
        )

        training_batch_size = st.selectbox(
            "Training Batch Size",
            [1, 2, 4, 8],
            index=0,
            key="cv_training_batch_size"
        )

    st.caption(
        "CPU training can take considerable time. Start with a small image size "
        "and batch size on a low-memory computer."
    )

    workflow_status = manager.get_status()

    current_yaml = workflow_status.get("data_yaml")
    dataset_ready = (
        prepared_signature_matches
        and bool(current_yaml)
        and Path(current_yaml).exists()
    )

    if not dataset_ready and st.session_state.cv_dataset_result:
        st.warning(
            "The current dataset is not ready for training. "
            "Regenerate annotations using the current settings."
        )

    if st.button(
        "🚀 Start YOLO Training",
        key="cv_start_training",
        disabled=not dataset_ready,
        use_container_width=True
    ):
        try:
            with st.spinner("Training YOLO model on CPU..."):
                training_result = manager.train_model(
                    model_name=training_model,
                    epochs=int(training_epochs),
                    batch_size=int(training_batch_size),
                    image_size=int(training_image_size),
                    workers=0
                )

            if isinstance(training_result, dict) and training_result.get("success") is False:
                raise RuntimeError(
                    training_result.get("error", "Training failed.")
                )

            st.session_state.cv_training_result = training_result
            st.session_state.cv_evaluation_result = None
            st.session_state.cv_export_result = None
            st.session_state.cv_package_result = None

            st.success("YOLO training completed.")
            st.rerun()

        except Exception as error:
            st.error(f"Training failed: {error}")

    if st.session_state.cv_training_result:
        training_result = st.session_state.cv_training_result

        best_model = find_result_path(
            training_result,
            ["best_model_path", "best.pt", "model_path"]
        )

        if best_model is None:
            best_model_value = training_result.get("best_model_path")

            if best_model_value:
                candidate = Path(best_model_value)

                if candidate.exists() and candidate.is_file():
                    best_model = candidate

        if best_model:
            st.success("Best trained model is available.")
            st.code(str(best_model))

            st.download_button(
                "⬇ Download Best Trained Model",
                data=best_model.read_bytes(),
                file_name="best_model.pt",
                mime="application/octet-stream",
                key="cv_download_best_model"
            )

        st.json(training_result)

    # -------------------------------------------------
    # 04 MODEL EVALUATION
    # -------------------------------------------------

    st.divider()
    st.subheader("04 · Model Evaluation")

    evaluation_image_size = st.selectbox(
        "Evaluation Image Size",
        [160, 224, 320, 416, 512, 640],
        index=2,
        key="cv_evaluation_image_size"
    )

    workflow_status = manager.get_status()
    best_model_status = workflow_status.get("best_model_path")

    model_ready = (
        bool(best_model_status)
        and Path(best_model_status).exists()
    )

    if st.button(
        "📊 Evaluate Trained Model",
        key="cv_evaluate_model",
        disabled=not model_ready,
        use_container_width=True
    ):
        try:
            with st.spinner("Evaluating trained model..."):
                evaluation_result = manager.evaluate_model(
                    image_size=int(evaluation_image_size),
                    batch_size=1,
                    workers=0
                )

            if isinstance(evaluation_result, dict) and evaluation_result.get("success") is False:
                raise RuntimeError(
                    evaluation_result.get("error", "Evaluation failed.")
                )

            st.session_state.cv_evaluation_result = evaluation_result

            st.success("Model evaluation completed.")
            st.rerun()

        except Exception as error:
            st.error(f"Evaluation failed: {error}")

    if st.session_state.cv_evaluation_result:
        evaluation_result = st.session_state.cv_evaluation_result

        st.json(evaluation_result)

        metrics = evaluation_result.get("metrics", {})

        if isinstance(metrics, dict) and metrics:
            numeric_metrics = {
                key: value
                for key, value in metrics.items()
                if isinstance(value, (int, float))
            }

            if numeric_metrics:
                columns = st.columns(min(4, len(numeric_metrics)))

                for index, (name, value) in enumerate(numeric_metrics.items()):
                    with columns[index % len(columns)]:
                        st.metric(
                            name.replace("_", " ").upper(),
                            f"{value:.4f}"
                        )

    # -------------------------------------------------
    # 05 MODEL EXPORT AND PACKAGE
    # -------------------------------------------------

    st.divider()
    st.subheader("05 · Model Export and Portable Package")

    export_col1, export_col2 = st.columns(2)

    with export_col1:
        if st.button(
            "📦 Export Trained Model",
            key="cv_export_model",
            disabled=not model_ready,
            use_container_width=True
        ):
            try:
                with st.spinner("Exporting model..."):
                    export_result = manager.export_model()

                if isinstance(export_result, dict) and export_result.get("success") is False:
                    raise RuntimeError(
                        export_result.get("error", "Model export failed.")
                    )

                st.session_state.cv_export_result = export_result
                st.session_state.cv_package_result = None

                st.success("Model export completed.")
                st.rerun()

            except Exception as error:
                st.error(f"Model export failed: {error}")

    with export_col2:
        export_available = bool(
            manager.get_status().get("export_result")
        )

        if st.button(
            "🗜️ Create Portable ZIP Package",
            key="cv_create_package",
            disabled=not export_available,
            use_container_width=True
        ):
            try:
                with st.spinner("Creating portable package..."):
                    package_result = manager.create_package()

                if isinstance(package_result, dict) and package_result.get("success") is False:
                    raise RuntimeError(
                        package_result.get("error", "Package creation failed.")
                    )

                st.session_state.cv_package_result = package_result

                st.success("Portable package created.")
                st.rerun()

            except Exception as error:
                st.error(f"Package creation failed: {error}")

    if st.session_state.cv_export_result:
        export_result = st.session_state.cv_export_result

        st.subheader("Export Result")
        st.json(export_result)

        export_dir = export_result.get("export_dir")

        exported_model = find_result_path(
            export_result,
            [
                "model_path",
                "exported_model_path",
                "best_model_path",
                "artifact_path"
            ]
        )

        if exported_model is None and export_dir:
            exported_model = find_model_recursively(export_dir)

        if exported_model:
            st.download_button(
                "⬇ Download Exported Model",
                data=exported_model.read_bytes(),
                file_name=exported_model.name,
                mime="application/octet-stream",
                key="cv_download_exported_model"
            )

        elif export_dir:
            st.caption("Export directory: " + str(export_dir))

    if st.session_state.cv_package_result:
        package_result = st.session_state.cv_package_result

        st.subheader("Portable Package Result")
        st.json(package_result)

        zip_path = find_result_path(
            package_result,
            ["zip_path", "package_path", "archive_path"]
        )

        if zip_path:
            st.download_button(
                "⬇ Download Complete CV Package",
                data=zip_path.read_bytes(),
                file_name=zip_path.name,
                mime="application/zip",
                key="cv_download_package"
            )

    # -------------------------------------------------
    # 06 WORKFLOW STATUS AND RESET
    # -------------------------------------------------

    st.divider()
    st.subheader("06 · Workflow Status")

    current_status = manager.get_status()

    status_col1, status_col2, status_col3 = st.columns(3)

    with status_col1:
        st.metric(
            "Current Status",
            str(
                current_status.get("status", "not_started")
            ).replace("_", " ").title()
        )

    with status_col2:
        st.metric(
            "Dataset Prepared",
            "Yes" if current_status.get("data_yaml") else "No"
        )

    with status_col3:
        st.metric(
            "Model Trained",
            "Yes" if current_status.get("best_model_path") else "No"
        )

    with st.expander("View complete workflow state"):
        st.json(current_status)

    if st.button(
        "Reset CV Training Workflow",
        key="cv_reset_workflow"
    ):
        try:
            manager.reset_workflow(delete_outputs=True)

            clear_cv_ui_results()
            clear_cv_prediction_model()

            st.session_state.cv_raw_dataset_path = None
            st.session_state.cv_raw_dataset_name = None

            st.success("CV workflow reset completed.")
            st.rerun()

        except Exception as error:
            st.error(f"Workflow reset failed: {error}")

    # -------------------------------------------------
    # 07 PREDICTION MODEL CONFIGURATION
    # -------------------------------------------------

    st.divider()
    st.subheader("07 · Prediction Model Configuration")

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
        key="cv_model_uploader"
    )

    if uploaded_cv_model is not None:
        st.info(f"Selected model: {uploaded_cv_model.name}")

        if st.button(
            "Load Computer Vision Model",
            key="cv_load_model",
            use_container_width=True
        ):
            try:
                with st.spinner("Loading model..."):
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
                    st.session_state.cv_video_result = None

                st.success(f"Model loaded: {uploaded_cv_model.name}")
                st.rerun()

            except Exception as error:
                clear_cv_prediction_model()
                st.error(f"Model loading failed: {error}")

    trained_model_path = manager.get_available_model()

    if trained_model_path and Path(trained_model_path).exists():
        if st.button(
            "Load Newly Trained Model for Prediction",
            key="cv_load_new_model",
            use_container_width=True
        ):
            try:
                with st.spinner("Loading trained model..."):
                    pipeline = get_cv_pipeline()

                    load_result = pipeline.load_prediction_model(
                        model_path=trained_model_path,
                        task="object_detection"
                    )

                    if (
                        isinstance(load_result, dict)
                        and load_result.get("success") is False
                    ):
                        raise RuntimeError(
                            load_result.get("error", "Model loading failed.")
                        )

                    st.session_state.cv_model_loaded = True
                    st.session_state.cv_model_name = Path(trained_model_path).name
                    st.session_state.cv_model_path = str(trained_model_path)
                    st.session_state.cv_model_task = "object_detection"
                    st.session_state.cv_batch_result = None
                    st.session_state.cv_video_result = None

                st.success("Newly trained model loaded.")
                st.rerun()

            except Exception as error:
                clear_cv_prediction_model()
                st.error(f"Could not load trained model: {error}")

    if st.session_state.cv_model_loaded:
        st.success(f"Active Model: {st.session_state.cv_model_name}")

        st.caption(
            f"Task: {st.session_state.cv_model_task} | Device: CPU"
        )

    else:
        st.warning("No prediction model is currently loaded.")

    # -------------------------------------------------
    # 08 BATCH IMAGE PREDICTION
    # -------------------------------------------------

    st.divider()
    st.subheader("08 · Batch Image Prediction")

    uploaded_cv_images = st.file_uploader(
        "Choose images for prediction",
        type=[
            "jpg", "jpeg", "png", "bmp",
            "webp", "tif", "tiff"
        ],
        accept_multiple_files=True,
        key="cv_batch_image_uploader"
    )

    if uploaded_cv_images:
        st.success(f"{len(uploaded_cv_images)} image(s) selected.")

        with st.expander("Preview uploaded images"):
            preview_columns = st.columns(3)

            for index, uploaded_image in enumerate(uploaded_cv_images):
                with preview_columns[index % 3]:
                    st.image(
                        uploaded_image,
                        caption=uploaded_image.name,
                        use_container_width=True
                    )

    settings_col1, settings_col2 = st.columns(2)

    with settings_col1:
        cv_confidence = st.slider(
            "Prediction Confidence",
            0.05, 0.95, 0.25, 0.05,
            key="cv_confidence"
        )

        cv_image_size = st.select_slider(
            "Prediction Image Size",
            options=[
                320, 416, 512, 640,
                768, 960, 1024, 1280
            ],
            value=640,
            key="cv_image_size"
        )

    with settings_col2:
        cv_batch_size = st.slider(
            "Logical Batch Size",
            1, 64, 16, 1,
            key="cv_batch_size"
        )

        cv_min_confidence = st.slider(
            "Minimum Confidence for Result Flag",
            0.0, 1.0, 0.0, 0.05,
            key="cv_min_confidence"
        )

    st.caption(
        "Images are processed sequentially to keep CPU and memory usage manageable."
    )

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
            with st.spinner("Running Computer Vision predictions..."):
                pipeline = get_cv_pipeline()
                pipeline.set_batch_size(int(cv_batch_size))

                image_paths = save_uploaded_images(uploaded_cv_images)

                batch_result = pipeline.predict_batch(
                    images=image_paths,
                    confidence=cv_confidence,
                    image_size=cv_image_size,
                    min_confidence=cv_min_confidence,
                    save_annotated=True
                )

                if not isinstance(batch_result, dict):
                    raise RuntimeError(
                        "Batch prediction returned an invalid result."
                    )

                if batch_result.get("success") is False:
                    raise RuntimeError(
                        batch_result.get("error", "Batch prediction failed.")
                    )

                st.session_state.cv_batch_result = batch_result

            st.success("Batch prediction completed.")
            st.rerun()

        except Exception as error:
            st.error(f"Batch prediction failed: {error}")

    if st.session_state.cv_batch_result is not None:
        show_cv_batch_results(st.session_state.cv_batch_result)

    # -------------------------------------------------
    # 09 VIDEO PREDICTION
    # -------------------------------------------------

    st.divider()
    st.subheader("09 · Video Prediction")

    st.write(
        "Run object detection or tracking on a video using your loaded YOLO model."
    )

    uploaded_cv_video = st.file_uploader(
        "Upload video",
        type=["mp4", "avi", "mov", "mkv"],
        key="cv_video_uploader"
    )

    video_frame_skip = st.slider(
        "Process every Nth frame",
        min_value=1,
        max_value=10,
        value=1,
        key="cv_video_frame_skip"
    )

    if uploaded_cv_video:
        st.caption(f"Selected video: {uploaded_cv_video.name}")

    if st.button(
        "🎬 Run Video Prediction",
        key="cv_run_video_prediction",
        disabled=not (
            st.session_state.cv_model_loaded
            and uploaded_cv_video is not None
        ),
        use_container_width=True
    ):
        try:
            with st.spinner("Processing video on CPU..."):
                video_dir = (
                    Path("outputs/cv_video_predictions")
                    / uuid.uuid4().hex
                )

                video_dir.mkdir(parents=True, exist_ok=True)

                input_video = video_dir / Path(uploaded_cv_video.name).name
                input_video.write_bytes(uploaded_cv_video.getvalue())

                output_video = video_dir / "annotated_video.mp4"

                engine = CVPredictionEngine(device="cpu")

                engine.load_model(
                    model_path=st.session_state.cv_model_path,
                    task=st.session_state.cv_model_task
                )

                video_result = engine.predict_video(
                    video_path=str(input_video),
                    output_path=str(output_video),
                    confidence=cv_confidence,
                    image_size=cv_image_size,
                    frame_skip=video_frame_skip
                )

                if (
                    isinstance(video_result, dict)
                    and video_result.get("success") is False
                ):
                    raise RuntimeError(
                        video_result.get("error", "Video prediction failed.")
                    )

                if not output_video.exists():
                    raise RuntimeError(
                        "Video processing finished but the output video was not created."
                    )

                st.session_state.cv_video_result = {
                    "result": video_result,
                    "output_path": str(output_video)
                }

            st.success("Video prediction completed.")
            st.rerun()

        except Exception as error:
            st.error(f"Video prediction failed: {error}")

    if st.session_state.cv_video_result:
        video_data = st.session_state.cv_video_result
        output_video = Path(video_data["output_path"])

        if output_video.exists():
            st.video(str(output_video))

            st.download_button(
                "⬇ Download Annotated Video",
                data=output_video.read_bytes(),
                file_name="annotated_video.mp4",
                mime="video/mp4",
                key="cv_download_annotated_video"
            )

        st.json(video_data["result"])

    # -------------------------------------------------
    # 10 WORKSPACE INFORMATION
    # -------------------------------------------------

    st.divider()
    st.subheader("10 · Computer Vision Workspace")

    st.markdown("""
    <div class="cv-panel">
        <div class="cv-panel-title">SUPPORTED WORKFLOW</div>
        <div class="cv-muted">
            1. Upload a raw image dataset or ZIP.<br>
            2. Automatically generate YOLO annotations.<br>
            3. Prepare train, validation and test splits.<br>
            4. Train a custom YOLO model.<br>
            5. Evaluate model performance.<br>
            6. Export the trained model and portable package.<br>
            7. Predict on new images, batches and videos.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 10. DEEP LEARNING
# =====================================================

elif page == "Deep Learning":
    st.title("🧠 Deep Learning Engine")
    st.write("Build and train neural networks.")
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

