
import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
import plotly.express as px
import pandas as pd
import numpy as np
import hashlib

from sklearn.metrics import confusion_matrix

from ml_engine.automl import (
    get_excel_sheets,
    load_dataset,
    analyze_dataset,
    clean_dataset,
    detect_task,
    preprocess_dataset,
    get_preprocessing_info,
    train_models,
    export_model
)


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
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, rgba(112,76,220,.12), transparent 35%),
        radial-gradient(ellipse at 90% 10%, rgba(40,180,210,.08), transparent 30%),
        var(--bg);
    font-family: 'Inter', sans-serif;
}

[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1500px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

[data-testid="stSidebar"] {
    background: #0D1322;
    border-right: 1px solid rgba(150,160,200,.12);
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
    color: #7986A5;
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
    color: #A995FF;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 2px;
}

.section-title {
    font-size: 19px;
    font-weight: 700;
    color: #F3F4FF;
    margin: 25px 0 5px;
}

.section-desc {
    color: #8C98B2;
    font-size: 12px;
    margin-bottom: 18px;
}

.glass-card {
    position: relative;
    overflow: hidden;
    background: linear-gradient(145deg,
        rgba(27,36,60,.92),
        rgba(16,23,41,.92));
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
    color: #98A4C0;
    font-weight: 600;
    letter-spacing: 1px;
}

.metric-value {
    font-size: 27px;
    color: #FFFFFF;
    font-weight: 800;
    margin-top: 12px;
}

.metric-note {
    font-size: 11px;
    color: #8491AE;
    margin-top: 5px;
}

.engine-icon {
    font-size: 25px;
    margin-bottom: 13px;
    transform: translateZ(20px);
}

.engine-name {
    color: #F3F3FF;
    font-size: 16px;
    font-weight: 700;
    margin-bottom: 9px;
    transform: translateZ(15px);
}

.engine-desc {
    color: #929DB6;
    font-size: 12px;
    line-height: 1.8;
    min-height: 65px;
}

.engine-tag {
    display: inline-block;
    color: #B7A4FF;
    background: rgba(150,117,255,.13);
    padding: 7px 10px;
    border-radius: 20px;
    font-size: 10px;
    font-weight: 700;
    margin-top: 12px;
}

.status-dot {
    color: #43D9A0;
}

.footer {
    text-align: center;
    font-size: 10px;
    color: #66728E;
    padding: 30px 0 5px;
    letter-spacing: 1px;
}

.stButton > button {
    border-radius: 10px;
    border: 1px solid rgba(150,120,255,.35);
    background: linear-gradient(100deg,#7657E8,#477DEB);
    color: white;
    font-weight: 700;
    transition: .2s;
}

.stButton > button:hover {
    border-color: #A995FF;
    color: white;
    box-shadow: 0 5px 20px rgba(120,90,240,.25);
}

[data-testid="stRadio"] label {
    color: #AAB5CE !important;
}

hr {
    border-color: rgba(145,160,205,.13);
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
    "ml_preprocessing_signature": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =====================================================
# 5. HELPER FUNCTIONS
# =====================================================

def get_file_signature(uploaded_file):
    return hashlib.md5(
        uploaded_file.getvalue()
    ).hexdigest()


def display_metric(label, value, note=""):
    st.markdown(f"""
    <div class="glass-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
    </div>
    """, unsafe_allow_html=True)


def dataframe_download(df, filename):
    csv_data = df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        "⬇ Download CSV",
        data=csv_data,
        file_name=filename,
        mime="text/csv",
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
        '<div class="section-desc">Your AI workspace at a glance</div>',
        unsafe_allow_html=True
    )

    metrics = [
        ("AI ENGINES", "03", "ML • CV • DL"),
        (
            "TRAINED MODELS",
            str(st.session_state.ml_trained_count).zfill(2),
            "Models created in this session"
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
        '<div class="section-desc">Select an engine to start your AI workflow</div>',
        unsafe_allow_html=True
    )

    engines = [
        (
            "📊",
            "Machine Learning",
            "Analyze datasets, preprocess data, train models, compare performance and export predictions.",
            "ENGINE AVAILABLE"
        ),
        (
            "👁️",
            "Computer Vision",
            "Analyze images, detect objects, process videos and build visual AI applications.",
            "MODULE IN DEVELOPMENT"
        ),
        (
            "🧠",
            "Deep Learning",
            "Train neural networks, build CNN models and apply transfer learning.",
            "MODULE IN DEVELOPMENT"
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
        '<div class="section-desc">Your platform development status</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class="glass-card">
        <div class="metric-label">UNIVERSAL AI STUDIO MVP</div>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 8. MACHINE LEARNING ENGINE
# =====================================================

elif page == "Machine Learning":

    st.title("📊 Machine Learning Engine")

    st.caption(
        "Upload your dataset, clean and preprocess data, "
        "train ML models and generate predictions."
    )

    st.divider()

    # -------------------------------------------------
    # 01 DATASET UPLOAD
    # -------------------------------------------------

    st.subheader("01 · Dataset Upload")

    uploaded_file = st.file_uploader(
        "Upload your dataset",
        type=["csv", "xlsx", "xls"],
        help="Supported formats: CSV, XLSX and XLS."
    )

    if uploaded_file is None:

        st.info(
            "Upload a CSV or Excel dataset to start your ML workflow."
        )

        st.markdown("""
        <div class="glass-card">
            <div class="metric-label">SUPPORTED DATA FORMATS</div>
            <div class="metric-value">CSV · XLSX · XLS</div>
            <div class="metric-note">
                Automatic analysis, cleaning, preprocessing and model training
            </div>
        </div>
        """, unsafe_allow_html=True)

    else:

        try:

            signature = get_file_signature(uploaded_file)

            # Excel sheet selection
            sheet_name = None

            if uploaded_file.name.lower().endswith((".xlsx", ".xls")):

                sheet_names = get_excel_sheets(uploaded_file)

                if not sheet_names:
                    st.error("No sheets found in this Excel file.")
                    st.stop()

                sheet_name = st.selectbox(
                    "Select Excel Sheet",
                    sheet_names,
                    key="ml_excel_sheet"
                )

            # Detect file or sheet changes
            dataset_key = (
                signature,
                sheet_name
            )

            if dataset_key != st.session_state.ml_dataset_signature:

                st.session_state.ml_dataset_signature = dataset_key

                st.session_state.ml_original_df = None

                reset_dataset_results()

                st.session_state.ml_dataset_count += 1

            # Load selected dataset
            if st.session_state.ml_original_df is None:

                st.session_state.ml_original_df = load_dataset(
                    uploaded_file,
                    sheet_name=sheet_name
                )

            original_df = st.session_state.ml_original_df

            if original_df.empty:
                st.error("The uploaded dataset is empty.")
                st.stop()

            if len(original_df.columns) < 1:
                st.error("No columns found in this dataset.")
                st.stop()

            # -------------------------------------------------
            # 02 DATASET PREVIEW
            # -------------------------------------------------

            st.divider()
            st.subheader("02 · Dataset Preview")

            st.caption(
                f"File: {uploaded_file.name} | "
                f"Shape: {original_df.shape[0]} rows × "
                f"{original_df.shape[1]} columns"
            )

            st.dataframe(
                original_df.head(100),
                use_container_width=True
            )

            with st.expander("View complete dataset"):
                st.dataframe(
                    original_df,
                    use_container_width=True
                )

            # -------------------------------------------------
            # 03 DATASET ANALYSIS
            # -------------------------------------------------

            st.divider()
            st.subheader("03 · Dataset Analysis")

            analysis = analyze_dataset(original_df)

            missing_percentage = (
                analysis["missing_values"]
                / (original_df.shape[0] * original_df.shape[1])
                * 100
                if original_df.size > 0
                else 0
            )

            c1, c2, c3, c4 = st.columns(4)

            with c1:
                st.metric("Rows", analysis["rows"])

            with c2:
                st.metric("Columns", analysis["columns"])

            with c3:
                st.metric(
                    "Missing Values",
                    analysis["missing_values"]
                )

            with c4:
                st.metric(
                    "Duplicate Rows",
                    analysis["duplicates"]
                )

            c5, c6 = st.columns(2)

            with c5:
                st.metric(
                    "Missing Data",
                    f"{missing_percentage:.2f}%"
                )

            with c6:
                st.metric(
                    "Memory Usage",
                    f"{analysis['memory_usage']} KB"
                )

            st.markdown("**Column Information**")

            column_info = pd.DataFrame({
                "Column": original_df.columns,
                "Data Type": original_df.dtypes.astype(str).values,
                "Missing Values": original_df.isnull().sum().values,
                "Unique Values": original_df.nunique().values
            })

            st.dataframe(
                column_info,
                use_container_width=True
            )

            # -------------------------------------------------
            # 04 DATA CLEANING
            # -------------------------------------------------

            st.divider()
            st.subheader("04 · Data Cleaning")

            st.write(
                "Remove duplicate rows, completely empty rows "
                "and completely empty columns."
            )

            if st.button(
                "✨ Clean Dataset",
                key="clean_dataset_button"
            ):

                cleaned_df, report = clean_dataset(original_df)

                st.session_state.ml_cleaned_df = cleaned_df
                st.session_state.ml_clean_report = report

                st.session_state.ml_training_result = None
                st.session_state.ml_training_signature = None

                st.session_state.ml_preprocessed_df = None
                st.session_state.ml_preprocessing_info = None
                st.session_state.ml_preprocessing_signature = None

                st.success("Dataset cleaning completed!")

            if st.session_state.ml_cleaned_df is not None:

                cleaned_df = st.session_state.ml_cleaned_df
                report = st.session_state.ml_clean_report

                st.markdown("**Cleaning Report**")

                r1, r2, r3, r4 = st.columns(4)

                with r1:
                    st.metric(
                        "Original Rows",
                        report["original_rows"]
                    )

                with r2:
                    st.metric(
                        "Final Rows",
                        report["final_rows"]
                    )

                with r3:
                    st.metric(
                        "Duplicates Removed",
                        report["duplicates_removed"]
                    )

                with r4:
                    st.metric(
                        "Empty Rows Removed",
                        report["empty_rows_removed"]
                    )

                st.write(
                    "Empty columns removed:",
                    report["empty_columns_removed"]
                )

                st.dataframe(
                    cleaned_df.head(100),
                    use_container_width=True
                )

                dataframe_download(
                    cleaned_df,
                    "cleaned_dataset.csv"
                )

                active_df = cleaned_df

            else:

                active_df = original_df

                st.info(
                    "Click Clean Dataset to create a cleaned copy. "
                    "You can also continue using the original dataset."
                )

            # -------------------------------------------------
            # 05 PREPROCESSING
            # -------------------------------------------------

            st.divider()
            st.subheader("05 · Data Preprocessing")

            st.write(
                "Convert categorical features into numerical values "
                "and scale numerical features."
            )

            st.info(
                "Preprocessing output is separate from your cleaned dataset. "
                "Your original readable data will remain unchanged."
            )

            if len(active_df.columns) < 2:

                st.warning(
                    "At least two columns are required for preprocessing."
                )

            else:

                preprocessing_target = st.selectbox(
                    "Select Target Column",
                    active_df.columns.tolist(),
                    key="preprocessing_target"
                )

                preprocessing_task = st.selectbox(
                    "Target Type",
                    ["Auto", "Classification", "Regression"],
                    key="preprocessing_task"
                )

                encoding_method = st.selectbox(
                    "Categorical Encoding",
                    [
                        "One-Hot Encoding",
                        "Ordinal Encoding"
                    ],
                    key="preprocessing_encoding"
                )

                scaling_method = st.selectbox(
                    "Numerical Scaling",
                    [
                        "StandardScaler",
                        "MinMaxScaler",
                        "No Scaling"
                    ],
                    key="preprocessing_scaling"
                )

                detected_preprocessing_task = (
                    detect_task(
                        active_df[preprocessing_target].dropna()
                    )
                    if active_df[preprocessing_target].notna().any()
                    else "Unknown"
                )

                st.caption(
                    f"Automatic target suggestion: "
                    f"{detected_preprocessing_task}"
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
                            "Encoding and scaling dataset..."
                        ):

                            processed_df, preprocessing_info = (
                                preprocess_dataset(
                                    active_df,
                                    target_column=preprocessing_target,
                                    task=preprocessing_task,
                                    encoding=encoding_method,
                                    scaling=scaling_method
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
                            "Dataset preprocessing completed successfully!"
                        )

                    except Exception as error:

                        st.error(
                            f"Preprocessing failed: {error}"
                        )

                # Show only matching preprocessing results
                if (
                    st.session_state.ml_preprocessed_df is not None
                    and st.session_state.ml_preprocessing_signature
                    == preprocessing_signature
                ):

                    processed_df = st.session_state.ml_preprocessed_df
                    info = st.session_state.ml_preprocessing_info

                    st.markdown("**Preprocessing Summary**")

                    p1, p2, p3, p4 = st.columns(4)

                    with p1:
                        st.metric(
                            "Original Features",
                            info["original_feature_count"]
                        )

                    with p2:
                        st.metric(
                            "Processed Features",
                            info["processed_feature_count"]
                        )

                    with p3:
                        st.metric(
                            "Encoding",
                            info["encoding"]
                        )

                    with p4:
                        st.metric(
                            "Scaling",
                            info["scaling"]
                        )

                    st.markdown("**Preprocessed Dataset Preview**")

                    st.dataframe(
                        processed_df.head(100),
                        use_container_width=True
                    )

                    if info["target_mapping"] is not None:

                        st.markdown("**Target Encoding Mapping**")

                        mapping_df = pd.DataFrame(
                            list(
                                info["target_mapping"].items()
                            ),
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

                    st.markdown("**Feature Preprocessing Details**")

                    st.write(
                        "Numerical columns:",
                        info["numeric_columns"]
                    )

                    st.write(
                        "Categorical columns:",
                        info["categorical_columns"]
                    )

                    st.caption(
                        f"Target column: {info['target_column']} | "
                        f"Task: {info['task']} | "
                        f"Rows with missing target removed: "
                        f"{info['removed_missing_target_rows']}"
                    )

                    dataframe_download(
                        processed_df,
                        "preprocessed_dataset.csv"
                    )

                elif st.session_state.ml_preprocessed_df is not None:

                    st.warning(
                        "Preprocessing settings have changed. "
                        "Click Preprocess Dataset again to generate "
                        "an updated dataset."
                    )

            # -------------------------------------------------
            # 06 EDA
            # -------------------------------------------------

            st.divider()
            st.subheader("06 · Exploratory Data Analysis")

            numeric_columns = active_df.select_dtypes(
                include=np.number
            ).columns.tolist()

            categorical_columns = active_df.select_dtypes(
                exclude=np.number
            ).columns.tolist()

            if numeric_columns:

                st.markdown("**Numerical Distribution**")

                selected_numeric = st.selectbox(
                    "Select numerical column",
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

                    st.markdown("**Correlation Heatmap**")

                    corr = active_df[numeric_columns].corr()

                    fig_corr = px.imshow(
                        corr,
                        text_auto=True,
                        aspect="auto",
                        color_continuous_scale="Purples",
                        title="Feature Correlation"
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

                st.markdown("**Categorical Distribution**")

                selected_category = st.selectbox(
                    "Select categorical column",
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

                st.plotly_chart(
                    fig_cat,
                    use_container_width=True
                )

            if not numeric_columns and not categorical_columns:
                st.warning("No usable columns found for EDA.")

            # -------------------------------------------------
            # 07 MODEL TRAINING
            # -------------------------------------------------

            st.divider()
            st.subheader("07 · AutoML Model Training")

            st.caption(
                "Select your target column and ML task. "
                "AutoML will compare multiple algorithms."
            )

            if len(active_df.columns) < 2:

                st.error(
                    "At least two columns are required for model training."
                )

            else:

                target_column = st.selectbox(
                    "Select Target Column",
                    active_df.columns.tolist(),
                    key="ml_target_column"
                )

                suggested_task = detect_task(
                    active_df[target_column].dropna()
                )

                selected_task = st.selectbox(
                    "Select ML Task",
                    [
                        "Auto",
                        "Regression",
                        "Classification"
                    ],
                    key="ml_task"
                )

                st.caption(
                    f"Automatic task suggestion: {suggested_task}"
                )

                test_size = st.slider(
                    "Test Data Percentage",
                    min_value=10,
                    max_value=40,
                    value=20,
                    step=5
                )

                current_training_signature = (
                    signature,
                    sheet_name,
                    target_column,
                    selected_task,
                    test_size,
                    bool(st.session_state.ml_cleaned_df is not None)
                )

                if st.button(
                    "🚀 Start AutoML Training",
                    key="start_training",
                    use_container_width=True
                ):

                    try:

                        with st.spinner(
                            "Training and comparing ML models..."
                        ):

                            result = train_models(
                                active_df,
                                target_column,
                                selected_task,
                                test_size=test_size / 100
                            )

                        st.session_state.ml_training_result = result

                        st.session_state.ml_training_signature = (
                            current_training_signature
                        )

                        st.session_state.ml_trained_count += 1

                        st.success("AutoML training completed!")

                    except Exception as error:

                        st.error(
                            f"Training failed: {error}"
                        )

            # -------------------------------------------------
            # 08 MODEL RESULTS
            # -------------------------------------------------

            result = st.session_state.ml_training_result

            if (
                result is not None
                and st.session_state.ml_training_signature
                == current_training_signature
            ):

                st.divider()
                st.subheader("08 · Model Performance")

                st.markdown(
                    f"""
                    <div class="glass-card">
                        <div class="metric-label">BEST MODEL SELECTED</div>
                        <div class="metric-value">
                            {result['best_model_name']}
                        </div>
                        <div class="metric-note">
                            Task: {result['task']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

                st.write("**Model Comparison**")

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
                            "MAE",
                            f"{metrics['mae']:.4f}"
                        )

                    with m3:
                        st.metric(
                            "RMSE",
                            f"{metrics['rmse']:.4f}"
                        )

                    prediction_df = pd.DataFrame({
                        "Actual": result["y_test"],
                        "Predicted": result["y_pred"]
                    })

                    fig_prediction = px.scatter(
                        prediction_df,
                        x="Actual",
                        y="Predicted",
                        title="Actual vs Predicted",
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

                    st.markdown("**Prediction Comparison**")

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
                            "x": "Predicted",
                            "y": "Actual"
                        }
                    )

                    st.plotly_chart(
                        fig_cm,
                        use_container_width=True
                    )

                # -------------------------------------------------
                # 09 MODEL EXPORT
                # -------------------------------------------------

                st.divider()
                st.subheader("09 · Export Trained Model")

                model_bytes = export_model(result)

                st.download_button(
                    "⬇ Download Trained Model (.joblib)",
                    data=model_bytes.getvalue(),
                    file_name="universal_ai_studio_model.joblib",
                    mime="application/octet-stream",
                    use_container_width=True
                )

                st.caption(
                    "The exported package includes the preprocessing "
                    "pipeline, trained model, feature names and task details."
                )

                # -------------------------------------------------
                # 10 NEW DATA PREDICTION
                # -------------------------------------------------

                st.divider()
                st.subheader("10 · Predict Using Trained Model")

                st.write(
                    "Upload a new dataset containing the same input "
                    "features used during training."
                )

                prediction_file = st.file_uploader(
                    "Upload new prediction data",
                    type=["csv", "xlsx", "xls"],
                    key="prediction_upload"
                )

                if prediction_file is not None:

                    try:

                        prediction_sheet = None

                        if prediction_file.name.lower().endswith(
                            (".xlsx", ".xls")
                        ):

                            prediction_sheets = get_excel_sheets(
                                prediction_file
                            )

                            prediction_sheet = st.selectbox(
                                "Select prediction Excel sheet",
                                prediction_sheets,
                                key="prediction_sheet"
                            )

                        new_data = load_dataset(
                            prediction_file,
                            sheet_name=prediction_sheet
                        )

                        st.write("**Uploaded Prediction Data**")

                        st.dataframe(
                            new_data.head(100),
                            use_container_width=True
                        )

                        feature_columns = result["feature_columns"]

                        missing_features = [
                            col for col in feature_columns
                            if col not in new_data.columns
                        ]

                        if missing_features:

                            st.error(
                                "Missing required feature columns: "
                                + ", ".join(missing_features)
                            )

                        else:

                            if st.button(
                                "🔮 Generate Predictions",
                                key="generate_predictions",
                                use_container_width=True
                            ):

                                prediction_input = new_data[
                                    feature_columns
                                ].copy()

                                predictions = result[
                                    "best_model"
                                ].predict(prediction_input)

                                output_df = new_data.copy()

                                if result["task"] == "Classification":

                                    encoder = result["label_encoder"]

                                    if encoder is not None:
                                        predictions = (
                                            encoder.inverse_transform(
                                                predictions.astype(int)
                                            )
                                        )

                                output_df["Prediction"] = predictions

                                st.success(
                                    "Predictions generated successfully!"
                                )

                                st.dataframe(
                                    output_df,
                                    use_container_width=True
                                )

                                dataframe_download(
                                    output_df,
                                    "prediction_results.csv"
                                )

                    except Exception as error:

                        st.error(
                            f"Prediction error: {error}"
                        )

            elif result is not None:

                st.warning(
                    "Training settings or dataset have changed. "
                    "Run AutoML training again to refresh model results."
                )

        except Exception as error:

            st.error(
                f"Dataset processing error: {error}"
            )


# =====================================================
# 9. COMPUTER VISION
# =====================================================

elif page == "Computer Vision":

    st.title("👁️ Computer Vision Engine")

    st.write(
        "Analyze images, detect objects and process videos."
    )

    st.info(
        "Computer Vision Engine integration is the next development stage."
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
        "Deep Learning Engine integration is the next development stage."
    )


# =====================================================
# 11. FOOTER
# =====================================================

st.markdown("""
<div class="footer">
    UNIVERSAL AI STUDIO • INTELLIGENCE WITHOUT LIMITS
</div>
""", unsafe_allow_html=True)
