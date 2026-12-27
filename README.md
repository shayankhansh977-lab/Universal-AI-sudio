# Universal AI Studio

### One Platform. Multiple AI Engines.

Universal AI Studio is an integrated Python-based AI platform that brings Machine Learning, Computer Vision, and Deep Learning workflows together in one interactive Streamlit application.

It helps users manage the complete AI model development lifecycle, from dataset uploading and preprocessing to model training, evaluation, prediction, and export.

## AI Engines

### 1. Machine Learning Engine

A complete workflow for traditional machine learning with tabular datasets.

**Features:**
- CSV and Excel dataset upload.
- Automatic dataset analysis.
- Missing-value handling and duplicate removal.
- Data cleaning and preprocessing.
- Categorical encoding and feature scaling.
- Exploratory Data Analysis (EDA).
- Data visualization.
- Classification and regression.
- Model training and comparison.
- Model evaluation and prediction.
- Model export and downloadable project packages.

### 2. Computer Vision Engine

An integrated computer vision workflow for image and video-based tasks.

**Features:**
- Image and ZIP dataset upload.
- Dataset analysis and validation.
- Automatic YOLO annotation.
- Annotation review and correction.
- Bounding-box editing, adding, and deletion.
- Dataset preparation.
- YOLO model training.
- Model evaluation.
- Batch image prediction.
- Video prediction.
- Model export and packaging.

### 3. Deep Learning Engine

A deep learning workflow built with TensorFlow and Keras.

**Features:**
- Tabular and image dataset support.
- Dataset loading and preprocessing.
- Artificial Neural Networks (ANN).
- Convolutional Neural Networks (CNN).
- Transfer Learning.
- Automated model training.
- Training callbacks and checkpoints.
- Model evaluation.
- Predictions on new data.
- Model export.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| UI | Streamlit |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Computer Vision | OpenCV, Ultralytics YOLO |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Image Processing | Pillow |
| Dataset Support | CSV, Excel, Images, ZIP, Videos |

## Project Structure

- `app.py` - Main Streamlit application.
- `ml_engine/` - Machine Learning modules.
- `cv_engine/` - Computer Vision modules.
- `dl_engine/` - Deep Learning modules.
- `tests/` - Automated project tests.
- `requirements.txt` - Project dependencies.

## Installation Guide

### 1. Clone the repository

```bash
git clone https://github.com/shayankhansh977-lab/Universal-AI-sudio.git
```

### 2. Navigate to the project directory

```bash
cd Universal-AI-sudio
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

**Windows PowerShell:**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the application

```bash
streamlit run app.py
```

## Hardware Requirements

- Python-compatible environment.
- 8 GB RAM recommended as a starting point.
- Multi-core CPU.
- Sufficient storage for datasets and trained models.
- Compatible GPU recommended for accelerated deep learning and computer vision workloads.

Performance depends on dataset size, model architecture, and available hardware resources.

## Project Status

**Core Development and Workflow Testing Completed**

The Machine Learning, Computer Vision, and Deep Learning engines have been developed and their end-to-end workflows tested, including dataset upload, processing, training, evaluation, prediction, and model export.

Deployment and further performance improvements are planned.

## Future Improvements

- Cloud deployment.
- GPU acceleration.
- Advanced model optimization.
- Improved scalability and resource management.
- Additional automated AI workflows.

## Author

**Shayan Khan**

GitHub: [shayankhansh977-lab](https://github.com/shayankhansh977-lab)

---

**Universal AI Studio — One Platform. Multiple AI Engines.**
