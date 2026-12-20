# Universal AI Studio

Universal AI Studio is a Python-based platform designed to simplify Machine Learning, Computer Vision, and Deep Learning workflows.

## AI Engines

### 1. Machine Learning Engine
Allows users to upload tabular datasets, analyze data, clean missing values, preprocess features, train multiple ML models, compare performance, evaluate results, and export trained models.

### 2. Computer Vision Engine
Allows users to work with images and videos using computer vision techniques, including image classification and YOLO-based object detection.

### 3. Deep Learning Engine
Allows users to build and train neural networks, including CNN models and transfer learning workflows, using PyTorch.

## Technology Stack

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Matplotlib
- Joblib
- OpenCV
- Ultralytics YOLO
- PyTorch
- Torchvision

## Installation Guide

### Step 1: Clone or open the project

Open the Universal AI Studio folder in VS Code.

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

### Step 3: Activate the virtual environment

**Windows PowerShell:**

```powershell
.venv\Scripts\Activate.ps1
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the application

```bash
streamlit run app.py
```

## Project Structure

- `ml_engine/` - Machine Learning modules
- `cv_engine/` - Computer Vision modules
- `dl_engine/` - Deep Learning modules
- `ui/` - Streamlit user interface
- `utils/` - Shared utilities
- `tests/` - Project tests
- `uploads/` - Uploaded datasets and media
- `outputs/` - Generated results
- `saved_models/` - Exported trained models

## Project Status

Currently under development. Features will be implemented and tested incrementally.

## License

For educational and development purposes.