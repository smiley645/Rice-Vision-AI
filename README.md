# 🌾 RiceVision AI — Smart Rice Crop Health & Salinity Stress Diagnostic System

**RiceVision AI** is a state-of-the-art, AI-powered agricultural web application designed to help farmers, agricultural extension workers, and researchers assess salt stress damage in rice seedlings in real-time. By capturing or uploading a photo of a rice seedling leaf, users receive instant diagnostic insights, health condition analysis, and actionable soil & water management recommendations in their preferred language.

---

## ✨ Key Features

- **🔬 Dual-Stage AI Pipeline**:
  - **Stage 1 (Leaf Verification)**: A binary VGG16 model that verifies if the uploaded image is indeed a rice seedling leaf.
  - **Stage 2 (Salinity Stress Grading)**: An L2-regularized multiclass model that classifies salinity damage across 5 distinct severity levels.
- **📷 Live Camera & Upload Support**:
  - Direct camera capture on mobile devices.
  - Live webcam preview modal with a snapshot button for desktop/laptops.
  - Drag-and-drop file upload interface.
- **🌐 Multilingual Support (3 Languages)**:
  - Instant client-side translation across **English**, **తెలుగు (Telugu)**, and **日本語 (Japanese)**.
- **👨‍🌾 Farmer-Centric Field Care Advice**:
  - Practical, easy-to-understand recommendations on water flushing, soil treatment (Gypsum/Zinc), and organic fertilization.
  - Proven salt-tolerant seed recommendations (such as *CSR-30*, *Pokkali*, and *Saltol* cultivars).
- **📥 Downloadable Diagnostic Reports**:
  - One-click print/save functionality for diagnostic reports for future reference.

---

## 🛠️ Technology Stack

- **Backend**: Python 3.10, Flask, Gunicorn
- **Computer Vision & Deep Learning**: TensorFlow 2.16 / Keras, VGG16 (Transfer Learning), OpenCV, NumPy
- **Frontend**: HTML5, Vanilla CSS3 (Modern Dark Glassmorphic Theme), JavaScript (ES6)
- **Deployment & Containerization**: Docker, Render, Hugging Face Spaces

---

## 📂 Project Structure

```
rice_plant_analyser/
├── app.py                      # Flask Application Server & API Endpoints
├── train.py                    # Deep Learning Feature Extraction & Training Pipeline
├── requirements.txt            # Python Dependencies
├── Dockerfile                  # Container Configuration for Cloud Deployment
├── Procfile                    # Deployment Process Specification
├── .gitignore                  # Git Exclusion Rules
├── models/                     # Trained TensorFlow / Keras Model Artifacts
│   ├── binary_model.keras      # Rice Leaf Verification Model
│   ├── multiclass_model.keras  # Salinity Stress Classification Model
│   └── classes.npy             # Class Label Names
├── static/                     # CSS Stylesheets, Assets & Evaluation Plots
│   ├── style.css               # Modern UI Design System
│   └── plots/                  # Confusion Matrices & Training History
└── templates/                  # Frontend User Interface
    └── index.html              # Main Responsive Single Page Application
```

---

## 🚀 Quick Start (Local Setup)

### Prerequisites
- Python 3.10+
- `pip` package manager

### Installation Steps

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/ricevision-ai.git
   cd ricevision-ai
   ```

2. **Create and Activate a Virtual Environment**:
   ```bash
   # On Windows
   python -m venv .venv
   .venv\Scripts\activate

   # On macOS/Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**:
   ```bash
   python app.py
   ```

5. **Access the Web Interface**:
   Open your browser and navigate to `http://127.0.0.1:5000`.

---

## ☁️ Deployment

### 1. Render.com (Recommended)
- Connect your GitHub repository to [Render.com](https://render.com).
- Set **Build Command**: `pip install -r requirements.txt`
- Set **Start Command**: `gunicorn app:app`

### 2. Hugging Face Spaces
- Create a new Space on [Hugging Face](https://huggingface.co/spaces) with SDK **Docker (Blank)**.
- Push this repository to Hugging Face. The included [`Dockerfile`](Dockerfile) will automatically build and host the app on port `7860`.

---

## 📜 License & Acknowledgments

Distributed under the **MIT License**. 

*Designed and developed for agricultural empowerment and sustainable crop health management.*
