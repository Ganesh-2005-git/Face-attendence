<<<<<<< HEAD
# 🤖 AI Face Recognition Attendance System
### Machine Learning Project · LBPH Algorithm · Flask + OpenCV

---

## 📋 PROJECT OVERVIEW

This project implements a real-time face recognition system for automated attendance marking.
It uses the **Local Binary Pattern Histogram (LBPH)** algorithm — a classic Machine Learning
approach for face recognition.

### Tech Stack
| Layer | Technology |
|-------|-----------|
| Backend | Python + Flask |
| ML Model | OpenCV LBPH Face Recognizer |
| Face Detection | Haar Cascade Classifier |
| Frontend | HTML5 + CSS3 + JavaScript |
| Camera | WebRTC (browser) |
| Storage | CSV (attendance), Pickle (model) |

---

## ⚙️ SETUP INSTRUCTIONS

### Step 1 — Install Python
Make sure Python 3.8 or above is installed.
```
python --version
```

### Step 2 — Create Virtual Environment (Recommended)
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### Step 3 — Install Dependencies
```bash
pip install -r requirements.txt
```

> ⚠️ Important: Use `opencv-contrib-python` (not just `opencv-python`)
> because the LBPH face recognizer is in the contrib module.

### Step 4 — Run the Application
```bash
python app.py
```

### Step 5 — Open in Browser
```
http://localhost:5000
```

---

## 🔐 LOGIN CREDENTIALS

| Field | Value |
|-------|-------|
| Username | `admin` |
| Password | `admin123` |

---

## 📖 HOW TO USE (Step by Step)

### 1. Register a Student
- Go to **Register Student** in the sidebar
- Enter the student's full name and click Register
- Select the student from the dropdown

### 2. Capture Face Images
- Click **Start Camera** to activate webcam
- Click **Auto Capture** — system will automatically capture 30 face images
- Keep your face centered in the oval guide

### 3. Train the ML Model
- After capturing images for all students, click **Train ML Model Now**
- The LBPH model trains on all collected face data
- Training takes a few seconds

### 4. Mark Attendance
- Go to **Attendance Log**
- Click **Start Recognition**
- The webcam will scan for faces in real-time
- Recognized students are automatically marked **Present** (once per day)
- Green box = recognized, Red box = unknown

---

## 📁 PROJECT STRUCTURE

```
face_attendance/
│
├── app.py                  # Main Flask application (ML + routes)
├── requirements.txt        # Python dependencies
├── attendance.csv          # Auto-generated attendance records
│
├── templates/
│   ├── login.html          # Login page
│   ├── dashboard.html      # Main dashboard
│   ├── register.html       # Register student + camera capture
│   └── attendance.html     # Live recognition + attendance log
│
├── dataset/                # Face image dataset (auto-created)
│   └── Student_Name/       # One folder per student
│       ├── 0.jpg
│       ├── 1.jpg
│       └── ...
│
└── models/                 # Trained ML model (auto-created)
    ├── face_model.pkl      # LBPH recognizer (serialized)
    └── labels.pkl          # Label map (id → name)
```

---

## 🧠 ML ALGORITHM DETAILS

### LBPH (Local Binary Pattern Histogram)
- **Detection**: Haar Cascade Classifier detects face regions
- **Preprocessing**: Grayscale + resize to 200×200 px
- **Feature Extraction**: LBP divides face into cells and computes binary patterns
- **Training**: Builds a histogram model per person
- **Recognition**: Compares histograms using Chi-square distance
- **Threshold**: Confidence < 70 → recognized; ≥ 70 → unknown

### Why LBPH?
- Works well with limited training data (30 images per person)
- Fast training and prediction
- Robust to lighting changes
- No GPU required — runs on any laptop

---

## 🔧 TROUBLESHOOTING

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: cv2` | Run `pip install opencv-contrib-python` |
| `AttributeError: face` | Use `opencv-contrib-python` not `opencv-python` |
| Camera not starting | Allow camera permission in browser |
| Model not trained error | Register students → capture faces → train first |
| Low recognition accuracy | Capture more images, ensure good lighting |

---

## 📊 FEATURES

- ✅ Secure admin login system
- ✅ Real-time webcam face detection (browser-based)
- ✅ Auto-capture 30 face samples per student
- ✅ One-click LBPH model training
- ✅ Live face recognition with bounding boxes
- ✅ Automatic attendance marking (no duplicates)
- ✅ Attendance log with search and date filter
- ✅ Student management (add / delete)
- ✅ Dashboard with live statistics

---

*Built with Python, OpenCV, Flask · LBPH Machine Learning Algorithm*
=======
# Face-attendence
>>>>>>> e2747d7f0a489744360fe290be035806cc5c9eee
