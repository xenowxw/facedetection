# 🎯 Face Recognition System v2.0

Advanced real-time face recognition application with emotion detection, hand tracking, and sci-fi UI.

## ✨ Features

- **🎭 Face Recognition:** High-accuracy face detection and recognition
  - Minimum 2 photos required per person for recognition
  - Advanced LBPH algorithm with optimized parameters
  - Strict threshold to prevent false matches
  - Histogram equalization for better accuracy

- **😊 Emotion Detection:** Real-time emotion analysis using DeepFace AI
- **👋 Hand Tracking:** MediaPipe-based hand gesture detection
- **🧍 Pose Detection:** Full body pose estimation
- **👓 Glasses Detection:** Automatic glasses detection
- **📊 Demographics:** Age and gender estimation
- **🎨 Sci-Fi UI:** Neon light blue interface with scanning effects
- **📱 QR/Barcode Scanning:** Real-time QR and barcode detection
- **🎨 Color Detection:** Dominant color analysis
- **⚡ Motion Detection:** Background subtraction for motion tracking

## 🚀 Installation

### Requirements
- Python 3.9+
- macOS (tested on macOS 14+)
- Webcam

### Setup

1. **Clone the repository:**
   ```bash
   git clone <your-repo-url>
   cd facedetection
   ```

2. **Create virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

## 🎮 Usage

### Quick Start

```bash
./run.sh
```

Or manually:
```bash
source venv/bin/activate
python3 main.py
```

### Face Registration

1. **First Registration:**
   - When an unknown face is detected, a popup will appear
   - Select "New Registration"
   - Enter a unique name for the person
   - The face will be saved

2. **Add More Photos (Important!):**
   - For better recognition, each person needs **minimum 2 photos**
   - When the same person appears again, select "Existing Record"
   - Choose the person's name from the list
   - This adds another photo to improve accuracy

3. **Recognition:**
   - After 2+ photos are saved, the person will be recognized automatically
   - Recognized faces show in **neon light blue**
   - Unknown faces show in **red**

## ⚙️ Configuration

### Recognition Settings

- **Threshold:** 50 (very strict - prevents false matches)
- **Minimum Photos:** 2 per person (required for recognition)
- **LBPH Parameters:** Optimized for maximum accuracy

### UI Colors

- **Known Face:** Neon light blue `(200, 255, 255)`
- **Unknown Face:** Red `(0, 0, 255)`
- **Scanning Line:** Animated neon light blue

## 📁 Project Structure

```
facedetection/
├── main.py              # Main application
├── requirements.txt     # Dependencies
├── run.sh              # Quick launcher
├── run.command         # macOS double-click launcher
├── faces/              # Face database (not in git)
└── trainer.yml         # Trained model (not in git)
```

## 🔧 Troubleshooting

### "Everyone recognized as same person"
- Delete `trainer.yml` and `faces/` folder
- Re-register all people with different names
- Make sure each person has at least 2 photos

### "Recognition not working"
- Ensure good lighting
- Face the camera directly
- Add more photos (different angles) using "Existing Record"
- Check that each person has minimum 2 photos

### "Camera permission denied"
- System Preferences > Security & Privacy > Camera
- Allow Terminal/Python to access camera

### OpenCV errors
```bash
./fix_opencv.sh
```

### Dependency conflicts
```bash
./fix_dependencies.sh
```

## 🎨 Customization

### Change Recognition Threshold

Edit `main.py`:
```python
UNKNOWN_THRESHOLD = 50  # Lower = stricter (50 recommended)
```

### Change UI Colors

Edit `main.py` in `draw_scifi_ui()`:
```python
neon_light_blue = (200, 255, 255)  # BGR format
```

## 📝 Notes

- **Data Privacy:** Face data is stored locally in `faces/` folder
- **Git:** Face data is excluded from git (see `.gitignore`)
- **Performance:** First launch may take longer (AI models loading)
- **Accuracy:** Improves with more photos per person

## 🛠️ Development

### Reset All Data

```bash
rm -rf faces/ trainer.yml
```

### Test Recognition

1. Register 2+ people with 2+ photos each
2. Test recognition accuracy
3. Adjust threshold if needed

## 📄 License

[Your License Here]

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

---

**Made with ❤️ for accurate face recognition**
