import cv2
import os
import numpy as np
from PIL import Image
import subprocess
import sys
import threading
import time
import random
from collections import deque

# Optional MediaPipe import
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False
    print("Warning: MediaPipe not available. Advanced features disabled.")

# Optional QR/Barcode
try:
    from pyzbar import pyzbar
    QR_AVAILABLE = True
except ImportError:
    QR_AVAILABLE = False
    print("Warning: pyzbar not available. QR/Barcode scanning disabled.")

# Constants
FACES_DIR = "faces"
TRAINER_FILE = "trainer.yml"
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
UNKNOWN_THRESHOLD = 70  # LBPH: Lower is better. > 70 is likely unknown. (Esnek threshold - farklı mesafelerde çalışır)

class FaceApp:
    def __init__(self):
        print("Initializing FaceApp...")
        # LBPH parametreleri optimize edildi - farklı mesafelerde çalışması için
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1,           # Hassas
            neighbors=8,         # Fazla komşu
            grid_x=8,           # Fazla grid
            grid_y=8,           # Fazla grid
            threshold=70        # Esnek threshold - farklı mesafelerde çalışır
        )
        self.face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        
        # Additional cascades
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
        print("Opening Camera...")
        self.cam = cv2.VideoCapture(0)
        # Optimize camera settings for performance
        self.cam.set(cv2.CAP_PROP_FRAME_WIDTH, 640)   # Lower resolution = faster
        self.cam.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cam.set(cv2.CAP_PROP_FPS, 30)            # Limit FPS
        self.cam.set(cv2.CAP_PROP_BUFFERSIZE, 1)      # Reduce buffer lag
        if not self.cam.isOpened():
            print("Error: Could not open video source.")
        else:
            print("Camera opened successfully.")
        
        # MediaPipe Initialization
        if MEDIAPIPE_AVAILABLE:
            # Hand Tracking
            self.mp_hands = mp.solutions.hands
            self.hands = self.mp_hands.Hands(
                max_num_hands=2,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
            self.mp_draw = mp.solutions.drawing_utils
            
            # Pose Detection
            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        else:
            self.hands = None
            self.mp_draw = None
            self.pose = None
        
        # Background Subtractor for Motion Detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)
        
        # Color Detection
        self.color_history = deque(maxlen=10)
        
        # Load trainer if exists
        self.names = {}
        self.load_trainer()
        
        self.unknown_counter = 0

        # Emotion Recognition State
        self.current_emotion = "Loading AI..."
        self.is_analyzing_emotion = False
        self.deepface_module = None
        
        # Demographics (Age/Gender)
        self.current_age = "Analyzing..."
        self.current_gender = "Analyzing..."
        self.is_analyzing_demo = False
        
        # Animation state
        self.animation_offset = 0
        
        # Start loading DeepFace in background
        threading.Thread(target=self.load_deepface, daemon=True).start()

    def load_deepface(self):
        try:
            print("Loading Emotion AI in background...")
            # Fix TensorFlow/Keras compatibility for DeepFace
            import os
            os.environ["TF_USE_LEGACY_KERAS"] = "1"
            
            try:
                import tensorflow as tf
                if not hasattr(tf, '__version__'):
                    tf.__version__ = '2.13.0'  # Set version manually
            except:
                pass
            
            from deepface import DeepFace
            self.deepface_module = DeepFace
            # Don't pre-load, just mark as available
            self.current_emotion = "Ready"
            print("Emotion AI Ready!")
        except Exception as e:
            print(f"Error loading DeepFace: {e}")
            self.current_emotion = "AI Error"
            self.deepface_module = None

    def load_trainer(self):
        if os.path.exists(TRAINER_FILE):
            try:
                self.recognizer.read(TRAINER_FILE)
                self.names = {}
                current_id = 0
                if os.path.exists(FACES_DIR):
                    for name in sorted(os.listdir(FACES_DIR)):
                        path = os.path.join(FACES_DIR, name)
                        if os.path.isdir(path):
                            self.names[current_id] = name
                            current_id += 1
                print("Trainer loaded.")
            except Exception as e:
                print(f"Error loading trainer: {e}")
        else:
            print("No trainer file found. Starting fresh.")

    def train_model(self):
        print("Training model...")
        faces = []
        ids = []
        
        current_id = 0
        if not os.path.exists(FACES_DIR):
            os.makedirs(FACES_DIR)
        
        # Kişi başına minimum 2 fotoğraf kontrolü
        person_photo_counts = {}
            
        for name in sorted(os.listdir(FACES_DIR)):
            person_dir = os.path.join(FACES_DIR, name)
            if not os.path.isdir(person_dir):
                continue
            
            # Fotoğraf sayısını say
            photo_count = len([f for f in os.listdir(person_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])
            person_photo_counts[name] = photo_count
            
            # Minimum 2 fotoğraf gerekli
            if photo_count < 2:
                print(f"⚠️  {name}: Sadece {photo_count} fotoğraf var. Minimum 2 fotoğraf gerekli. Tanıma yapılmayacak.")
                continue
                
            for filename in os.listdir(person_dir):
                if filename.endswith(('.jpg', '.png', '.jpeg')):
                    path = os.path.join(person_dir, filename)
                    try:
                        img = Image.open(path).convert('L')
                        # Yüzü normalize et - daha iyi tanıma için
                        img_numpy = np.array(img, 'uint8')
                        # Histogram eşitleme - kontrast iyileştirme
                        img_numpy = cv2.equalizeHist(img_numpy)
                        faces.append(img_numpy)
                        ids.append(current_id)
                    except Exception as e:
                        print(f"Could not read {path}: {e}")
            
            self.names[current_id] = name
            current_id += 1
            
        if faces:
            self.recognizer.train(faces, np.array(ids))
            self.recognizer.write(TRAINER_FILE)
            print(f"✅ Model trained with {len(faces)} faces from {len(self.names)} people.")
            # Fotoğraf sayılarını göster
            for name, count in person_photo_counts.items():
                if count >= 2:
                    print(f"   {name}: {count} photos - Ready")
                else:
                    print(f"   {name}: {count} photos - Need more (min 2)")
            return True
        else:
            print("No faces to train (minimum 2 photos per person required).")
            return False

    def save_face(self, face_img, name):
        person_dir = os.path.join(FACES_DIR, name)
        if not os.path.exists(person_dir):
            os.makedirs(person_dir)
        
        count = len(os.listdir(person_dir))
        filename = f"{name}_{count + 1}.jpg"
        cv2.imwrite(os.path.join(person_dir, filename), face_img)
        print(f"Saved {filename}")

    def analyze_emotion(self, face_roi_color):
        if not self.deepface_module:
            self.is_analyzing_emotion = False
            return

        try:
            if face_roi_color.shape[0] < 48 or face_roi_color.shape[1] < 48:
                self.is_analyzing_emotion = False
                return

            # Resize if too small
            if face_roi_color.shape[0] < 100 or face_roi_color.shape[1] < 100:
                face_roi_color = cv2.resize(face_roi_color, (100, 100))

            objs = self.deepface_module.analyze(
                img_path=face_roi_color, 
                actions=['emotion'], 
                enforce_detection=False,
                detector_backend='opencv',
                silent=True
            )
            
            if objs and isinstance(objs, list) and len(objs) > 0:
                if 'dominant_emotion' in objs[0]:
                    self.current_emotion = objs[0]['dominant_emotion']
                else:
                    self.current_emotion = "Unknown"
            else:
                self.current_emotion = "Analyzing..."
            
        except Exception as e:
            print(f"Emotion analysis error: {e}")
            self.current_emotion = "Error"
        finally:
            self.is_analyzing_emotion = False

    def analyze_demographics(self, face_roi_color):
        if not self.deepface_module or self.is_analyzing_demo:
            return

        try:
            if face_roi_color.shape[0] < 48 or face_roi_color.shape[1] < 48:
                self.is_analyzing_demo = False
                return

            # Resize if too small
            if face_roi_color.shape[0] < 100 or face_roi_color.shape[1] < 100:
                face_roi_color = cv2.resize(face_roi_color, (100, 100))

            self.is_analyzing_demo = True
            objs = self.deepface_module.analyze(
                img_path=face_roi_color, 
                actions=['age', 'gender'], 
                enforce_detection=False,
                detector_backend='opencv',
                silent=True
            )
            
            if objs and isinstance(objs, list) and len(objs) > 0:
                if 'age' in objs[0]:
                    self.current_age = str(int(objs[0]['age']))
                if 'dominant_gender' in objs[0]:
                    self.current_gender = objs[0]['dominant_gender']
            
        except Exception as e:
            print(f"Demographics analysis error: {e}")
            self.current_age = "N/A"
            self.current_gender = "N/A"
        finally:
            self.is_analyzing_demo = False

    def is_real_face(self, gray_roi, x, y, w, h):
        """
        Gerçek bir yüz mü kontrol et - perde, duvar gibi şeyleri filtrele
        """
        # 1. Göz algılama kontrolü - gerçek yüzlerde göz olmalı
        eyes = self.eye_cascade.detectMultiScale(gray_roi, scaleFactor=1.1, minNeighbors=3, minSize=(10, 10))
        
        # En az 1 göz bulunmalı (gözlük varsa 2 göz, yoksa da 1-2 göz)
        if len(eyes) == 0:
            return False
        
        # 2. Yüz oran kontrolü - insan yüzü belirli oranlara sahiptir
        # Genişlik/yükseklik oranı genelde 0.6-0.8 arası
        aspect_ratio = w / h if h > 0 else 0
        if aspect_ratio < 0.5 or aspect_ratio > 1.2:
            return False  # Çok dar veya çok geniş - muhtemelen yüz değil
        
        # 3. Göz pozisyon kontrolü - gözler yüzün üst yarısında olmalı
        valid_eyes = 0
        for (ex, ey, ew, eh) in eyes:
            # Göz yüzün üst %60'ında olmalı
            eye_y_ratio = ey / h if h > 0 else 1
            if eye_y_ratio < 0.6:
                valid_eyes += 1
        
        # En az 1 geçerli göz olmalı
        if valid_eyes == 0:
            return False
        
        # 4. Yüz boyutu kontrolü - çok küçük veya çok büyük değil
        face_area = w * h
        if face_area < 400:  # Çok küçük (20x20)
            return False
        if face_area > 250000:  # Çok büyük (500x500)
            return False
        
        # 5. Yüz merkezi kontrolü - gözler yüzün ortasında olmalı
        if len(eyes) >= 2:
            # İki göz arası mesafe kontrolü
            eye1_x = eyes[0][0] + eyes[0][2] // 2
            eye2_x = eyes[1][0] + eyes[1][2] // 2
            eye_distance = abs(eye1_x - eye2_x)
            # Gözler arası mesafe yüz genişliğinin %20-50'si arasında olmalı
            if eye_distance < w * 0.15 or eye_distance > w * 0.6:
                return False
        
        return True  # Tüm kontroller geçti - gerçek yüz
    
    def detect_glasses_mask(self, gray_roi):
        # Simple detection: look for rectangular patterns or eye region analysis
        eyes = self.eye_cascade.detectMultiScale(gray_roi, scaleFactor=1.1, minNeighbors=3)
        
        # If eyes detected, might have glasses (or not)
        # Very basic heuristic
        if len(eyes) >= 2:
            return "Glasses: Possible"
        return "Glasses: None"

    def detect_dominant_color(self, frame):
        # Resize for faster processing
        small = cv2.resize(frame, (100, 100))
        pixels = small.reshape(-1, 3)
        
        # K-means clustering (simplified: just find most common color)
        # Actually, simpler: histogram
        hist_b = cv2.calcHist([small], [0], None, [256], [0, 256])
        hist_g = cv2.calcHist([small], [1], None, [256], [0, 256])
        hist_r = cv2.calcHist([small], [2], None, [256], [0, 256])
        
        b = np.argmax(hist_b)
        g = np.argmax(hist_g)
        r = np.argmax(hist_r)
        
        # Color name approximation
        if r > 200 and g > 200 and b > 200:
            return "WHITE"
        elif r < 50 and g < 50 and b < 50:
            return "BLACK"
        elif r > g and r > b:
            return "RED"
        elif g > r and g > b:
            return "GREEN"
        elif b > r and b > g:
            return "BLUE"
        else:
            return f"RGB({r},{g},{b})"

    def run_applescript(self, script):
        try:
            result = subprocess.run(
                ['osascript', '-e', script], 
                capture_output=True, 
                text=True,
                check=True
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError as e:
            return None

    def ask_choice(self, title, message, buttons):
        btns_str = ", ".join([f'"{b}"' for b in buttons])
        script = f'display dialog "{message}" with title "{title}" buttons {{{btns_str}}} default button {len(buttons)}'
        res = self.run_applescript(script)
        if res:
            return res.split(":")[-1]
        return None

    def ask_string(self, title, message):
        script = f'display dialog "{message}" with title "{title}" default answer ""'
        res = self.run_applescript(script)
        if res:
            if "text returned:" in res:
                return res.split("text returned:")[1]
        return None
    
    def ask_list_selection(self, title, message, options):
        opts_str = ", ".join([f'"{o}"' for o in options])
        script = f'choose from list {{{opts_str}}} with title "{title}" with prompt "{message}"'
        res = self.run_applescript(script)
        if res == "false":
            return None
        return res

    def show_alert(self, message):
        script = f'display alert "{message}"'
        self.run_applescript(script)
    
    def draw_scifi_ui(self, img, x, y, w, h, color, label, emotion, age="", gender="", glasses=""):
        # Corners (KARE - KORUNUYOR)
        line_len = int(w / 4)
        thickness = 2
        
        # Top-Left
        cv2.line(img, (x, y), (x + line_len, y), color, thickness)
        cv2.line(img, (x, y), (x, y + line_len), color, thickness)
        
        # Top-Right
        cv2.line(img, (x + w, y), (x + w - line_len, y), color, thickness)
        cv2.line(img, (x + w, y), (x + w, y + line_len), color, thickness)
        
        # Bottom-Left
        cv2.line(img, (x, y + h), (x + line_len, y + h), color, thickness)
        cv2.line(img, (x, y + h), (x, y + h - line_len), color, thickness)
        
        # Bottom-Right
        cv2.line(img, (x + w, y + h), (x + w - line_len, y + h), color, thickness)
        cv2.line(img, (x + w, y + h), (x + w, y + h - line_len), color, thickness)
        
        # Center Crosshair
        cx, cy = x + w//2, y + h//2
        cv2.line(img, (cx - 10, cy), (cx + 10, cy), color, 1)
        cv2.line(img, (cx, cy - 10), (cx, cy + 10), color, 1)
        
        # Animated Scanning Line (Neon açık mavi)
        scan_y = y + (self.animation_offset % h)
        neon_scan_color = (200, 255, 255) if color != (0, 0, 255) else (0, 0, 255)  # Neon mavi tarama, kırmızı bilinmeyen için
        cv2.line(img, (x, scan_y), (x + w, scan_y), neon_scan_color, 1)
        
        # Data Text
        font = cv2.FONT_HERSHEY_SIMPLEX
        y_offset = 20
        cv2.putText(img, f"ID: {label}", (x + w + 10, y + y_offset), font, 0.6, color, 1)
        y_offset += 25
        # Açık yeşil renk (BGR format: 0, 255, 150)
        light_green = (0, 255, 150)
        cv2.putText(img, f"EMOTION: {emotion.upper()}", (x + w + 10, y + y_offset), font, 0.4, light_green, 1)
        if age:
            y_offset += 20
            cv2.putText(img, f"AGE: {age}", (x + w + 10, y + y_offset), font, 0.4, light_green, 1)
        if gender:
            y_offset += 20
            cv2.putText(img, f"GENDER: {gender.upper()}", (x + w + 10, y + y_offset), font, 0.4, light_green, 1)
        if glasses:
            y_offset += 20
            cv2.putText(img, f"{glasses}", (x + w + 10, y + y_offset), font, 0.4, (200, 200, 200), 1)
        
        rand_val = random.randint(1000, 9999)
        y_offset += 20
        cv2.putText(img, f"DATA: {rand_val}", (x + w + 10, y + y_offset), font, 0.4, (200, 200, 200), 1)

    def detect_gesture(self, hand_landmarks):
        wrist = hand_landmarks.landmark[0]
        
        def dist(p1, p2):
            return ((p1.x - p2.x)**2 + (p1.y - p2.y)**2)**0.5
            
        fingers_open = []
        fingers_open.append(dist(hand_landmarks.landmark[8], wrist) > dist(hand_landmarks.landmark[5], wrist) * 1.5)
        fingers_open.append(dist(hand_landmarks.landmark[12], wrist) > dist(hand_landmarks.landmark[9], wrist) * 1.5)
        fingers_open.append(dist(hand_landmarks.landmark[16], wrist) > dist(hand_landmarks.landmark[13], wrist) * 1.5)
        fingers_open.append(dist(hand_landmarks.landmark[20], wrist) > dist(hand_landmarks.landmark[17], wrist) * 1.5)
        
        if not any(fingers_open):
            return "FIST"
        elif all(fingers_open):
            return "OPEN HAND"
        else:
            return "HAND"

    def handle_unknown(self, face_img):
        self.unknown_counter = -50

        choice = self.ask_choice(
            "Unknown Lifeform Detected", 
            "Identity not confirmed. Initiate registration protocol?", 
            ["Ignore", "Existing Record", "New Registration"]
        )
        
        if choice == "New Registration":
            name = self.ask_string("New Registration", "Enter Subject ID:")
            if name:
                self.save_face(face_img, name)
                self.train_model()
                
        elif choice == "Existing Record":
            existing_names = sorted([d for d in os.listdir(FACES_DIR) if os.path.isdir(os.path.join(FACES_DIR, d))])
            if not existing_names:
                self.show_alert("Database empty.")
            else:
                selected_name = self.ask_list_selection("Select Identity", "Match with existing record:", existing_names)
                if selected_name:
                    self.save_face(face_img, selected_name)
                    self.train_model()

    def run(self):
        frame_count = 0
        motion_detected = False  # Cache motion detection
        last_hand_frame = 0
        last_motion_frame = 0
        self._last_faces = []  # Initialize face cache
        self._last_label = {}   # Initialize label cache
        self._last_glasses = {} # Initialize glasses cache
        
        while True:
            ret, frame = self.cam.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            frame_count += 1
            self.animation_offset += 5
            
            # Skip frames for better performance (process every 2nd frame)
            process_frame = (frame_count % 2 == 0)
            
            # Convert to grayscale (always needed for face detection)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Color Detection (every 60 frames - less frequent)
            if frame_count % 60 == 0:
                dominant_color = self.detect_dominant_color(frame)
                self.color_history.append(dominant_color)
            
            # Motion Detection (every 10 frames - less frequent)
            if frame_count - last_motion_frame >= 10:
                mask = self.bg_subtractor.apply(frame)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
                motion_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                motion_detected = any(cv2.contourArea(c) > 1000 for c in motion_contours)
                last_motion_frame = frame_count
            
            # QR/Barcode Detection (every 30 frames - less frequent)
            if QR_AVAILABLE and frame_count % 30 == 0:
                barcodes = pyzbar.decode(frame)
                for barcode in barcodes:
                    barcode_data = barcode.data.decode('utf-8')
                    barcode_type = barcode.type
                    points = barcode.polygon
                    if len(points) == 4:
                        pts = np.array([(p.x, p.y) for p in points], dtype=np.int32)
                        cv2.polylines(frame, [pts], True, (255, 0, 255), 2)
                        cv2.putText(frame, f"{barcode_type}: {barcode_data}", 
                                  (pts[0][0], pts[0][1] - 10), 
                                  cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            
            # Hand Tracking (every 5 frames - much less frequent for performance)
            if MEDIAPIPE_AVAILABLE and self.hands and (frame_count - last_hand_frame >= 5):
                # Convert to RGB only when needed
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
                # Quick face detection for hand exclusion (simplified)
                temp_faces = self.face_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.2, 
                    minNeighbors=4, 
                    minSize=(40, 40)
                )
                face_regions = [(fx, fy, fw, fh) for (fx, fy, fw, fh) in temp_faces]
                
                hand_results = self.hands.process(frame_rgb)
                if hand_results.multi_hand_landmarks:
                    h_frame, w_frame, c = frame.shape
                    for hand_landmarks in hand_results.multi_hand_landmarks:
                        wrist = hand_landmarks.landmark[0]
                        wx = int(wrist.x * w_frame)
                        wy = int(wrist.y * h_frame)
                        
                        in_face_region = False
                        for fx, fy, fw, fh in face_regions:
                            margin = 50
                            if fx - margin <= wx <= fx + fw + margin and fy - margin <= wy <= fy + fh + margin:
                                in_face_region = True
                                break
                        
                        if not in_face_region:
                            self.mp_draw.draw_landmarks(
                                frame, 
                                hand_landmarks, 
                                self.mp_hands.HAND_CONNECTIONS,
                                self.mp_draw.DrawingSpec(color=(0, 255, 255), thickness=2, circle_radius=2),
                                self.mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=2)
                            )
                            
                            gesture = self.detect_gesture(hand_landmarks)
                            cv2.putText(frame, f"DETECTED: {gesture}", (wx - 50, wy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                last_hand_frame = frame_count

            # Optimized Face Detection - Single pass with better parameters
            if process_frame:
                faces = self.face_cascade.detectMultiScale(
                    gray, 
                    scaleFactor=1.2,      # Balanced sensitivity
                    minNeighbors=5,        # Good balance
                    minSize=(40, 40),      # Reasonable minimum
                    maxSize=(400, 400)     # Reasonable maximum
                )
                
                # Simple deduplication (only if multiple faces)
                if len(faces) > 1:
                    faces_clean = []
                    for i, (x1, y1, w1, h1) in enumerate(faces):
                        is_duplicate = False
                        for j, (x2, y2, w2, h2) in enumerate(faces):
                            if i != j:
                                cx1, cy1 = x1 + w1//2, y1 + h1//2
                                cx2, cy2 = x2 + w2//2, y2 + h2//2
                                distance = ((cx1-cx2)**2 + (cy1-cy2)**2)**0.5
                                if distance < min(w1, h1, w2, h2) * 0.5:
                                    if w1*h1 < w2*h2:
                                        is_duplicate = True
                                        break
                        if not is_duplicate:
                            faces_clean.append((x1, y1, w1, h1))
                    faces = faces_clean if faces_clean else faces
            else:
                # Use previous frame's faces (skip detection this frame)
                faces = self._last_faces

            # Cache faces for next frame
            self._last_faces = faces
            
            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = frame[y:y+h, x:x+w]
                
                # Gerçek yüz kontrolü - perde, duvar gibi şeyleri filtrele (only on processed frames)
                if process_frame and not self.is_real_face(roi_gray, x, y, w, h):
                    continue  # Gerçek yüz değil, atla
                
                label = "UNKNOWN"
                confidence = 100
                
                # Face recognition (only on processed frames)
                if process_frame:
                    try:
                        if self.names and len(self.names) > 0: 
                            # Histogram eşitleme ile daha iyi tanıma
                            roi_gray_enhanced = cv2.equalizeHist(roi_gray)
                            id_, confidence = self.recognizer.predict(roi_gray_enhanced)
                            
                            # Esnek threshold - farklı mesafelerde çalışır
                            if len(self.names) == 1:
                                threshold = 60
                            elif len(self.names) == 2:
                                threshold = 65
                            else:
                                threshold = UNKNOWN_THRESHOLD
                            
                            if confidence < threshold:
                                name = self.names.get(id_, "UNKNOWN")
                                label = f"{name}"
                                self.unknown_counter = 0
                            else:
                                label = "UNKNOWN"
                                self.unknown_counter += 1
                        else:
                            label = "UNKNOWN"
                            self.unknown_counter += 1

                    except Exception:
                        label = "UNKNOWN"
                        self.unknown_counter += 1
                else:
                    # Use cached label from previous frame
                    label = self._last_label.get((x, y, w, h), "UNKNOWN")

                # Emotion Detection (less frequent - every 15 frames)
                if frame_count % 15 == 0 and not self.is_analyzing_emotion and process_frame:
                    self.is_analyzing_emotion = True
                    roi_copy = roi_color.copy()
                    threading.Thread(target=self.analyze_emotion, args=(roi_copy,)).start()

                # Demographics Detection (less frequent - every 45 frames)
                if frame_count % 45 == 0 and not self.is_analyzing_demo and process_frame:
                    roi_copy = roi_color.copy()
                    threading.Thread(target=self.analyze_demographics, args=(roi_copy,)).start()

                # Glasses Detection (only on processed frames, less frequent)
                glasses_info = ""
                if process_frame and frame_count % 20 == 0:
                    glasses_info = self.detect_glasses_mask(roi_gray)
                else:
                    glasses_info = self._last_glasses.get((x, y, w, h), "")

                # Draw Sci-Fi UI (always draw for smooth display)
                neon_light_blue = (200, 255, 255)
                color = neon_light_blue if label != "UNKNOWN" else (0, 0, 255)
                self.draw_scifi_ui(frame, x, y, w, h, color, label, self.current_emotion, 
                                 self.current_age, self.current_gender, glasses_info)

                # Cache label and glasses for next frame
                self._last_label[(x, y, w, h)] = label
                self._last_glasses[(x, y, w, h)] = glasses_info

                if label == "UNKNOWN" and self.unknown_counter > 30 and process_frame: 
                    self.handle_unknown(roi_gray)
                    break 

            # Display Info Overlay
            info_y = 10
            cv2.putText(frame, f"MOTION: {'YES' if motion_detected else 'NO'}", (10, info_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            info_y += 20
            if self.color_history:
                cv2.putText(frame, f"COLOR: {self.color_history[-1]}", (10, info_y), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            # En alta yazar ekle - Fedai Arda Güçman Tarafından Kodlanmıştır
            h_frame, w_frame = frame.shape[:2]
            light_green = (0, 255, 150)  # Açık yeşil (BGR)
            credit_text = "Fedai Arda Güçman Tarafından Kodlanmıştır"
            font_scale = 0.4
            font_thickness = 1
            (text_width, text_height), baseline = cv2.getTextSize(credit_text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thickness)
            text_x = (w_frame - text_width) // 2  # Ortala
            text_y = h_frame - 10  # En alttan 10 piksel yukarı
            cv2.putText(frame, credit_text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, font_scale, light_green, font_thickness)
            
            cv2.imshow('Face Recognition System v2.0', frame)

            # Faster key check (1ms wait)
            k = cv2.waitKey(1) & 0xff
            if k == 27: # ESC
                break

        self.cam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = FaceApp()
    app.run()
