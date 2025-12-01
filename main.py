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
UNKNOWN_THRESHOLD = 50  # LBPH: Lower is better. > 50 is likely unknown. (Çok katı threshold - üst düzey tanıma)

class FaceApp:
    def __init__(self):
        print("Initializing FaceApp...")
        # LBPH parametreleri optimize edildi - daha iyi tanıma için
        self.recognizer = cv2.face.LBPHFaceRecognizer_create(
            radius=1,           # Daha hassas
            neighbors=8,         # Daha fazla komşu
            grid_x=8,           # Daha fazla grid
            grid_y=8,           # Daha fazla grid
            threshold=50        # Katı threshold
        )
        self.face_cascade = cv2.CascadeClassifier(CASCADE_PATH)
        
        # Additional cascades
        self.eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
        print("Opening Camera...")
        self.cam = cv2.VideoCapture(0)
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
            # Fix TensorFlow __version__ issue for tensorflow-macos
            try:
                import tensorflow as tf
                if not hasattr(tf, '__version__'):
                    tf.__version__ = '2.15.0'  # Set version manually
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
        cv2.putText(img, f"EMOTION: {emotion.upper()}", (x + w + 10, y + y_offset), font, 0.4, (200, 200, 200), 1)
        if age:
            y_offset += 20
            cv2.putText(img, f"AGE: {age}", (x + w + 10, y + y_offset), font, 0.4, (200, 200, 200), 1)
        if gender:
            y_offset += 20
            cv2.putText(img, f"GENDER: {gender.upper()}", (x + w + 10, y + y_offset), font, 0.4, (200, 200, 200), 1)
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
        while True:
            ret, frame = self.cam.read()
            if not ret:
                print("Failed to grab frame")
                break
            
            frame_count += 1
            self.animation_offset += 5
            
            # Convert to RGB for MediaPipe
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # Color Detection (every 30 frames)
            if frame_count % 30 == 0:
                dominant_color = self.detect_dominant_color(frame)
                self.color_history.append(dominant_color)
            
            # Motion Detection
            mask = self.bg_subtractor.apply(frame)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
            motion_contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            motion_detected = any(cv2.contourArea(c) > 1000 for c in motion_contours)
            
            # QR/Barcode Detection
            if QR_AVAILABLE and frame_count % 20 == 0:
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
            
            # Pose Detection - DISABLED to avoid face region interference
            # (Pose landmarks can overlap with face, causing unwanted drawings)
            
            # Hand Tracking (excluding face regions)
            if MEDIAPIPE_AVAILABLE and self.hands:
                # Get face regions first to avoid drawing hands over faces
                face_regions = []
                temp_faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))
                for (fx, fy, fw, fh) in temp_faces:
                    face_regions.append((fx, fy, fw, fh))
                
                hand_results = self.hands.process(frame_rgb)
                if hand_results.multi_hand_landmarks:
                    h_frame, w_frame, c = frame.shape
                    for hand_landmarks in hand_results.multi_hand_landmarks:
                        # Check if hand wrist is in face region
                        wrist = hand_landmarks.landmark[0]
                        wx = int(wrist.x * w_frame)
                        wy = int(wrist.y * h_frame)
                        
                        in_face_region = False
                        for fx, fy, fw, fh in face_regions:
                            # Expand face region slightly to avoid nearby drawings
                            margin = 50
                            if fx - margin <= wx <= fx + fw + margin and fy - margin <= wy <= fy + fh + margin:
                                in_face_region = True
                                break
                        
                        # Only draw hand if not in face region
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

            # Face Detection
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))

            for (x, y, w, h) in faces:
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = frame[y:y+h, x:x+w]
                
                label = "UNKNOWN"
                confidence = 100
                
                try:
                    if self.names and len(self.names) > 0: 
                        # Histogram eşitleme ile daha iyi tanıma
                        roi_gray_enhanced = cv2.equalizeHist(roi_gray)
                        id_, confidence = self.recognizer.predict(roi_gray_enhanced)
                        
                        # Çok katı threshold - kimseyi birbirine benzetmesin
                        # Eğer sadece bir kişi varsa, threshold'u çok daha katı yap
                        if len(self.names) == 1:
                            threshold = 35  # Çok katı - tek kişi varsa
                        elif len(self.names) == 2:
                            threshold = 45  # Katı - 2 kişi varsa
                        else:
                            threshold = UNKNOWN_THRESHOLD  # Normal - 3+ kişi varsa
                        
                        if confidence < threshold:
                            name = self.names.get(id_, "UNKNOWN")
                            # Ekstra kontrol: confidence çok düşükse bile unknown göster
                            if confidence < 30:  # Çok yüksek güven gerekli
                                label = f"{name}"
                                self.unknown_counter = 0 
                            else:
                                label = "UNKNOWN"
                                self.unknown_counter += 1
                        else:
                            label = "UNKNOWN"
                            self.unknown_counter += 1
                    else:
                        label = "UNKNOWN"
                        self.unknown_counter += 1

                except Exception:
                    label = "UNKNOWN"
                    self.unknown_counter += 1

                # Emotion Detection
                if frame_count % 10 == 0 and not self.is_analyzing_emotion:
                    self.is_analyzing_emotion = True
                    roi_copy = roi_color.copy()
                    threading.Thread(target=self.analyze_emotion, args=(roi_copy,)).start()

                # Demographics Detection
                if frame_count % 30 == 0 and not self.is_analyzing_demo:
                    roi_copy = roi_color.copy()
                    threading.Thread(target=self.analyze_demographics, args=(roi_copy,)).start()

                # Glasses Detection
                glasses_info = self.detect_glasses_mask(roi_gray)

                # Draw Sci-Fi UI (KARE KORUNUYOR)
                # Neon açık mavi renk tanınan kişiler için (BGR format: 200,255,255 = neon açık mavi)
                neon_light_blue = (200, 255, 255)  # Neon açık mavi
                color = neon_light_blue if label != "UNKNOWN" else (0, 0, 255)  # Neon mavi = tanınan, Kırmızı = bilinmeyen
                self.draw_scifi_ui(frame, x, y, w, h, color, label, self.current_emotion, 
                                 self.current_age, self.current_gender, glasses_info)

                if label == "UNKNOWN" and self.unknown_counter > 30: 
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

            cv2.imshow('Face Recognition System v2.0', frame)

            k = cv2.waitKey(10) & 0xff
            if k == 27: # ESC
                break

        self.cam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = FaceApp()
    app.run()
