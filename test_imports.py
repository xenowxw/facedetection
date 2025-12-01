import cv2
print("OpenCV version:", cv2.__version__)
try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    print("LBPHFaceRecognizer created successfully")
except Exception as e:
    print("Error creating LBPHFaceRecognizer:", e)

import tkinter as tk
root = tk.Tk()
print("Tkinter root created")
root.destroy()
