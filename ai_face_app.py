import cv2
from deepface import DeepFace
import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageTk
import threading

# --- Initialize main window ---
window = tk.Tk()
window.title("AI Face Detection and Expression Recognition")
window.geometry("900x700")
window.configure(bg="#202020")

# --- Labels ---
video_label = Label(window)
video_label.pack()

people_label = Label(window, text="People Detected: 0", font=("Helvetica", 14), fg="white", bg="#202020")
people_label.pack(pady=5)

expression_label = Label(window, text="Expression: None", font=("Helvetica", 14), fg="white", bg="#202020")
expression_label.pack(pady=5)

# --- Load Haarcascade for face detection ---
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

# --- Globals ---
cap = None
running = False

# --- Face detection + emotion function ---
def detect_faces():
    global running, cap
    while running:
        ret, frame = cap.read()
        if not ret:
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        people_label.config(text=f"People Detected: {len(faces)}")

        expression_text = "None"

        for (x, y, w, h) in faces:
            roi_color = frame[y:y+h, x:x+w]
            try:
                analysis = DeepFace.analyze(roi_color, actions=['emotion'], enforce_detection=False)
                expression_text = analysis[0]['dominant_emotion']
            except Exception as e:
                print("Emotion error:", e)
                expression_text = "Unknown"

            # Draw boxes and text
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0,255,0), 2)
            cv2.putText(frame, expression_text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        expression_label.config(text=f"Expression: {expression_text}")

        # Show frame in GUI
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        video_label.imgtk = imgtk
        video_label.configure(image=imgtk)

# --- Start detection ---
def start_detection():
    global cap, running
    cap = cv2.VideoCapture(0)
    running = True
    threading.Thread(target=detect_faces).start()

# --- Stop detection ---
def stop_detection():
    global running, cap
    running = False
    if cap:
        cap.release()

# --- Capture screenshot ---
def take_screenshot():
    if cap:
        ret, frame = cap.read()
        if ret:
            cv2.imwrite("screenshot.jpg", frame)
            print("📸 Screenshot saved as screenshot.jpg")

# --- Buttons ---
Button(window, text="Start Detection", command=start_detection, width=20, bg="#0078D7", fg="white").pack(pady=5)
Button(window, text="Stop Detection", command=stop_detection, width=20, bg="#E81123", fg="white").pack(pady=5)
Button(window, text="Take Screenshot", command=take_screenshot, width=20, bg="#107C10", fg="white").pack(pady=5)

window.mainloop()

# venv/Scripts/activate 
# pip install opencv-python deepface tkinter pillow

# python ai_face_app.py
