import cv2
import pyttsx3
from ultralytics import YOLO
import time

# Initialize text to speech
engine = pyttsx3.init()

def speak(text):
    engine.say(text)
    engine.runAndWait()

# Load YOLO model
model = YOLO("yolov8n.pt")

# Start camera
cap = cv2.VideoCapture(0)

last_speak_time = 0
speak_delay = 3   # seconds between voice alerts

print("AI Navigation System Started")

while True:

    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)

    for r in results:
        boxes = r.boxes

        for box in boxes:

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cls = int(box.cls[0])
            label = model.names[cls]

            # Draw box
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)

            # Show label
            cv2.putText(frame,label,(x1,y1-10),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,(0,255,0),2)

            current_time = time.time()

            if current_time - last_speak_time > speak_delay:

                if label == "person":
                    message = "Person detected. Please move aside"

                else:
                    message = "Obstacle detected. Move aside"

                print(message)
                speak(message)

                last_speak_time = current_time

    cv2.imshow("AI Navigation Camera", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()