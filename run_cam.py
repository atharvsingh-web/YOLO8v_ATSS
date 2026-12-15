import os
import cv2
from ultralytics import YOLO

# Load custom trained model if available; otherwise use base model
custom_weights = os.path.join("runs_human", "custom_train", "weights", "best.pt")

if os.path.exists(custom_weights):
    print(f"Loading custom trained model: {custom_weights}")
    model = YOLO(custom_weights)
else:
    print("Custom weights not found. Loading base yolov8n.pt...")
    model = YOLO("yolov8n.pt")

# Open default camera (0)
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\nCamera is live! Click on the video window and press 'q' to stop.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("Error: Could not read frame from webcam.")
        break

    # Detect humans in real time
    results = model.predict(source=frame, conf=0.45, verbose=False)

    # Draw bounding boxes and confidence scores
    annotated_frame = results[0].plot()

    cv2.imshow("YOLO Real-Time Human Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()