import cv2
from ultralytics import YOLO
from datetime import datetime
import os

# Load YOLO model
model = YOLO("yolov8n.pt")

# Open webcam
cap = cv2.VideoCapture(0)

# Create folder for screenshots
if not os.path.exists("violations"):
    os.makedirs("violations")

violation_count = 0
cooldown = 0   # prevent continuous logging

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    mobile_detected = False

    for r in results:
        boxes = r.boxes
        for box in boxes:
            cls = int(box.cls[0])

            # 67 = Cell Phone
            if cls == 67:
                mobile_detected = True

    # If mobile detected
    if mobile_detected and cooldown == 0:
        violation_count += 1
        cooldown = 30   # wait 30 frames before next log

        # Save screenshot
        filename = f"violations/violation_{violation_count}.jpg"
        cv2.imwrite(filename, frame)

        # Log entry
        with open("logs.txt", "a") as f:
            f.write(f"{datetime.now()} - Mobile Detected - {filename}\n")

    if cooldown > 0:
        cooldown -= 1

    # Display alert text
    if mobile_detected:
        cv2.putText(frame, "ALERT: Mobile Detected!",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0, 0, 255), 3)

    # Show violation count
    cv2.putText(frame, f"Violations: {violation_count}",
                (50, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1, (255, 0, 0), 3)

    annotated_frame = results[0].plot()
    cv2.imshow("Exam Monitoring System", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
