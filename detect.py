from ultralytics import YOLO
import cv2
import time

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("video.mp4")

if not cap.isOpened():
    print("Could not open video.mp4")
    raise SystemExit

# Setup to save the output video
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
out = cv2.VideoWriter("output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps_src, (w, h))

prev = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4, verbose=False)
    result = results[0]
    annotated = result.plot()

    # Count objects by name
    counts = {}
    for box in result.boxes:
        name = model.names[int(box.cls[0])]
        counts[name] = counts.get(name, 0) + 1

    # FPS
    now = time.time()
    fps = 1 / (now - prev)
    prev = now

    # Write FPS and counts on the video
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    y = 65
    for name, c in counts.items():
        cv2.putText(annotated, f"{name}: {c}", (10, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        y += 28

    out.write(annotated)
    cv2.imshow("Real-Time Object Detection", annotated)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("Done. Saved as output.mp4")