from pathlib import Path

import cv2
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# Load the YOLOv8 model
model = YOLO(str(PROJECT_ROOT / "models" / "yolov8n.pt"))  # Using the local repo model file
# sahi nhi tha jada lekin jese hi mene yolo8l kiya toh sahi ho gaya
# aur yolo8n mein bicyle nhi thi lekin yolo 8l mein hia uar toh IoU 
# bhi badh gaya


# Run prediction
results = model(str(PROJECT_ROOT / "assets" / "videos" / "cars.mp4"))  # Example input from this repo

# Get the result image with bounding boxes
annotated_frame = results[0].plot()

# Show the image
cv2.imshow("YOLO Detection", annotated_frame)

# ❗ Keeps the image open until YOU press any key
cv2.waitKey(0)
cv2.destroyAllWindows()


