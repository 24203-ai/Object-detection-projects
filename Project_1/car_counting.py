from pathlib import Path
import math

import cv2
import cvzone
import numpy as np
from ultralytics import YOLO

from github_sort import *

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# Video input
cap = cv2.VideoCapture(str(PROJECT_ROOT / "assets" / "videos" / "cars.mp4"))

# Load model
model = YOLO(str(PROJECT_ROOT / "models" / "yolov8n.pt"))

# COCO class names
classNames = [
    "person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", 
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", 
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", 
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", 
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", 
    "chair", "sofa", "pottedplant", "bed", "diningtable", "toilet", "tvmonitor", "laptop", 
    "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", 
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"
]

# Load mask
mask = cv2.imread(str(PROJECT_ROOT / "assets" / "masks" / "mask.png"))
if mask is None:
    print("Mask not found")
    exit()

# Tracker
tracker = Sort(max_age=20, min_hits=2, iou_threshold=0.3)

# Counting line
limits = [423, 297, 673, 297]
totalCount = []

while True:
    success, img = cap.read()
    if not success:
        break

    mask = cv2.resize(mask, (img.shape[1], img.shape[0]))
    imgRegion = cv2.bitwise_and(img, mask)

    imgGraphics = cv2.imread(
        str(PROJECT_ROOT / "assets" / "graphics" / "graphics.png"),
        cv2.IMREAD_UNCHANGED
    )
    img = cvzone.overlayPNG(img, imgGraphics, (0, 0))

    results = model(imgRegion, stream=True)
    detections = np.empty((0, 5))

    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            w, h = x2 - x1, y2 - y1

            conf = math.ceil((box.conf[0] * 100)) / 100
            cls = int(box.cls[0])
            currentClass = classNames[cls]

            # Filter vehicles
            if currentClass == "car" or currentClass == "truck" or currentClass == "bus" \
                or currentClass == "motorbike" and conf > 0.3:

                currentArray = np.array([x1, y1, x2, y2, conf])
                detections = np.vstack((detections, currentArray))

    resultTracker = tracker.update(detections)

    cv2.line(img, (limits[0], limits[1]), (limits[2], limits[3]), (0, 255, 0), 3)

    for result in resultTracker:
        x1, y1, x2, y2, id = result
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

        w, h = x2 - x1, y2 - y1

        cvzone.putTextRect(
            img, f'{id}', (max(0, x1), max(35, y1)),
            scale=1, thickness=2,
            colorT=(255, 255, 255),
            colorR=(0, 0, 255),
            offset=10
        )

        cx, cy = x1 + w // 2, y1 + h // 2
        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)

        # Count crossing
        if limits[0] < cx < limits[2] and limits[1] - 20 < cy < limits[1] + 20:
            id = int(id)
            if totalCount.count(id) == 0:
                totalCount.append(id)

        cvzone.putTextRect(
            img, f'Total Count: {len(totalCount)}',
            (50, 100), scale=2, thickness=2,
            colorT=(255, 255, 255),
            colorR=(0, 0, 0),
            offset=10
        )

    cv2.imshow("Webcam Feed", img)
    cv2.imshow("Region of Interest", imgRegion)

    cv2.waitKey(5)
