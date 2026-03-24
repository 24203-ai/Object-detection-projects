from pathlib import Path
import math

import cv2
import cvzone
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

"""cap=cv2.VideoCapture(0) # 0 for webcam, or provide a video file path if ia using 
#multiple web cam then we can use 1,2,3 etc
cap.set(3,640) # width
cap.set(4,480) # height"""
cap = cv2.VideoCapture(str(PROJECT_ROOT / "assets" / "videos" / "bikes.mp4"))  # Use a sample video for testing

model = YOLO(str(PROJECT_ROOT / "models" / "yolov8n.pt"))  # Load the YOLOv8 model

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


while True:
    success, img = cap.read()
    results = model(img,stream=True) # Run prediction on the webcam feed
    for r in results:
        boxes=r.boxes
        for box in boxes:

            #bounding box
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2=int(x1), int(y1), int(x2), int(y2)
            #cv2.rectangle(img, (x1, y1),(x2, y2), (255, 0, 255), 2) # Draw bounding box
            w,h=x2-x1,y2-y1
            cvzone.cornerRect(img,(x1,y1,w,h))


            #confidence score
            conf = math.ceil((box.conf[0] * 100))/100 # Confidence score
            cvzone.putTextRect(img, f'{conf}',(max(0,x1),max(35,y1-20))) 
            

            #class name
            cls = int(box.cls[0])
            cv2.putText(img, f'{classNames[cls]} {conf}', (max(0,x1), max(35,y1)), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
    cv2.imshow("Webcam Feed", img)
    cv2.waitKey(1) # wait for 1 ms to show the image

"""cv2.putText() Parameters:
Basic syntax:
cv2.putText(img, text, (x,y), font, fontScale, color, thickness)
Required parameters:

img = Image to draw on
text = Text string to display
(x,y) = Position coordinates (tuple)
font = Font type
fontScale = Font size (float/int)
color = Text color (B,G,R)
thickness = Text thickness (int)

Common fonts:

cv2.FONT_HERSHEY_SIMPLEX
cv2.FONT_HERSHEY_PLAIN
cv2.FONT_HERSHEY_COMPLEX

Optional parameters:

lineType = Line type (default: cv2.LINE_8)
bottomLeftOrigin = Origin position (default: False)

Example:
cv2.putText(img, 'Hello', (50,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,0,0), 2)
Color format: (B,G,R) - Blue, Green, Red values 0-255
Font scale: 0.5 = small, 1 = normal, 2 = large
Thickness: 1 = thin, 2 = normal, 3 = thick"""

# When we are runnin these commands in terinal we are cpu for it thats why iys slower and when we are using
# #yolo version 8L it give us better results but it lags 
# so to stop it we download cuda core and cudnn and then we can use yolo version 8n
#  and it will run smoothly as its going to activate the gpu instead of cpu
# and we can use yolo version and it will run smoothly as its going to activate the gpu instead of cpu 
