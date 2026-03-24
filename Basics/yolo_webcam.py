from pathlib import Path
import math

import cv2
import cvzone
from ultralytics import YOLO

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

cap=cv2.VideoCapture(0) # 0 for webcam, or provide a video file path if ia using 
#multiple web cam then we can use 1,2,3 etc

cap.set(3,640) # width
cap.set(4,480) # height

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
            #x1, y1, x2, y2 = box.xyxy[0]
            #x1, y1, x2, y2=int(x1), int(y1), int(x2), int(y2)
            #print(x1, y1, x2, y2)
            #cv2.rectangle(img, (x1, y1),(x2, y2), (255, 0, 255), 2) # Draw bounding box
            #cv2.putText(img, f'{box.cls[0]} {box.conf[0]:.2f}', (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
 #yeh upar wala bh same karta hai niche wala bhi same karta hai
 #but cvzone mein kya hai ki woh corner rectangle bana deta hai
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2=int(x1), int(y1), int(x2), int(y2)
            w,h=x2-x1,y2-y1
            cvzone.cornerRect(img,(x1,y1,w,h))


            #confidence score
            conf = math.ceil((box.conf[0] * 100))/100 # Confidence score
            print(conf)
            cvzone.putTextRect(img, f'{conf}',(max(0,x1),max(35,y1-20))) 

    cv2.imshow("Webcam Feed", img)
    cv2.waitKey(1) # wait for 1 ms to show the image


"""cvzone.cornerRect() Parameters:
Basic syntax:
cvzone.cornerRect(img, (x1,y1,w,h))
Customizable parameters:

l = Corner line length (default: 30)
t = Line thickness (default: 5)
rt = Corner rounding (default: 1)
colorR = Corner color (default: (255,0,255) - magenta)
colorC = Rectangle color (default: (0,255,0) - green)

Full syntax:
cvzone.cornerRect(img, (x1,y1,w,h), l=30, t=5, rt=1, colorR=(255,0,255), colorC=(0,255,0))
Color format: (B,G,R) - Blue, Green, Red values 0-255
Common customizations:

Red corners: colorR=(0,0,255)
Blue rectangle: colorC=(255,0,0)
Thick lines: t=8
Long corners: l=50
Thin corners: l=15

Example:
cvzone.cornerRect(img, (x1,y1,w,h), l=40, t=6, colorR=(0,255,255), colorC=(255,0,0))"""
