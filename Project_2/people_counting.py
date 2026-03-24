# Import necessary libraries
from pathlib import Path
import math  # For mathematical operations like ceiling function

import cv2  # OpenCV for computer vision operations
import cvzone  # Helper library for OpenCV with additional functionalities
import numpy as np  # For numerical operations and array handling
from ultralytics import YOLO  # YOLOv8 object detection model

from github_sort import *  # Import SORT tracking algorithm (Simple Online and Realtime Tracking)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

# Initialize video capture from a video file
cap = cv2.VideoCapture(str(PROJECT_ROOT / "assets" / "videos" / "people.mp4"))
# This creates a VideoCapture object to read frames from the specified video file

# Load the YOLOv8 nano model for object detection
model = YOLO(str(PROJECT_ROOT / "models" / "yolov8n.pt"))
# yolov8n.pt is the smallest and fastest YOLO model, good for real-time applications

# Define all 80 COCO dataset class names that YOLO can detect
classNames = ["person", "bicycle", "car", "motorbike", "aeroplane", "bus", "train", "truck", "boat",
              "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
              "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
              "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
              "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
              "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
              "carrot", "hot dog", "pizza", "donut", "cake", "chair", "sofa", "pottedplant", "bed",
              "diningtable", "toilet", "tvmonitor", "laptop", "mouse", "remote", "keyboard", "cell phone",
              "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors",
              "teddy bear", "hair drier", "toothbrush"
              ]
# These correspond to the 80 classes in the COCO dataset, indexed from 0-79

# Load a mask image to define the region of interest for detection
mask = cv2.imread(str(PROJECT_ROOT / "assets" / "masks" / "mask-1.png"))
# Mask helps focus detection only on specific areas (like a road or pathway)

# Initialize SORT tracker for multi-object tracking
tracker = Sort(max_age=20, min_hits=3, iou_threshold=0.3)
# max_age=20: Keep track of objects for 20 frames even if not detected
# min_hits=3: Object must be detected in 3 consecutive frames to be considered valid
# iou_threshold=0.3: Intersection over Union threshold for matching detections

# Define counting lines coordinates [x1, y1, x2, y2]
limitsUp = [103, 161, 296, 161]  # Upper counting line (horizontal line)
limitsDown = [527, 489, 735, 489]  # Lower counting line (horizontal line)
# These lines act as virtual gates to count people crossing

# Initialize lists to store unique IDs of people who crossed each line
totalCountUp = []    # Store IDs of people who crossed the upper line
totalCountDown = []  # Store IDs of people who crossed the lower line

# Main processing loop - continues until video ends
while True:
    success, img = cap.read()  # Read the next frame from video
    # success: boolean indicating if frame was read successfully
    # img: the actual frame/image data
    
    if not success:  # Check if frame reading failed (end of video or error)
        break  # Exit the loop if no more frames or error occurred

    # Resize mask to match current frame dimensions
    mask = cv2.resize(mask, (img.shape[1], img.shape[0]))
    # img.shape[1] = width, img.shape[0] = height
    # This ensures mask and frame have same dimensions for bitwise operations
    
    # Apply mask to create region of interest
    imgRegion = cv2.bitwise_and(img, mask)
    # Bitwise AND operation: keeps only the pixels where mask is white
    # This focuses detection only on the masked area

    # Load and overlay graphics/UI elements on the image
    imgGraphics = cv2.imread(str(PROJECT_ROOT / "assets" / "graphics" / "graphics-1.png"), cv2.IMREAD_UNCHANGED)
    # IMREAD_UNCHANGED preserves alpha channel for transparency
    
    img = cvzone.overlayPNG(img, imgGraphics, (730, 260))
    # Overlay the graphics image at position (730, 260) on the main image
    # This adds UI elements like counter displays
    
    # Run YOLO detection on the masked region
    results = model(imgRegion, stream=True)
    # stream=True enables generator mode for memory efficiency
    # Detection is performed only on the masked area to improve performance

    # Initialize empty array to store detection data
    detections = np.empty((0, 5))
    # Shape (0, 5): initially empty, will store [x1, y1, x2, y2, confidence] for each detection

    # Process each detection result
    for r in results:  # Iterate through detection results
        boxes = r.boxes  # Get bounding boxes from results
        
        for box in boxes:  # Process each detected bounding box
            # Extract bounding box coordinates
            x1, y1, x2, y2 = box.xyxy[0]  # Get coordinates in xyxy format
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)  # Convert to integers
            # (x1,y1) = top-left corner, (x2,y2) = bottom-right corner
            
            # Calculate width and height of bounding box
            w, h = x2 - x1, y2 - y1

            # Get confidence score and round to 2 decimal places
            conf = math.ceil((box.conf[0] * 100)) / 100
            # math.ceil rounds up, multiplying by 100 then dividing gives 2 decimal places
            
            # Get class ID and convert to class name
            cls = int(box.cls[0])  # Get class index
            currentClass = classNames[cls]  # Convert index to class name

            # Filter for person detections with confidence > 0.3
            if currentClass == "person" and conf > 0.3:
                # Only process person detections with sufficient confidence
                
                # Commented code below would draw bounding boxes and labels:
                # cvzone.putTextRect(img, f'{currentClass} {conf}', (max(0, x1), max(35, y1)),
                #                    scale=0.6, thickness=1, offset=3)
                # cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=5)
                
                # Create array with detection data for tracking
                currentArray = np.array([x1, y1, x2, y2, conf])
                # Format required by SORT tracker: [x1, y1, x2, y2, confidence]
                
                # Add current detection to detections array
                detections = np.vstack((detections, currentArray))
                # vstack vertically stacks arrays (adds new row)

    # Update tracker with current frame detections
    resultsTracker = tracker.update(detections)
    # SORT algorithm matches detections to existing tracks and assigns IDs
    # Returns array with [x1, y1, x2, y2, track_id] for each tracked object

    # Draw counting lines on the image
    cv2.line(img, (limitsUp[0], limitsUp[1]), (limitsUp[2], limitsUp[3]), (0, 0, 255), 5)
    # Draw upper counting line in red color, thickness=5
    cv2.line(img, (limitsDown[0], limitsDown[1]), (limitsDown[2], limitsDown[3]), (0, 0, 255), 5)
    # Draw lower counting line in red color, thickness=5
    # Color format is BGR: (0, 0, 255) = red

    # Process each tracked object
    for result in resultsTracker:
        x1, y1, x2, y2, id = result  # Extract coordinates and tracking ID
        x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)  # Convert to integers
        print(result)  # Print tracking result for debugging
        
        # Calculate dimensions
        w, h = x2 - x1, y2 - y1  # Width and height of bounding box
        
        # Draw bounding box with rounded corners
        cvzone.cornerRect(img, (x1, y1, w, h), l=9, rt=2, colorR=(255, 0, 255))
        # l=9: corner line length, rt=2: corner thickness, colorR: magenta color
        
        # Draw tracking ID label
        cvzone.putTextRect(img, f' {int(id)}', (max(0, x1), max(35, y1)),
                           scale=2, thickness=3, offset=10)
        # Display track ID above bounding box with specified styling

        # Calculate center point of bounding box
        cx, cy = x1 + w // 2, y1 + h // 2  # Center coordinates
        # // is integer division to get pixel coordinates
        
        # Draw center point
        cv2.circle(img, (cx, cy), 5, (255, 0, 255), cv2.FILLED)
        # Draw filled magenta circle at center point, radius=5

        # Check if person crosses upper counting line
        if limitsUp[0] < cx < limitsUp[2] and limitsUp[1] - 15 < cy < limitsUp[1] + 15:
            # Check if center x is between line's x coordinates
            # Check if center y is within 15 pixels of line's y coordinate (tolerance zone)
            
            if totalCountUp.count(id) == 0:  # Check if this ID hasn't been counted yet
                totalCountUp.append(id)  # Add ID to upper count list
                # Change line color to green when person crosses
                cv2.line(img, (limitsUp[0], limitsUp[1]), (limitsUp[2], limitsUp[3]), (0, 255, 0), 5)

        # Check if person crosses lower counting line
        if limitsDown[0] < cx < limitsDown[2] and limitsDown[1] - 15 < cy < limitsDown[1] + 15:
            # Same logic as upper line but for lower counting line
            
            if totalCountDown.count(id) == 0:  # Check if this ID hasn't been counted yet
                totalCountDown.append(id)  # Add ID to lower count list
                # Change line color to green when person crosses
                cv2.line(img, (limitsDown[0], limitsDown[1]), (limitsDown[2], limitsDown[3]), (0, 255, 0), 5)
    
    # Display count numbers on the image
    # Display upper count at position (929, 345)
    cv2.putText(img, str(len(totalCountUp)), (929, 345), cv2.FONT_HERSHEY_PLAIN, 5, (139, 195, 75), 7)
    # Parameters: image, text, position, font, scale, color(green), thickness
    
    # Display lower count at position (1191, 345)
    cv2.putText(img, str(len(totalCountDown)), (1191, 345), cv2.FONT_HERSHEY_PLAIN, 5, (50, 50, 230), 7)
    # Parameters: image, text, position, font, scale, color(reddish), thickness

    # Display the processed frame
    cv2.imshow("Image", img)  # Show main image with all annotations
    # cv2.imshow("ImageRegion", imgRegion)  # Commented: would show masked region
    
    # Wait for key press (1ms timeout)
    cv2.waitKey(1)  # Small delay to control frame rate and allow window updates
    # If user presses any key during this time, the program continues
    # Without this, the window wouldn't update properly
