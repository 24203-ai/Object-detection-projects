# Object Detection Projects

This repository contains a few YOLOv8-based computer vision practice projects, including car counting, people counting, and basic webcam detection examples.

## Project Structure

```text
Object detection Course(1)/
  assets/
    graphics/
    masks/
    videos/
  models/
  Basics/
  Project_1/
  Project_2/
  requirements.txt
```

## Folder Guide

- `Project_1/` contains the car counting project.
- `Project_2/` contains the people counting project.
- `Basics/` contains beginner YOLOv8 detection examples.
- `assets/masks/` contains mask images used to limit detection to specific regions.
- `assets/graphics/` contains overlay graphics used in the counting interface.
- `assets/videos/` is used for local test videos.
- `models/` is used for YOLO model files such as `yolov8n.pt`.

All scripts use relative paths so the project can be cloned and run on another machine without editing hard-coded local file paths.

## Installation

Install the required Python packages:

```powershell
python -m pip install -r requirements.txt
```

## Running the Projects

Run the car counting project:

```powershell
python Project_1\car_counting.py
```

Run the people counting project:

```powershell
python Project_2\people_counting.py
```

## Included in This Repository

- Python source files
- `requirements.txt`
- `README.md`
- mask images in `assets/masks/`
- overlay images in `assets/graphics/`

## Not Included by Default

- large sample videos in `assets/videos/`
- YOLO model weights in `models/`

The `.gitignore` file excludes video files and `.pt` model files by default to keep the repository lightweight.

## Files Needed for Local Use

To run the current examples locally, make sure the following files are available:

- `models/yolov8n.pt`
- `assets/videos/cars.mp4`
- `assets/videos/people.mp4`
- any other sample videos you want to test
