# Object Detection Course Projects

This repository contains a few small YOLOv8 practice projects for vehicle counting, people counting, and webcam/object detection demos.

## Project layout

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

## Why the files are organized this way

- `Project_1/` and `Project_2/` keep the main counting projects separate.
- `assets/masks/` stores mask images used to limit detection to a region of interest.
- `assets/graphics/` stores overlay PNG files used in the counting UI.
- `assets/videos/` stores local sample videos for testing.
- `models/` stores YOLO model weights such as `yolov8n.pt`.

The scripts now use relative paths, so the project can be cloned and run from another machine without changing `C:\...` file paths.

## Setup

Install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Run the main car counting project:

```powershell
python Project_1\car_counting.py
```

Run the people counting project:

```powershell
python Project_2\people_counting.py
```

## What to commit to GitHub

Good to commit:

- Python source files
- `requirements.txt`
- `README.md`
- mask images in `assets/masks/`
- overlay images in `assets/graphics/`

Usually better to keep out of Git:

- large sample videos in `assets/videos/`
- model weights in `models/`

That is why `.gitignore` excludes the video folder and `*.pt` model files by default.

## Files needed locally

To run the current examples locally, keep these files on your machine:

- `models/yolov8n.pt`
- `assets/videos/cars.mp4`
- `assets/videos/people.mp4`
- any other sample videos you want to test

## Important note before pushing

There is currently a nested Git repository inside `Project_1/.git`. If you want the whole course folder to become one GitHub repository, remove that nested `.git` folder first before doing a fresh `git init` at the project root.
