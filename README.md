# Highlights
<img width="640" height="360" alt="image" src="https://github.com/user-attachments/assets/7151ee40-bdab-4b08-9488-9268f6a2bd43" />


# About 
This project detects and tracks the shuttlecock during a badminton match playback, analyzes its motion to spot when it lands and where is lands, and uses this to call whether it is **IN** or **OUT** of bounds at the end of a play. 

It uses a custom **YOLO11** object detection model (`best.pt`) trained on a public dataset of shuttlecocks in a similar game situation to locate the shuttlecock across video frames, combined with **OpenCV** for court-line edge/Hough visualization, polygon boundary checks, and also motion/stillness tracking. When a landing is detected, the script overlays the call on screen and holds it for a short window, before saving the final frame to `finalrender.jpg`. 

# Learning Overview
## Initial Objectives
## Challenges

# Installation Instructions
This project manages its environment with **Pixi** (`.pixi` environment in **VS Code**). 

### 1. Install Pixi
- **macOS/Linux:** `curl -fsSL https://pixi.sh/install.sh | sh`
- **Windows (Powershell):** `winget install prefix-dev.pixi`

### 2. Clone the repository and enter the project folder
- ```bash
   git clone <https://github.com/d5M1an/Badminton-CV-Project/edit/main/README.md>
   cd <Badminton-CV-Project>

## Project Structure
After cloning the repository, your project folder should look like this:

```text
<Badminton-CV-Project>/
├── .gitignore          # Files and folders excluded from Git
├── README.md           # Project documentation
├── best.pt             # Trained YOLO11 shuttlecock detection file
├── courttrack.py       # Court line/ROI tracking script
├── final.py            # Main/final tracking & line-call pipeline
├── finalrender.jpg     # Saved output frame from video playback
├── pixi.lock           # Pixi lockfile for reproducible dependencies
├── pixi.toml           # Pixi environment configuration
├── sample.mp4          # Sample badminton video for testing
├── vidtrack_bird.py    # Shuttlecock tracking script
├── vidtrack_ppl.py     # Player tracking script
└── yolov8n.pt          # YOLOv8n model weights (used for people/experimentation)(Replaced by best.pt)


