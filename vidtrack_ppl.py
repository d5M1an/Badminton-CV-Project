import cv2
from ultralytics import YOLO

# Load a pre-trained YOLO model (e.g., YOLOv8 nano 'yolov8n.pt' for fast real-time performance)
# It will automatically download the weights file on the first run.
model = YOLO("yolov8n.pt")

def play_video_people_only(video_path="gamehighlights.mov"):
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
        
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_delay = max(1, round(1000 / fps)) if fps > 0 else 33
    
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
                
            # Optional: Resize for faster inference if your video is high resolution
            height, width = frame.shape[:2]
            resized_frame = cv2.resize(
                frame,
                (width // 2, height // 2),
                interpolation=cv2.INTER_AREA,
            )
            
            # Run YOLO inference
            # classes=[0] restricts detection ONLY to humans (COCO class 0)
            # conf=0.5 sets a confidence threshold to filter out weak/ghost detections
            results = model(resized_frame, classes=[0], conf=0.5, verbose=False)
            
            # results[0].plot() automatically draws bounding boxes around detected persons
            annotated_frame = results[0].plot()
            
            cv2.imshow("Players Only", annotated_frame)
            
            if cv2.waitKey(frame_delay) & 0xFF == ord("q"):
                break
                
    finally:
        capture.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    play_video_people_only()