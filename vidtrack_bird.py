import cv2
import numpy as np
from ultralytics import YOLO

# Load YOLO model for person detection (runs locally)
model = YOLO("yolov8n.pt")

# Initialize background subtractor globally
fgbg = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=False)

def segment(frame):
    height, width = frame.shape[:2]
    
    # 1. Run YOLO to get player bounding boxes (classes=[0] filters for humans only)
    results = model(frame, classes=[0], conf=0.5, verbose=False)
    player_boxes = []
    for box in results[0].boxes.xyxy:
        # Extract pixel coordinates [x1, y1, x2, y2]
        player_boxes.append([int(box[0]), int(box[1]), int(box[2]), int(box[3])])
    
    # 2. Background Subtraction & Color Thresholding for Birdie Candidates
    fg_mask = fgbg.apply(frame)
    kernel_small = np.ones((3, 3), np.uint8)
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel_small)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_white = np.array([0, 0, 200], dtype=np.uint8)
    upper_white = np.array([180, 50, 255], dtype=np.uint8)
    color_mask = cv2.inRange(hsv, lower_white, upper_white)

    combined_mask = cv2.bitwise_and(fg_mask, color_mask)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, kernel_small)

    processed_frame = frame.copy()
    line_image = frame.copy()

    # Optional: Draw player bounding boxes in blue for visualization
    for (px1, py1, px2, py2) in player_boxes:
        cv2.rectangle(processed_frame, (px1, py1), (px2, py2), (255, 0, 0), 2)

    # 3. Find contours of potential white dots
    contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    for cnt in contours:
        area = cv2.contourArea(cnt)
        
        if 5 < area < 300:
            (x, y, w, h) = cv2.boundingRect(cnt)
            center_x = int(x + w / 2)
            center_y = int(y + h / 2)
            
            # 4. Filter check: Is the white dot's center inside any player's box?
            is_inside_player = False
            for (px1, py1, px2, py2) in player_boxes:
                if px1 <= center_x <= px2 and py1 <= center_y <= py2:
                    is_inside_player = True
                    break  # Stop checking once we find a match
            
            # 5. Only track the birdie if it is NOT inside a player's box
            if not is_inside_player:
                cv2.circle(processed_frame, (center_x, center_y), 8, (0, 0, 255), 2)
                cv2.putText(
                    processed_frame, 
                    "Birdie", 
                    (x, y - 5), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.4, 
                    (0, 0, 255), 
                    1
                )

    return processed_frame, combined_mask, line_image

def play_video(video_path="gamehighlights.mov"):
    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    frame_delay = max(1, round(1000 / fps)) if fps > 0 else 33
    last_frame = None
    try:
        while True:
            success, frame = capture.read()
            if not success:
                break
            height, width = frame.shape[:2]
            #resized_frame = cv2.resize(
                #frame,
                #(width // 3, height // 3),
                #interpolation=cv2.INTER_AREA,
            #)
            processed_frame, mask, line_image = segment(frame)
            last_frame = processed_frame
            cv2.imshow("Final Version", processed_frame)
            #cv2.imshow("Mask Result", mask)  # Helpful for debugging your background mask
            if cv2.waitKey(frame_delay) & 0xFF == ord("q"):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    if last_frame is not None and not cv2.imwrite("finalrender.jpg", last_frame):
        raise OSError("Could not save final frame to finalrender.jpg")

if __name__ == "__main__":
    play_video()
# --------------------------------------