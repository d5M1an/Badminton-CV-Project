import cv2
import numpy as np
from ultralytics import YOLO


# custom YOLO11 model for birdie detection
birdie_model = YOLO("best.pt")

# YOLO inference resize factor (e.g., 0.5 = half width & height = 4x fewer pixels)
YOLO_SCALE = 0.5
YOLO_IMGSZ = 640            # Adjust (e.g., 480, 640) to balance speed vs. small-birdie recall

# Ground-check time window (in video seconds), playback speed & motion thresholds
GROUND_CHECK_SEC = 0.10     # Seconds of stillness (adjusted by PLAYBACK_SPEED) to count as landed
PLAYBACK_SPEED = 1.0        # e.g., 1.0 = normal, 0.5 = half-speed slow-mo, 2.0 = 2x speed
STILL_RADIUS_PX = 8.0       # Max per-frame movement (in pixels) allowed while resting on the floor
FALL_DY_MIN = 1.5           # Minimum downward y-change per frame to mark shuttle as falling

#Tracking state
birdie_history = []         # List of (cx, y2, frame_idx)
still_start_frame = None    # Frame index when post-fall stillness began
was_falling = False
last_call = None
last_trigger = None
last_point = None
call_hold_frames = 0
current_fps = 30.0


def _required_still_frames(fps: float) -> int:
    effective_fps = fps if fps > 0 else 30.0
    speed = PLAYBACK_SPEED if PLAYBACK_SPEED > 0 else 1.0
    return max(2, int(round((effective_fps * GROUND_CHECK_SEC) / speed)))


def segment(image, frame_idx: int = 0, fps: float = 30.0):
    global birdie_history, still_start_frame, was_falling, last_call, last_trigger, last_point, call_hold_frames, current_fps
    current_fps = fps if fps > 0 else 30.0
    speed = PLAYBACK_SPEED if PLAYBACK_SPEED > 0 else 1.0
    height, width = image.shape[:2]

    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blur, 50, 150)

    # Define court polygon ROI (adjust these coordinates based on your video camera angle)
    polygons = np.array([
        [(int(width * 0.22), height * 0.94), (int(width * 0.32), int(height * 0.475)), 
         (int(width * 0.675), int(height * 0.475)), (int(width * 0.785), height * 0.94)]
    ], dtype=np.int32)

    mask = np.zeros_like(edges)
    cv2.fillPoly(mask, polygons, 255)
    masked_edges = cv2.bitwise_and(edges, mask)

    lines = cv2.HoughLinesP(
        masked_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=100,
        minLineLength=20,
        maxLineGap=10
    )

    line_image = np.zeros_like(image)
    if lines is not None:
        for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
            cv2.line(line_image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # 
    yolo_w = max(32, int(round(width * YOLO_SCALE)))
    yolo_h = max(32, int(round(height * YOLO_SCALE)))
    yolo_input = cv2.resize(image, (yolo_w, yolo_h), interpolation=cv2.INTER_LINEAR)

    scale_x = width / yolo_w
    scale_y = height / yolo_h

    results = birdie_model(yolo_input, imgsz=YOLO_IMGSZ, conf=0.3, verbose=False)

    processed_frame = image.copy()

    # Draw court lines onto the processed frame
    processed_frame = cv2.addWeighted(processed_frame, 1.0, line_image, 1, 0)

    # Show the ROI on the frame (semi-transparent fill + outline)
    roi_overlay = processed_frame.copy()
    cv2.fillPoly(roi_overlay, polygons, color=(255, 255, 0))
    processed_frame = cv2.addWeighted(roi_overlay, 0.2, processed_frame, 0.8, 0)
    cv2.polylines(processed_frame, polygons, isClosed=True, color=(255, 255, 0), thickness=2)
    
    landing_status = None
    landing_point = None

    for box in results[0].boxes.xyxy:
        # Rescale bounding box coordinates back to full-resolution frame
        x1 = int(round(float(box[0]) * scale_x))
        y1 = int(round(float(box[1]) * scale_y))
        x2 = int(round(float(box[2]) * scale_x))
        y2 = int(round(float(box[3]) * scale_y))

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        # Draw bounding box and center marker for birdie
        cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.circle(processed_frame, (cx, cy), 5, (0, 255, 0), -1)
        cv2.putText(
            processed_frame,
            "Birdie",
            (x1, y1 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 255),
            2
        )

       
        if cy > int(height * 0.5):
            contact_pt = (cx, y2)  # bottom of bounding box as ground contact point

            if birdie_history:
                prev_cx, prev_y2, _ = birdie_history[-1]
                dy = y2 - prev_y2
                step_dist = np.hypot(cx - prev_cx, y2 - prev_y2)

                if dy > FALL_DY_MIN:
                    was_falling = True

                # Only count stillness after the shuttle has been falling
                is_still_now = was_falling and (step_dist <= STILL_RADIUS_PX)

                if is_still_now:
                    if still_start_frame is None:
                        still_start_frame = frame_idx
                else:
                    still_start_frame = None

                # Elapsed time in terms of playback speed
                elapsed_playback_sec = (
                    ((frame_idx - still_start_frame) / current_fps) / speed
                    if still_start_frame is not None
                    else 0.0
                )
                settled_on_ground = was_falling and (elapsed_playback_sec >= GROUND_CHECK_SEC)

                if settled_on_ground:
                    landing_point = contact_pt
                    inside_court = cv2.pointPolygonTest(polygons[0], landing_point, False)
                    landing_status = "IN" if inside_court >= 0 else "OUT"
                    trigger_reason = f"still_{elapsed_playback_sec:.2f}s"

                    last_call = landing_status
                    last_trigger = trigger_reason
                    last_point = landing_point
                    call_hold_frames = int(round((current_fps * 1.5) / speed))
                    was_falling = False
                    still_start_frame = None

                    print(
                        f"[DEBUG frame={frame_idx}] CALL: {landing_status} | "
                        f"reason={trigger_reason} | pt={landing_point} | "
                        f"step={step_dist:.1f}px | dy={dy:.1f}"
                    )

            birdie_history.append((cx, y2, frame_idx))
            max_keep = max(12, _required_still_frames(current_fps) * 2)
            birdie_history = birdie_history[-max_keep:]
        else:
            was_falling = False
            still_start_frame = None

    if call_hold_frames > 0 and last_call is not None:
        call_hold_frames -= 1
        status_color = (0, 255, 0) if last_call == "IN" else (0, 0, 255)
        if last_point is not None:
            cv2.circle(processed_frame, last_point, 6, status_color, -1)
        label_text = f"CALL: {last_call} ({last_trigger})" if last_trigger else f"CALL: {last_call}"
        cv2.putText(
            processed_frame,
            label_text,
            (50, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            status_color,
            3,
        )

    return processed_frame, mask, line_image


def play_video(video_path="sample.mp4"):
    global birdie_history, still_start_frame, was_falling, last_call, last_trigger, last_point, call_hold_frames
    birdie_history = []
    still_start_frame = None
    was_falling = False
    last_call = None
    last_trigger = None
    last_point = None
    call_hold_frames = 0

    capture = cv2.VideoCapture(video_path)
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open video: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    effective_fps = fps if fps > 0 else 30.0
    speed = PLAYBACK_SPEED if PLAYBACK_SPEED > 0 else 1.0
    frame_delay = max(1, round(1000 / (effective_fps * speed)))
    last_frame = None
    frame_idx = 0
    count = 0
    try:
        while True:
            success, frame = capture.read()
            
            if not success:
                break
            count = count + 1
            if count % 1 != 0: 
                continue # process every 3rd frame
            # Process at full resolution for maximum tracking accuracy
            processed_frame, mask, line_image = segment(frame, frame_idx=frame_idx, fps=effective_fps)
            last_frame = processed_frame
            frame_idx += 1

            # Resize for comfortable display
            height, width = processed_frame.shape[:2]
            #display_frame = cv2.resize(
                #processed_frame,
                #(width // 3, height // 3),
                #interpolation=cv2.INTER_AREA,
            #)

            cv2.imshow("Badminton Line & Birdie Tracker", processed_frame)

            if cv2.waitKey(frame_delay) & 0xFF == ord("q"):
                break

    finally:
        capture.release()
        cv2.destroyAllWindows()

    if last_frame is not None and not cv2.imwrite("finalrender.jpg", last_frame):
        raise OSError("Could not save final frame to finalrender.jpg")


if __name__ == "__main__":
    play_video()
