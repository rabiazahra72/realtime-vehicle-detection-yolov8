import time
import cv2
import numpy as np
import torch
from ultralytics import YOLO
VIDEO_PATH = "motorway_traffic.mp4"   
MODEL_WEIGHTS = "yolov8n.pt"
CONF_THRESHOLD = 0.35
VEHICLE_CLASSES = {2, 3, 5, 7}       
APPLY_DEBLUR = True
SAVE_OUTPUT_VIDEO = True              
OUTPUT_VIDEO_PATH = "output_detected.mp4"
device = "GPU" if torch.cuda.is_available() else "CPU"
print(f"[INFO] Running inference on: {device}")
SHARPEN_KERNEL = np.array([
    [-1, -1, -1],
    [-1,  9, -1],
    [-1, -1, -1]
])


def deblur_frame(frame: np.ndarray) -> np.ndarray:
    return cv2.filter2D(frame, -1, SHARPEN_KERNEL)
#  Load YOLOv8 once (unchanged)
print("[INFO] Loading YOLOv8 model...")
model = YOLO(MODEL_WEIGHTS)
print("[INFO] Model loaded.")

def detect_vehicles(frame: np.ndarray):
    """Run YOLOv8 inference and return annotated frame, detection count,
    and the raw results object (needed for track IDs)."""
    results = model.track(
        frame, verbose=False, conf=CONF_THRESHOLD,
        classes=list(VEHICLE_CLASSES), persist=True
    )
    annotated = results[0].plot()
    num_detections = len(results[0].boxes)
    return annotated, num_detections, results[0]

# Video ingestion + real-time pipeline with FPS overlay
def run_pipeline(video_path):
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {video_path}")
        return

    cv2.namedWindow("Real-Time ANPR Pipeline (deblur + YOLOv8)", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Real-Time ANPR Pipeline (deblur + YOLOv8)", 640, 360)
    cv2.moveWindow("Real-Time ANPR Pipeline (deblur + YOLOv8)", 700, 50)
    out_writer = None
    if SAVE_OUTPUT_VIDEO:
        frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        src_fps = cap.get(cv2.CAP_PROP_FPS)
        if src_fps <= 0 or src_fps != src_fps:  # handle 0 or NaN from some sources
            src_fps = 20.0
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_writer = cv2.VideoWriter(OUTPUT_VIDEO_PATH, fourcc, src_fps, (frame_width, frame_height))
        print(f"[INFO] Saving annotated output to: {OUTPUT_VIDEO_PATH}")
    unique_vehicle_ids = set()

    prev_time = time.time()
    fps_smoothed = 0.0
    alpha = 0.9
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[INFO] End of video stream or read failure. Exiting loop.")
            break

        frame_count += 1

        processed_frame = deblur_frame(frame) if APPLY_DEBLUR else frame

        annotated_frame, num_detections, result = detect_vehicles(processed_frame)

        if result.boxes.id is not None:
            for track_id in result.boxes.id.tolist():
                unique_vehicle_ids.add(int(track_id))

        now = time.time()
        instant_fps = 1.0 / max(now - prev_time, 1e-6)
        prev_time = now
        fps_smoothed = alpha * fps_smoothed + (1 - alpha) * instant_fps if frame_count > 1 else instant_fps
        text = f"FPS: {fps_smoothed:.1f} | Current: {num_detections} | Total Unique: {len(unique_vehicle_ids)}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1.4
        thickness = 3

        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        cv2.rectangle(annotated_frame, (10, 10), (20 + text_w, 30 + text_h + baseline), (0, 0, 0), -1)
        cv2.putText(
            annotated_frame, text, (15, 20 + text_h),
            font, font_scale, (0, 255, 0), thickness, cv2.LINE_AA,
        )

        cv2.imshow("Real-Time ANPR Pipeline (deblur + YOLOv8)", annotated_frame)

        # NEW: write annotated frame to output video
        if out_writer is not None:
            out_writer.write(annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] 'q' pressed. Stopping.")
            break

    cap.release()
    if out_writer is not None:
        out_writer.release()
    cv2.destroyAllWindows()

    print(f"[INFO] Processed {frame_count} frames. Final smoothed FPS: {fps_smoothed:.2f}")
    print(f"[INFO] Total unique vehicles detected across video: {len(unique_vehicle_ids)}")


if __name__ == "__main__":
    run_pipeline(VIDEO_PATH)