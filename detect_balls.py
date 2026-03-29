import cv2
import numpy as np
import sys
import os

# --- Configuration ---
# HSV range for bright yellow balls
HSV_LOWER = np.array([18, 100, 100])
HSV_UPPER = np.array([38, 255, 255])

# Contour filtering
MIN_AREA = 30
MAX_AREA = 5000
MIN_CIRCULARITY = 0.4

# Morphological cleanup
MORPH_KERNEL_SIZE = 5

# Frame differencing
MOTION_THRESH = 25
FRAME_GAP = 5  # frames back to diff against (more gap = more motion signal)
MIN_MOTION_OVERLAP = 0.3  # fraction of yellow blob that must overlap motion
MIN_DISPLACEMENT = 15  # min pixels moved between current and prev yellow blob

# Region of interest: crop out overlays
ROI_Y_MIN = 110
ROI_Y_MAX = 720  # exclude PIP at bottom


def get_yellow_centroids(frame):
    """Get centroids of all yellow blobs in a frame (for displacement check)."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)
    mask[:ROI_Y_MIN, :] = 0
    mask[ROI_Y_MAX:, :] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centroids = []
    for cnt in contours:
        M = cv2.moments(cnt)
        if M["m00"] > 0:
            centroids.append((int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])))
    return centroids


def min_displacement(center, prev_centroids):
    """Find the minimum distance from center to any previous centroid."""
    if not prev_centroids:
        return float('inf')
    cx, cy = center
    return min(np.sqrt((cx - px)**2 + (cy - py)**2) for px, py in prev_centroids)


def detect_balls_in_flight(frame, prev_frame):
    """Detect yellow balls that are in motion between frame and prev_frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(hsv, HSV_LOWER, HSV_UPPER)

    # Black out overlay regions early
    yellow_mask[:ROI_Y_MIN, :] = 0
    yellow_mask[ROI_Y_MAX:, :] = 0

    # Clean up yellow mask
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (MORPH_KERNEL_SIZE, MORPH_KERNEL_SIZE))
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)

    # Motion mask from frame difference (no dilation — keep it tight)
    gray_curr = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    diff = cv2.absdiff(gray_curr, gray_prev)
    _, motion_mask = cv2.threshold(diff, MOTION_THRESH, 255, cv2.THRESH_BINARY)

    # Get previous frame's yellow centroids for displacement check
    prev_centroids = get_yellow_centroids(prev_frame)

    # Find yellow contours, check motion overlap AND displacement
    contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_AREA or area > MAX_AREA:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < MIN_CIRCULARITY:
            continue

        # Check how much of this blob overlaps with motion
        blob_mask = np.zeros(yellow_mask.shape, dtype=np.uint8)
        cv2.drawContours(blob_mask, [cnt], -1, 255, -1)
        overlap = cv2.bitwise_and(blob_mask, motion_mask)
        overlap_area = cv2.countNonZero(overlap)
        blob_area = cv2.countNonZero(blob_mask)
        motion_ratio = overlap_area / blob_area if blob_area > 0 else 0

        if motion_ratio < MIN_MOTION_OVERLAP:
            continue

        (x, y), radius = cv2.minEnclosingCircle(cnt)
        center = (int(x), int(y))

        # Check displacement: nearest yellow blob in prev frame must be far away
        # (i.e., this ball wasn't sitting here before — it flew in)
        disp = min_displacement(center, prev_centroids)
        if disp < MIN_DISPLACEMENT:
            continue

        detections.append({
            'center': center,
            'radius': int(radius),
            'area': area,
            'circularity': circularity,
            'motion_ratio': motion_ratio,
            'displacement': disp,
            'contour': cnt,
        })

    # Combined mask for visualization
    combined_mask = cv2.bitwise_and(yellow_mask, motion_mask)
    return detections, combined_mask, motion_mask


def draw_detections(frame, detections):
    """Draw detected balls on frame."""
    annotated = frame.copy()
    for det in detections:
        cx, cy = det['center']
        r = det['radius']
        cv2.circle(annotated, (cx, cy), r + 4, (0, 255, 0), 2)
        cv2.circle(annotated, (cx, cy), 3, (0, 0, 255), -1)
        label = f"r={r}"
        cv2.putText(annotated, label, (cx - 15, cy - r - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    return annotated


def process_frame_range(video_path, start_frame=0, end_frame=None, step=1,
                        output_dir="output"):
    """Process a range of frames and save annotated results."""
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if end_frame is None:
        end_frame = total_frames

    # Read the frame just before start as the initial "previous"
    prev_idx = max(0, start_frame - 2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, prev_idx)
    ret, prev_frame = cap.read()
    if not ret:
        print("Could not read initial frame")
        return

    for frame_idx in range(start_frame, min(end_frame, total_frames), step):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        # Use a frame FRAME_GAP frames back for differencing
        prev_idx = max(0, frame_idx - FRAME_GAP)
        cap.set(cv2.CAP_PROP_POS_FRAMES, prev_idx)
        ret2, prev_frame = cap.read()
        if not ret2:
            prev_frame = frame

        detections, mask, motion_mask = detect_balls_in_flight(frame, prev_frame)
        annotated = draw_detections(frame, detections)

        print(f"Frame {frame_idx}: {len(detections)} in-flight balls")
        for det in detections:
            print(f"  pos={det['center']} radius={det['radius']} "
                  f"area={det['area']:.0f} circ={det['circularity']:.2f} "
                  f"motion={det['motion_ratio']:.2f} disp={det['displacement']:.0f}")

        cv2.imwrite(f"{output_dir}/frame_{frame_idx:05d}_detect.jpg", annotated)
        cv2.imwrite(f"{output_dir}/frame_{frame_idx:05d}_mask.jpg", mask)
        cv2.imwrite(f"{output_dir}/frame_{frame_idx:05d}_motion.jpg", motion_mask)

    cap.release()
    print(f"\nResults saved to {output_dir}/")


if __name__ == "__main__":
    video_path = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    end = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
    step = int(sys.argv[4]) if len(sys.argv) > 4 else 30

    process_frame_range(video_path, start, end, step)
