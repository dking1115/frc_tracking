import cv2
import numpy as np
import os
import sys

# Default frame gap used by both detector and tracker.
FRAME_GAP = 5

DEFAULT_VIEW_CONFIG = {
    "hsv_lower": np.array([18, 100, 100]),
    "hsv_upper": np.array([38, 255, 255]),
    "min_area": 30,
    "max_area": 5000,
    "min_circularity": 0.4,
    "max_aspect_ratio": 2.6,
    "morph_kernel_size": 5,
    "motion_blur_size": 5,
    "motion_thresh": 25,
    "motion_kernel_size": 3,
    "min_motion_overlap": 0.3,
    "min_displacement": 15,
    "min_score": 0.45,
    "roi_y_min": 0,
    "roi_y_max": None,
    "ignore_regions": [],
}

VIEW_CONFIGS = {
    "main": {
        **DEFAULT_VIEW_CONFIG,
        "roi_y_min": 110,
        "roi_y_max": 720,
        "min_area": 35,
        "min_motion_overlap": 0.35,
        "min_displacement": 18,
        "ignore_regions": [],
    },
    "pip_left": {
        **DEFAULT_VIEW_CONFIG,
        "min_area": 18,
        "max_area": 2000,
        "morph_kernel_size": 3,
        "motion_blur_size": 3,
        "motion_thresh": 18,
        "min_motion_overlap": 0.22,
        "min_displacement": 10,
        "min_score": 0.38,
        "roi_y_min": 0,
        "roi_y_max": 360,
        "ignore_regions": [],
    },
    "pip_right": {
        **DEFAULT_VIEW_CONFIG,
        "min_area": 18,
        "max_area": 2000,
        "morph_kernel_size": 3,
        "motion_blur_size": 3,
        "motion_thresh": 18,
        "min_motion_overlap": 0.22,
        "min_displacement": 10,
        "min_score": 0.38,
        "roi_y_min": 0,
        "roi_y_max": 360,
        "ignore_regions": [],
    },
}


def get_view_config(view_name=None):
    if view_name is None:
        return dict(VIEW_CONFIGS["main"])
    base = VIEW_CONFIGS.get(view_name, DEFAULT_VIEW_CONFIG)
    return dict(base)


def apply_detection_mask(mask, config):
    roi_y_min = config["roi_y_min"]
    roi_y_max = config["roi_y_max"]

    if roi_y_min > 0:
        mask[:roi_y_min, :] = 0
    if roi_y_max is not None and roi_y_max < mask.shape[0]:
        mask[roi_y_max:, :] = 0

    for x1, y1, x2, y2 in config["ignore_regions"]:
        x1 = max(0, min(mask.shape[1], x1))
        x2 = max(0, min(mask.shape[1], x2))
        y1 = max(0, min(mask.shape[0], y1))
        y2 = max(0, min(mask.shape[0], y2))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 0


def get_yellow_centroids(frame, config=None):
    """Get centroids of all yellow blobs in a frame."""
    config = dict(DEFAULT_VIEW_CONFIG if config is None else config)
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, config["hsv_lower"], config["hsv_upper"])
    apply_detection_mask(mask, config)

    kernel_size = config["morph_kernel_size"]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    centroids = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < config["min_area"]:
            continue
        m = cv2.moments(cnt)
        if m["m00"] > 0:
            centroids.append((int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])))
    return centroids


def min_displacement(center, prev_centroids):
    if not prev_centroids:
        return float("inf")
    cx, cy = center
    return min(np.hypot(cx - px, cy - py) for px, py in prev_centroids)


def contour_mean_hsv(hsv_frame, contour, shape):
    contour_mask = np.zeros(shape[:2], dtype=np.uint8)
    cv2.drawContours(contour_mask, [contour], -1, 255, -1)
    mean_h, mean_s, mean_v, _ = cv2.mean(hsv_frame, mask=contour_mask)
    return mean_h, mean_s, mean_v


def score_detection(radius, area, circularity, aspect_ratio, motion_ratio, displacement,
                    mean_s, mean_v, config):
    min_area = config["min_area"]
    max_area = config["max_area"]
    min_motion_overlap = config["min_motion_overlap"]
    min_disp = config["min_displacement"]

    area_mid = 0.5 * (min_area + max_area)
    area_span = max(area_mid - min_area, 1.0)
    area_score = max(0.0, 1.0 - abs(area - area_mid) / area_span)
    circ_score = np.clip((circularity - config["min_circularity"]) / 0.5, 0.0, 1.0)
    aspect_score = np.clip((config["max_aspect_ratio"] - aspect_ratio) /
                           max(config["max_aspect_ratio"] - 1.0, 0.1), 0.0, 1.0)
    motion_score = np.clip(motion_ratio / max(min_motion_overlap, 1e-6), 0.0, 1.5) / 1.5
    disp_score = np.clip(displacement / max(min_disp * 2.0, 1.0), 0.0, 1.0)
    sat_score = np.clip((mean_s - 90.0) / 120.0, 0.0, 1.0)
    val_score = np.clip((mean_v - 90.0) / 120.0, 0.0, 1.0)
    radius_score = np.clip(radius / 18.0, 0.0, 1.0)

    return float(
        0.16 * area_score
        + 0.18 * circ_score
        + 0.10 * aspect_score
        + 0.22 * motion_score
        + 0.12 * disp_score
        + 0.10 * sat_score
        + 0.08 * val_score
        + 0.04 * radius_score
    )


def detect_balls_in_flight(frame, prev_frame, view_name=None, view_config=None):
    """Detect yellow balls in motion for a specific view."""
    config = get_view_config(view_name)
    if view_config:
        config.update(view_config)

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    yellow_mask = cv2.inRange(hsv, config["hsv_lower"], config["hsv_upper"])
    apply_detection_mask(yellow_mask, config)

    morph_size = config["morph_kernel_size"]
    morph_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (morph_size, morph_size))
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, morph_kernel)
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, morph_kernel)

    gray_curr = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray_prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)

    blur_size = config["motion_blur_size"]
    if blur_size > 1:
        gray_curr = cv2.GaussianBlur(gray_curr, (blur_size, blur_size), 0)
        gray_prev = cv2.GaussianBlur(gray_prev, (blur_size, blur_size), 0)

    diff = cv2.absdiff(gray_curr, gray_prev)
    _, motion_mask = cv2.threshold(diff, config["motion_thresh"], 255, cv2.THRESH_BINARY)
    apply_detection_mask(motion_mask, config)

    motion_kernel_size = config["motion_kernel_size"]
    motion_kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (motion_kernel_size, motion_kernel_size)
    )
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_OPEN, motion_kernel)
    motion_mask = cv2.morphologyEx(motion_mask, cv2.MORPH_CLOSE, motion_kernel)

    prev_centroids = get_yellow_centroids(prev_frame, config)
    contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    detections = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < config["min_area"] or area > config["max_area"]:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter <= 0:
            continue

        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < config["min_circularity"]:
            continue

        x_rect, y_rect, w_rect, h_rect = cv2.boundingRect(cnt)
        aspect_ratio = max(w_rect, h_rect) / max(min(w_rect, h_rect), 1)
        if aspect_ratio > config["max_aspect_ratio"]:
            continue

        blob_mask = np.zeros(yellow_mask.shape, dtype=np.uint8)
        cv2.drawContours(blob_mask, [cnt], -1, 255, -1)
        overlap = cv2.bitwise_and(blob_mask, motion_mask)
        overlap_area = cv2.countNonZero(overlap)
        blob_area = cv2.countNonZero(blob_mask)
        motion_ratio = overlap_area / blob_area if blob_area > 0 else 0.0
        if motion_ratio < config["min_motion_overlap"]:
            continue

        (x, y), radius = cv2.minEnclosingCircle(cnt)
        center = (int(x), int(y))
        displacement = min_displacement(center, prev_centroids)
        if displacement < config["min_displacement"]:
            continue

        mean_h, mean_s, mean_v = contour_mean_hsv(hsv, cnt, frame.shape)
        score = score_detection(
            radius,
            area,
            circularity,
            aspect_ratio,
            motion_ratio,
            displacement,
            mean_s,
            mean_v,
            config,
        )
        if score < config["min_score"]:
            continue

        detections.append({
            "center": center,
            "radius": int(radius),
            "area": float(area),
            "circularity": float(circularity),
            "aspect_ratio": float(aspect_ratio),
            "motion_ratio": float(motion_ratio),
            "displacement": float(displacement),
            "score": float(score),
            "mean_s": float(mean_s),
            "mean_v": float(mean_v),
            "contour": cnt,
        })

    detections.sort(key=lambda det: det["score"], reverse=True)
    combined_mask = cv2.bitwise_and(yellow_mask, motion_mask)
    return detections, combined_mask, motion_mask


def draw_detections(frame, detections):
    annotated = frame.copy()
    for det in detections:
        cx, cy = det["center"]
        r = det["radius"]
        score = det.get("score", 0.0)
        cv2.circle(annotated, (cx, cy), r + 4, (0, 255, 0), 2)
        cv2.circle(annotated, (cx, cy), 3, (0, 0, 255), -1)
        label = f"r={r} s={score:.2f}"
        cv2.putText(annotated, label, (cx - 24, cy - r - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 2)
    return annotated


def process_frame_range(video_path, start_frame=0, end_frame=None, step=1,
                        output_dir="output", view_name="main"):
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if end_frame is None:
        end_frame = total_frames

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

        prev_idx = max(0, frame_idx - FRAME_GAP)
        cap.set(cv2.CAP_PROP_POS_FRAMES, prev_idx)
        ret2, prev_frame = cap.read()
        if not ret2:
            prev_frame = frame

        detections, mask, motion_mask = detect_balls_in_flight(
            frame, prev_frame, view_name=view_name
        )
        annotated = draw_detections(frame, detections)

        print(f"Frame {frame_idx}: {len(detections)} in-flight balls")
        for det in detections:
            print(f"  pos={det['center']} radius={det['radius']} "
                  f"area={det['area']:.0f} circ={det['circularity']:.2f} "
                  f"aspect={det['aspect_ratio']:.2f} motion={det['motion_ratio']:.2f} "
                  f"disp={det['displacement']:.0f} score={det['score']:.2f}")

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
    view_name = sys.argv[5] if len(sys.argv) > 5 else "main"

    process_frame_range(video_path, start, end, step, view_name=view_name)
