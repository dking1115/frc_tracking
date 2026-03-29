import cv2
import numpy as np
import sys
import os
from detect_balls import detect_balls_in_flight, FRAME_GAP
from tracker import MultiTracker

# Distinct colors for track IDs (BGR)
TRACK_COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
    (0, 128, 255), (255, 0, 128), (128, 0, 255), (0, 255, 128),
]


def get_color(track_id):
    return TRACK_COLORS[track_id % len(TRACK_COLORS)]


def draw_tracks(frame, tracks):
    """Draw tracked balls with ID, trail, and velocity vector."""
    annotated = frame.copy()
    for track in tracks:
        color = get_color(track.id)
        cx, cy = track.position
        vx, vy = track.velocity

        # Draw current position
        cv2.circle(annotated, (cx, cy), 8, color, 2)
        cv2.circle(annotated, (cx, cy), 2, (0, 0, 255), -1)

        # Draw ID label
        label = f"ID:{track.id}"
        cv2.putText(annotated, label, (cx + 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Draw velocity vector
        vx_scaled = int(vx * 0.5)
        vy_scaled = int(vy * 0.5)
        cv2.arrowedLine(annotated, (cx, cy), (cx + vx_scaled, cy + vy_scaled),
                        color, 2, tipLength=0.3)

        # Draw trail (last N positions)
        trail = [(h['center'][0], h['center'][1]) for h in track.history[-20:]]
        for i in range(1, len(trail)):
            alpha = i / len(trail)
            thickness = max(1, int(alpha * 3))
            cv2.line(annotated, trail[i-1], trail[i], color, thickness)

    return annotated


def run_tracking(video_path, start_frame=3000, end_frame=5000,
                 output_dir="tracking_output"):
    """Run detection + tracking on video and save annotated frames + video."""
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_frame = min(end_frame, total_frames)

    tracker = MultiTracker(dt=1/fps)

    # Output video
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(f"{output_dir}/tracked.mp4", fourcc, fps,
                          (width, height))

    # Stats
    total_tracks_created = 0
    max_concurrent = 0

    for frame_idx in range(start_frame, end_frame):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        # Read previous frame for motion detection
        prev_idx = max(0, frame_idx - FRAME_GAP)
        cap.set(cv2.CAP_PROP_POS_FRAMES, prev_idx)
        ret2, prev_frame = cap.read()
        if not ret2:
            prev_frame = frame

        # Detect
        detections, _, _ = detect_balls_in_flight(frame, prev_frame)

        # Track
        confirmed = tracker.update(detections, frame_idx)

        # Draw
        annotated = draw_tracks(frame, confirmed)

        # HUD
        all_tracks = tracker.all_tracks()
        max_concurrent = max(max_concurrent, len(confirmed))
        cv2.putText(annotated, f"Frame: {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Detections: {len(detections)}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Active tracks: {len(confirmed)}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Total tracks: {len(all_tracks)}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        out.write(annotated)

        # Progress
        if frame_idx % 60 == 0:
            print(f"Frame {frame_idx}/{end_frame}: "
                  f"{len(detections)} det, {len(confirmed)} tracks")

        # Save keyframes
        if frame_idx % 60 == 0:
            cv2.imwrite(f"{output_dir}/frame_{frame_idx:05d}.jpg", annotated)

    cap.release()
    out.release()

    print(f"\nDone. {tracker.next_id} total tracks created.")
    print(f"Max concurrent active tracks: {max_concurrent}")
    print(f"Output video: {output_dir}/tracked.mp4")

    # Dump track summaries
    with open(f"{output_dir}/track_summary.txt", "w") as f:
        for track in tracker.all_tracks():
            n = len(track.history)
            if track.hits < 10:
                continue
            first = track.history[0]
            last = track.history[-1]
            # Compute total displacement
            dx = last['center'][0] - first['center'][0]
            dy = last['center'][1] - first['center'][1]
            disp = np.sqrt(dx*dx + dy*dy)
            f.write(f"Track {track.id}: {n} pts, "
                    f"frames {first['frame']}-{last['frame']}, "
                    f"start={first['center']} end={last['center']} "
                    f"hits={track.hits} disp={disp:.0f}px\n")

    print(f"Track summaries: {output_dir}/track_summary.txt")


if __name__ == "__main__":
    video_path = sys.argv[1] if len(sys.argv) > 1 else "video.mp4"
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    end = int(sys.argv[3]) if len(sys.argv) > 3 else 5000

    run_tracking(video_path, start, end)
