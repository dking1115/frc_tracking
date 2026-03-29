import cv2
import numpy as np
import json
import sys
import os


def load_calibration(json_path):
    with open(json_path) as f:
        data = json.load(f)
    camera_matrix = np.array(data['camera_matrix'], dtype=np.float64)
    dist_coeffs = np.array(data['dist_coeffs'], dtype=np.float64)
    rvec = np.array(data['rvec'], dtype=np.float64)
    tvec = np.array(data['tvec'], dtype=np.float64)
    return camera_matrix, dist_coeffs, rvec, tvec


def project_points(world_pts, camera_matrix, dist_coeffs, rvec, tvec):
    """Project 3D world points to 2D image pixels."""
    pts = np.array(world_pts, dtype=np.float64)
    projected, _ = cv2.projectPoints(pts, rvec, tvec, camera_matrix, dist_coeffs)
    return projected.reshape(-1, 2)


def to_pixel_tuple(pt):
    """Convert a projected point to an OpenCV-friendly integer pixel tuple."""
    x, y = float(pt[0]), float(pt[1])
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    # OpenCV drawing starts to misbehave once projected points explode far
    # outside the image due to a bad calibration solution.
    if abs(x) > 1000000 or abs(y) > 1000000:
        return None
    return (int(round(x)), int(round(y)))


def draw_line_3d(frame, p1_3d, p2_3d, cam_mat, dist, rvec, tvec, color, thickness=2):
    """Draw a line between two 3D world points projected onto the frame."""
    pts = project_points([p1_3d, p2_3d], cam_mat, dist, rvec, tvec)
    p1 = to_pixel_tuple(pts[0])
    p2 = to_pixel_tuple(pts[1])
    if p1 is None or p2 is None:
        return
    cv2.line(frame, p1, p2, color, thickness)


def draw_field_overlay(frame, cam_mat, dist, rvec, tvec):
    """Draw known field geometry projected onto the frame."""
    FIELD_LENGTH = 16.541
    FIELD_WIDTH = 8.069

    # --- Field boundary (floor, z=0) ---
    corners = [
        (0, 0, 0),
        (FIELD_LENGTH, 0, 0),
        (FIELD_LENGTH, FIELD_WIDTH, 0),
        (0, FIELD_WIDTH, 0),
    ]
    for i in range(4):
        draw_line_3d(frame, corners[i], corners[(i+1) % 4],
                     cam_mat, dist, rvec, tvec, (255, 255, 0), 2)

    # --- Center line ---
    mid_x = FIELD_LENGTH / 2
    draw_line_3d(frame, (mid_x, 0, 0), (mid_x, FIELD_WIDTH, 0),
                 cam_mat, dist, rvec, tvec, (200, 200, 0), 1)

    # --- AprilTag positions ---
    tag_file = os.path.join(os.path.dirname(__file__), '2026-rebuilt-welded.json')
    if os.path.exists(tag_file):
        with open(tag_file) as f:
            tag_data = json.load(f)

        for tag in tag_data['tags']:
            t = tag['pose']['translation']
            world_pt = np.array([[t['x'], t['y'], t['z']]], dtype=np.float64)
            px = to_pixel_tuple(project_points(world_pt, cam_mat, dist, rvec, tvec)[0])
            if px is None:
                continue

            # Draw tag marker
            cv2.drawMarker(frame, px, (0, 0, 255),
                           cv2.MARKER_DIAMOND, 12, 2)
            cv2.putText(frame, str(tag['ID']), (px[0] + 8, px[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)

    # --- Ground grid (every 2 meters) ---
    for x in np.arange(0, FIELD_LENGTH + 0.1, 2.0):
        draw_line_3d(frame, (x, 0, 0), (x, FIELD_WIDTH, 0),
                     cam_mat, dist, rvec, tvec, (100, 100, 0), 1)
    for y in np.arange(0, FIELD_WIDTH + 0.1, 2.0):
        draw_line_3d(frame, (0, y, 0), (FIELD_LENGTH, y, 0),
                     cam_mat, dist, rvec, tvec, (100, 100, 0), 1)

    # --- Vertical posts at field corners (show z axis) ---
    for corner in corners:
        x, y, _ = corner
        draw_line_3d(frame, (x, y, 0), (x, y, 1.5),
                     cam_mat, dist, rvec, tvec, (0, 255, 0), 1)

    # --- Hub areas: draw vertical lines at hub tag positions to show height ---
    hub_tags = [3, 4, 25, 26]  # tags facing the camera on each hub
    for tag in tag_data['tags']:
        if tag['ID'] in hub_tags:
            t = tag['pose']['translation']
            draw_line_3d(frame, (t['x'], t['y'], 0), (t['x'], t['y'], t['z']),
                         cam_mat, dist, rvec, tvec, (0, 200, 0), 1)


def main():
    calib_path = sys.argv[1] if len(sys.argv) > 1 else 'camera_main.json'
    frame_num = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    view = sys.argv[3] if len(sys.argv) > 3 else 'main'

    cam_mat, dist, rvec, tvec = load_calibration(calib_path)

    cap = cv2.VideoCapture('video.mp4')
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        print(f"Could not read frame {frame_num}")
        return

    if view == 'main':
        view_frame = frame[:720, :]
    elif view == 'pip_left':
        view_frame = frame[720:, :950]
    elif view == 'pip_right':
        view_frame = frame[720:, 970:]
    else:
        print(f"Unknown view: {view}")
        return

    draw_field_overlay(view_frame, cam_mat, dist, rvec, tvec)

    out_path = f'output/calibration_test_{view}_{frame_num}.jpg'
    os.makedirs('output', exist_ok=True)
    cv2.imwrite(out_path, view_frame)
    print(f"Saved calibration overlay to {out_path}")

    # Also try a mid-match frame
    cap = cv2.VideoCapture('video.mp4')
    cap.set(cv2.CAP_PROP_POS_FRAMES, 4200)
    ret, frame2 = cap.read()
    cap.release()
    if ret:
        if view == 'main':
            view2 = frame2[:720, :]
        elif view == 'pip_left':
            view2 = frame2[720:, :950]
        else:
            view2 = frame2[720:, 970:]
        draw_field_overlay(view2, cam_mat, dist, rvec, tvec)
        out_4200 = f'output/calibration_test_{view}_4200.jpg'
        cv2.imwrite(out_4200, view2)
        print(f"Saved calibration overlay for frame 4200 to {out_4200}")


if __name__ == "__main__":
    main()
