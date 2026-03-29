import cv2
import numpy as np
import json
import sys


def load_points(json_path):
    """Load calibration points from point picker output."""
    with open(json_path) as f:
        data = json.load(f)

    image_points = []
    world_points = []
    labels = []
    for pt in data['points']:
        image_points.append(pt['pixel'])
        world_points.append(pt['world'])
        labels.append(pt.get('label', ''))

    image_size = tuple(data['image_size'])  # (w, h)
    return (np.array(image_points, dtype=np.float64),
            np.array(world_points, dtype=np.float64),
            labels, image_size)


def calibrate_from_points(json_path, initial_focal_length=None):
    """Estimate camera intrinsics and extrinsics from 2D-3D correspondences.

    With enough points (6+), we can estimate both intrinsics and extrinsics.
    With fewer points, we assume intrinsics and only solve for extrinsics.
    """
    image_points, world_points, labels, (w, h) = load_points(json_path)
    n_points = len(image_points)

    print(f"Loaded {n_points} calibration points from {json_path}")
    print(f"Image size: {w}x{h}")
    print()

    for i, (ip, wp, label) in enumerate(zip(image_points, world_points, labels)):
        print(f"  {label}: pixel=({ip[0]:.0f}, {ip[1]:.0f}) "
              f"world=({wp[0]:.3f}, {wp[1]:.3f}, {wp[2]:.3f})")
    print()

    if n_points < 4:
        print("ERROR: Need at least 4 points for calibration.")
        return None

    # Initial camera matrix estimate
    if initial_focal_length:
        fx = fy = initial_focal_length
    else:
        # Rough estimate: focal length ~ image width (typical for broadcast cameras)
        fx = fy = w * 1.0

    cx, cy = w / 2, h / 2
    camera_matrix = np.array([
        [fx, 0, cx],
        [0, fy, cy],
        [0,  0,  1],
    ], dtype=np.float64)

    dist_coeffs = np.zeros(5, dtype=np.float64)

    if n_points >= 6:
        # Enough points to estimate intrinsics too
        print("=== Full calibration (intrinsics + extrinsics) ===")
        print(f"Initial focal length estimate: {fx:.0f}px")

        # Use solvePnP first to get initial extrinsics
        success, rvec, tvec = cv2.solvePnP(
            world_points, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if not success:
            print("solvePnP failed!")
            return None

        # Now refine with calibrateCamera to also optimize intrinsics
        ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
            [world_points.reshape(-1, 1, 3).astype(np.float32)],
            [image_points.reshape(-1, 1, 2).astype(np.float32)],
            (w, h),
            camera_matrix,
            dist_coeffs,
            flags=(cv2.CALIB_USE_INTRINSIC_GUESS |
                   cv2.CALIB_FIX_ASPECT_RATIO |
                   cv2.CALIB_FIX_TANGENT_DIST),
        )
        rvec = rvecs[0]
        tvec = tvecs[0]
        print(f"Reprojection error (RMS): {ret:.2f} pixels")
    else:
        # Not enough for intrinsics — solve extrinsics only
        print("=== Extrinsics only (assuming estimated intrinsics) ===")
        print(f"Assumed focal length: {fx:.0f}px")

        success, rvec, tvec = cv2.solvePnP(
            world_points, image_points, camera_matrix, dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not success:
            print("solvePnP failed!")
            return None

    # Convert rotation vector to matrix
    R, _ = cv2.Rodrigues(rvec)

    # Camera position in world coordinates
    camera_pos = -R.T @ tvec.flatten()

    print(f"\n=== Camera Intrinsics ===")
    print(f"Focal length: fx={camera_matrix[0,0]:.1f} fy={camera_matrix[1,1]:.1f} px")
    print(f"Principal point: cx={camera_matrix[0,2]:.1f} cy={camera_matrix[1,2]:.1f}")
    print(f"Distortion: {dist_coeffs.flatten()}")

    print(f"\n=== Camera Extrinsics ===")
    print(f"Camera position (world): "
          f"x={camera_pos[0]:.3f} y={camera_pos[1]:.3f} z={camera_pos[2]:.3f} m")
    print(f"Rotation matrix:\n{R}")

    # Reprojection check
    projected, _ = cv2.projectPoints(world_points, rvec, tvec,
                                      camera_matrix, dist_coeffs)
    projected = projected.reshape(-1, 2)
    errors = np.linalg.norm(projected - image_points, axis=1)

    print(f"\n=== Reprojection Errors ===")
    for i, (label, err) in enumerate(zip(labels, errors)):
        print(f"  {label}: {err:.2f} px")
    print(f"  Mean: {errors.mean():.2f} px")
    print(f"  Max:  {errors.max():.2f} px")

    # Save calibration result
    result = {
        'camera_matrix': camera_matrix.tolist(),
        'dist_coeffs': dist_coeffs.flatten().tolist(),
        'rvec': rvec.flatten().tolist(),
        'tvec': tvec.flatten().tolist(),
        'camera_position_world': camera_pos.tolist(),
        'rotation_matrix': R.tolist(),
        'image_size': [w, h],
        'reprojection_error_mean': float(errors.mean()),
        'reprojection_error_max': float(errors.max()),
        'n_points': n_points,
    }

    out_path = json_path.replace('calibration_', 'camera_').replace('_points', '')
    with open(out_path, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nCalibration saved to {out_path}")

    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python calibrate_camera.py <points_json> [focal_length]")
        print("  e.g.: python calibrate_camera.py calibration_main.json")
        print("  e.g.: python calibrate_camera.py calibration_main.json 1200")
        sys.exit(1)

    json_path = sys.argv[1]
    focal = float(sys.argv[2]) if len(sys.argv) > 2 else None
    calibrate_from_points(json_path, focal)
