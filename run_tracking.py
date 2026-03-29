import cv2
import json
import numpy as np
import os
import sys

from detect_balls import detect_balls_in_flight, FRAME_GAP


TRACK_COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
    (0, 128, 255), (255, 0, 128), (128, 0, 255), (0, 255, 128),
]

FIELD_LENGTH = 16.541
FIELD_WIDTH = 8.069
GRAVITY = 9.81
DEBUG_OVERLAY = True
SPAWN_PAIR_MAX_SEPARATION = 0.55
SPAWN_RAY_ERROR_MAX = 0.45
TRACK_PREDICTION_MAX_DISTANCE = 1.0
TENTATIVE_TRACK_PREDICTION_MAX_DISTANCE = 2.0
SPAWN_NEAR_EXISTING_TRACK_DISTANCE = 1.25
DEFAULT_VIDEO_PATH = "videos/2026-03-28 23-17-29.mp4"

VIEW_GATES = {
    "main": {"reproj_threshold": 45.0, "score_weight": 12.0},
    "pip_left": {"reproj_threshold": 38.0, "score_weight": 10.0},
    "pip_right": {"reproj_threshold": 38.0, "score_weight": 10.0},
}

VIEW_SPECS = [
    {
        "name": "main",
        "calibration": "camera_main.json",
        "crop": lambda frame: frame[:720, :1920],
        "offset": (0, 0),
    },
    {
        "name": "pip_left",
        "calibration": "camera_pip_left.json",
        "crop": lambda frame: frame[720:, :950],
        "offset": (0, 720),
    },
    {
        "name": "pip_right",
        "calibration": "camera_pip_right.json",
        "crop": lambda frame: frame[720:, 970:],
        "offset": (970, 720),
    },
]


def get_color(track_id):
    return TRACK_COLORS[track_id % len(TRACK_COLORS)]


def resolve_video_path(video_path):
    if os.path.exists(video_path):
        return video_path
    alt_path = os.path.join(os.path.dirname(__file__), video_path)
    if os.path.exists(alt_path):
        return alt_path
    raise FileNotFoundError(f"Could not find video file: {video_path}")


def load_camera(calibration_path):
    with open(calibration_path) as f:
        data = json.load(f)

    camera_matrix = np.array(data["camera_matrix"], dtype=np.float64)
    dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float64)
    rvec = np.array(data["rvec"], dtype=np.float64)
    tvec = np.array(data["tvec"], dtype=np.float64).reshape(3, 1)
    rotation_matrix = np.array(data["rotation_matrix"], dtype=np.float64)
    camera_position = -rotation_matrix.T @ tvec

    return {
        "camera_matrix": camera_matrix,
        "dist_coeffs": dist_coeffs,
        "rvec": rvec,
        "tvec": tvec,
        "rotation_matrix": rotation_matrix,
        "camera_position": camera_position.reshape(3),
        "reprojection_error_mean": float(data.get("reprojection_error_mean", 0.0)),
        "image_size": tuple(data.get("image_size", [0, 0])),
    }


def build_views():
    views = []
    base_dir = os.path.dirname(__file__)
    for spec in VIEW_SPECS:
        calib_path = os.path.join(base_dir, spec["calibration"])
        view = dict(spec)
        view["camera"] = load_camera(calib_path)
        view["crop_shape"] = view["camera"]["image_size"]
        views.append(view)
    return views


def pixel_to_world_ray(camera, pixel):
    pts = np.array([[pixel]], dtype=np.float64)
    undistorted = cv2.undistortPoints(
        pts, camera["camera_matrix"], camera["dist_coeffs"]
    )
    x, y = undistorted[0, 0]
    ray_cam = np.array([x, y, 1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)

    ray_world = camera["rotation_matrix"].T @ ray_cam
    ray_world /= np.linalg.norm(ray_world)
    origin_world = camera["camera_position"]
    return origin_world, ray_world


def project_world_point(camera, point_world):
    pts = np.array([point_world], dtype=np.float64)
    projected, _ = cv2.projectPoints(
        pts,
        camera["rvec"],
        camera["tvec"],
        camera["camera_matrix"],
        camera["dist_coeffs"],
    )
    return projected.reshape(-1, 2)[0]


def is_point_in_view(view, point):
    projected = project_world_point(view["camera"], point)
    x, y = float(projected[0]), float(projected[1])
    crop = view["crop_shape"]
    return 0 <= x < crop[0] and 0 <= y < crop[1], projected


def triangulate_rays(ray_observations):
    a = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)

    for obs in ray_observations:
        origin = obs["ray_origin"]
        direction = obs["ray_direction"]
        weight = obs.get("weight", 1.0)
        projector = np.eye(3) - np.outer(direction, direction)
        a += weight * projector
        b += weight * (projector @ origin)

    try:
        point = np.linalg.solve(a, b)
    except np.linalg.LinAlgError:
        point, *_ = np.linalg.lstsq(a, b, rcond=None)

    return point


def point_to_ray_distance(point, origin, direction):
    delta = point - origin
    return np.linalg.norm(np.cross(delta, direction))


def closest_point_between_rays(origin_a, dir_a, origin_b, dir_b):
    w0 = origin_a - origin_b
    a = np.dot(dir_a, dir_a)
    b = np.dot(dir_a, dir_b)
    c = np.dot(dir_b, dir_b)
    d = np.dot(dir_a, w0)
    e = np.dot(dir_b, w0)
    denom = a * c - b * b

    if abs(denom) < 1e-9:
        point = triangulate_rays([
            {"ray_origin": origin_a, "ray_direction": dir_a},
            {"ray_origin": origin_b, "ray_direction": dir_b},
        ])
        return point, float("inf"), 0.0, 0.0

    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    point_a = origin_a + s * dir_a
    point_b = origin_b + t * dir_b
    midpoint = 0.5 * (point_a + point_b)
    separation = np.linalg.norm(point_a - point_b)
    return midpoint, separation, s, t


def is_reasonable_world_point(point):
    x, y, z = point
    return (
        -1.0 <= x <= FIELD_LENGTH + 1.0
        and -1.0 <= y <= FIELD_WIDTH + 1.0
        and -0.5 <= z <= 5.0
    )


def detect_view(view, frame, prev_frame):
    current = view["crop"](frame)
    previous = view["crop"](prev_frame)
    detections, _, _ = detect_balls_in_flight(current, previous, view_name=view["name"])

    enriched = []
    for det_idx, det in enumerate(detections):
        center = det["center"]
        ray_origin, ray_direction = pixel_to_world_ray(view["camera"], center)
        score = det.get("score", 1.0)
        enriched.append({
            **det,
            "id": f"{view['name']}:{det_idx}",
            "view_name": view["name"],
            "view_offset": view["offset"],
            "ray_origin": ray_origin,
            "ray_direction": ray_direction,
            "weight": score / max(view["camera"]["reprojection_error_mean"], 0.5),
        })

    return enriched


def build_3d_detections(detections_by_view, excluded_ids=None):
    excluded_ids = set() if excluded_ids is None else set(excluded_ids)
    all_detections = [
        det
        for view_name in detections_by_view
        for det in detections_by_view[view_name]
        if det["id"] not in excluded_ids
    ]

    pair_candidates = []
    for i in range(len(all_detections)):
        det_a = all_detections[i]
        for j in range(i + 1, len(all_detections)):
            det_b = all_detections[j]
            if det_a["view_name"] == det_b["view_name"]:
                continue

            point, separation, ta, tb = closest_point_between_rays(
                det_a["ray_origin"], det_a["ray_direction"],
                det_b["ray_origin"], det_b["ray_direction"],
            )
            if ta <= 0 or tb <= 0:
                continue
            if separation > SPAWN_PAIR_MAX_SEPARATION:
                continue
            if not is_reasonable_world_point(point):
                continue

            pair_candidates.append({
                "point": point,
                "pair_error": separation,
                "detections": [det_a, det_b],
                "views": {det_a["view_name"], det_b["view_name"]},
            })

    pair_candidates.sort(key=lambda cand: cand["pair_error"])

    used_ids = set()
    fused = []

    for candidate in pair_candidates:
        det_ids = {det["id"] for det in candidate["detections"]}
        if det_ids & used_ids:
            continue

        chosen = list(candidate["detections"])
        remaining_views = {
            name for name in detections_by_view
            if name not in candidate["views"]
        }

        for view_name in remaining_views:
            best_extra = None
            best_error = 0.35
            for det in detections_by_view[view_name]:
                if det["id"] in used_ids:
                    continue
                error = point_to_ray_distance(
                    candidate["point"], det["ray_origin"], det["ray_direction"]
                )
                if error < best_error:
                    best_error = error
                    best_extra = det

            if best_extra is not None:
                chosen.append(best_extra)

        point = triangulate_rays(chosen)
        errors = [
            point_to_ray_distance(point, det["ray_origin"], det["ray_direction"])
            for det in chosen
        ]
        if max(errors) > SPAWN_RAY_ERROR_MAX or not is_reasonable_world_point(point):
            continue

        for det in chosen:
            used_ids.add(det["id"])

        fused.append({
            "world": point,
            "views": [det["view_name"] for det in chosen],
            "ray_error_mean": float(np.mean(errors)),
            "ray_error_max": float(np.max(errors)),
            "source_detections": chosen,
        })

    return fused


class WorldTrack:
    def __init__(self, detection, track_id, dt):
        self.id = track_id
        self.dt = dt
        self.x = np.array([*detection["world"], 0.0, 0.0, 0.0], dtype=np.float64)
        self.F = np.array([
            [1, 0, 0, dt, 0, 0],
            [0, 1, 0, 0, dt, 0],
            [0, 0, 1, 0, 0, dt],
            [0, 0, 0, 1,  0, 0],
            [0, 0, 0, 0,  1, 0],
            [0, 0, 0, 0,  0, 1],
        ], dtype=np.float64)
        self.H = np.array([
            [1, 0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0, 0],
            [0, 0, 1, 0, 0, 0],
        ], dtype=np.float64)
        self.P = np.diag([0.5, 0.5, 0.5, 3.0, 3.0, 3.0])
        self.Q = np.diag([0.02, 0.02, 0.05, 1.5, 1.5, 2.0])
        self.R = np.diag([0.08, 0.08, 0.12])
        self.hits = 1
        self.age = 0
        self.consecutive_misses = 0
        self.history = [{
            "world": tuple(detection["world"]),
            "frame": None,
            "views": tuple(detection["views"]),
        }]
        self.last_views = tuple(detection["views"])
        self.debug_support = {}

    def predict(self):
        self.x = self.F @ self.x
        self.x[2] -= 0.5 * GRAVITY * self.dt * self.dt
        self.x[5] -= GRAVITY * self.dt
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.consecutive_misses += 1
        return self.x[:3]

    def update(self, detection):
        z = np.array(detection["world"], dtype=np.float64)
        y = z - self.H @ self.x
        s = self.H @ self.P @ self.H.T + self.R
        k = self.P @ self.H.T @ np.linalg.inv(s)
        self.x = self.x + k @ y
        self.P = (np.eye(6) - k @ self.H) @ self.P
        self.hits += 1
        self.consecutive_misses = 0
        self.last_views = tuple(detection["views"])

    @property
    def world_position(self):
        return self.x[:3].copy()

    @property
    def world_velocity(self):
        return self.x[3:].copy()

    def seed_velocity_from_detection(self, detection):
        prev_world = np.array(self.history[-1]["world"], dtype=np.float64)
        curr_world = np.array(detection["world"], dtype=np.float64)
        velocity = (curr_world - prev_world) / max(self.dt, 1e-6)
        self.x[3:] = velocity

    def seed_velocity_from_track(self, other_track):
        prev_world = np.array(self.history[-1]["world"], dtype=np.float64)
        curr_world = other_track.world_position
        velocity = (curr_world - prev_world) / max(self.dt, 1e-6)
        self.x[3:] = velocity


class WorldMultiTracker:
    def __init__(self, dt, max_distance=1.5, min_hits_to_confirm=2, max_misses_to_delete=8):
        self.dt = dt
        self.max_distance = max_distance
        self.min_hits_to_confirm = min_hits_to_confirm
        self.max_misses_to_delete = max_misses_to_delete
        self.tracks = []
        self.next_id = 0
        self.frame_idx = 0
        self.last_frame_3d_count = 0
        self.last_spawn_detections = []

    def _best_detection_for_track(self, track, view, detections, used_ids):
        visible, projected = is_point_in_view(view, track.world_position)
        if not visible:
            return {"projected": projected, "visible": False, "detection": None}

        px, py = float(projected[0]), float(projected[1])
        gate = VIEW_GATES.get(view["name"], VIEW_GATES["main"])
        threshold = gate["reproj_threshold"]
        if track.hits <= 2:
            threshold *= 1.5
        best = None
        best_cost = threshold

        for det in detections:
            if det["id"] in used_ids:
                continue
            dx = det["center"][0] - px
            dy = det["center"][1] - py
            reproj_error = float(np.hypot(dx, dy))
            if reproj_error > threshold:
                continue

            depth_cost = 1.0 / max(det.get("score", 0.1), 0.1)
            cost = reproj_error + gate["score_weight"] * depth_cost
            if cost < best_cost:
                best_cost = cost
                best = {
                    "detection": det,
                    "projected": projected,
                    "reprojection_error": reproj_error,
                    "visible": True,
                }

        if best is None:
            return {"projected": projected, "visible": True, "detection": None}
        return best

    def _triangulate_track_update(self, track, views, detections_by_view, used_ids):
        support = []
        debug_support = {}
        for view in views:
            match = self._best_detection_for_track(
                track, view, detections_by_view[view["name"]], used_ids
            )
            debug_support[view["name"]] = match
            if match is not None and match.get("detection") is not None:
                support.append(match)

        if len(support) < 2:
            return None

        chosen = [item["detection"] for item in support]
        point = triangulate_rays(chosen)
        if not is_reasonable_world_point(point):
            return None

        prediction_error = np.linalg.norm(point - track.world_position)
        prediction_gate = (
            TENTATIVE_TRACK_PREDICTION_MAX_DISTANCE
            if track.hits <= 2
            else min(self.max_distance, TRACK_PREDICTION_MAX_DISTANCE)
        )
        if prediction_error > prediction_gate:
            return None

        ray_errors = [
            point_to_ray_distance(point, det["ray_origin"], det["ray_direction"])
            for det in chosen
        ]
        ray_error_gate = 0.65 if track.hits <= 2 else 0.5
        if max(ray_errors) > ray_error_gate:
            return None

        return {
            "world": point,
            "views": [det["view_name"] for det in chosen],
            "ray_error_mean": float(np.mean(ray_errors)),
            "ray_error_max": float(np.max(ray_errors)),
            "source_detections": chosen,
            "prediction_error": float(prediction_error),
            "debug_support": debug_support,
        }

    def _is_near_existing_track(self, detection):
        point = np.array(detection["world"], dtype=np.float64)
        for track in self.tracks:
            if np.linalg.norm(track.world_position - point) <= SPAWN_NEAR_EXISTING_TRACK_DISTANCE:
                return True
        return False

    def _try_seed_spawn_velocity(self, detection):
        if not self.tracks:
            return None

        point = np.array(detection["world"], dtype=np.float64)
        best_track = None
        best_distance = 1.8

        for track in self.tracks:
            if track.hits > 2:
                continue
            distance = np.linalg.norm(track.world_position - point)
            if distance < best_distance:
                best_distance = distance
                best_track = track

        return best_track

    def update(self, detections_by_view, views, frame_idx=None):
        if frame_idx is not None:
            self.frame_idx = frame_idx

        for track in self.tracks:
            track.predict()

        used_detection_ids = set()
        track_matches = []

        for track_idx, track in enumerate(self.tracks):
            update = self._triangulate_track_update(track, views, detections_by_view, used_detection_ids)
            if update is None:
                continue

            score = update["prediction_error"] + 2.0 * update["ray_error_mean"]
            track_matches.append((score, track_idx, update))

        track_matches.sort(key=lambda item: item[0])
        matched_tracks = set()

        for _, track_idx, update in track_matches:
            track = self.tracks[track_idx]
            det_ids = {det["id"] for det in update["source_detections"]}
            if track_idx in matched_tracks or det_ids & used_detection_ids:
                continue

            if track.hits == 1:
                track.seed_velocity_from_detection(update)
            track.update(update)
            track.history.append({
                "world": tuple(update["world"]),
                "frame": self.frame_idx,
                "views": tuple(update["views"]),
            })
            track.debug_support = update["debug_support"]
            matched_tracks.add(track_idx)
            used_detection_ids.update(det_ids)

        spawn_detections = build_3d_detections(detections_by_view, excluded_ids=used_detection_ids)
        spawn_detections = [
            det for det in spawn_detections
            if not self._is_near_existing_track(det)
        ]
        self.last_frame_3d_count = len(matched_tracks) + len(spawn_detections)
        self.last_spawn_detections = spawn_detections
        for det in spawn_detections:
            track = WorldTrack(det, self.next_id, self.dt)
            track.history[-1]["frame"] = self.frame_idx
            seed_track = self._try_seed_spawn_velocity(det)
            if seed_track is not None:
                track.seed_velocity_from_track(seed_track)
            track.debug_support = {
                src["view_name"]: {
                    "projected": project_world_point(
                        next(view for view in views if view["name"] == src["view_name"])["camera"],
                        det["world"],
                    ),
                    "visible": True,
                    "detection": src,
                    "reprojection_error": float(np.hypot(
                        src["center"][0] - project_world_point(
                            next(view for view in views if view["name"] == src["view_name"])["camera"],
                            det["world"],
                        )[0],
                        src["center"][1] - project_world_point(
                            next(view for view in views if view["name"] == src["view_name"])["camera"],
                            det["world"],
                        )[1],
                    )),
                }
                for src in det["source_detections"]
            }
            self.tracks.append(track)
            self.next_id += 1

        self.tracks = [
            track for track in self.tracks
            if track.consecutive_misses <= self.max_misses_to_delete
        ]
        return self.confirmed_tracks()

    def confirmed_tracks(self):
        return [track for track in self.tracks if track.hits >= self.min_hits_to_confirm]

    def all_tracks(self):
        return self.tracks


def draw_topdown_panel(panel, tracks):
    if panel is None:
        return

    panel[:] = (28, 28, 28)
    h, w = panel.shape[:2]
    margin = 24

    cv2.rectangle(panel, (margin, margin), (w - margin, h - margin), (220, 220, 220), 1)
    cv2.putText(panel, "Top View", (margin, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    for track in tracks:
        x, y, z = track.world_position
        px = int(round(margin + (x / FIELD_LENGTH) * (w - 2 * margin)))
        py = int(round(margin + (y / FIELD_WIDTH) * (h - 2 * margin)))
        color = get_color(track.id)
        cv2.circle(panel, (px, py), 5, color, -1)
        cv2.putText(panel, f"{track.id} z={z:.2f}", (px + 8, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)


def draw_tracks(frame, views, detections_by_view, tracks):
    annotated = frame.copy()

    for view in views:
        for det in detections_by_view[view["name"]]:
            offset_x, offset_y = det["view_offset"]
            cx, cy = det["center"]
            radius = max(4, int(det["radius"]))
            cv2.circle(annotated, (offset_x + cx, offset_y + cy), radius, (0, 255, 255), 2)

    for track in tracks:
        color = get_color(track.id)
        point = track.world_position
        vx, vy, vz = track.world_velocity

        for view in views:
            projected = project_world_point(view["camera"], point)
            px = int(round(projected[0])) + view["offset"][0]
            py = int(round(projected[1])) + view["offset"][1]

            local_x = px - view["offset"][0]
            local_y = py - view["offset"][1]
            crop = view["crop"](frame)
            crop_h, crop_w = crop.shape[:2]
            if 0 <= local_x < crop_w and 0 <= local_y < crop_h:
                cv2.circle(annotated, (px, py), 8, color, 2)
                cv2.putText(
                    annotated,
                    f"ID:{track.id} z={point[2]:.2f}",
                    (px + 8, py - 8),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                )

            if DEBUG_OVERLAY:
                debug = track.debug_support.get(view["name"], {})
                pred = debug.get("projected")
                if pred is not None:
                    pred_px = int(round(float(pred[0]))) + view["offset"][0]
                    pred_py = int(round(float(pred[1]))) + view["offset"][1]
                    local_x = pred_px - view["offset"][0]
                    local_y = pred_py - view["offset"][1]
                    if 0 <= local_x < crop_w and 0 <= local_y < crop_h:
                        cv2.drawMarker(
                            annotated,
                            (pred_px, pred_py),
                            color,
                            cv2.MARKER_CROSS,
                            10,
                            1,
                        )

                matched_det = debug.get("detection")
                if matched_det is not None:
                    mx = matched_det["center"][0] + view["offset"][0]
                    my = matched_det["center"][1] + view["offset"][1]
                    cv2.circle(annotated, (mx, my), 5, color, 1)
                    if pred is not None:
                        cv2.line(annotated, (pred_px, pred_py), (mx, my), color, 1)
                    reproj_err = debug.get("reprojection_error", 0.0)
                    cv2.putText(
                        annotated,
                        f"{track.id}:{reproj_err:.1f}",
                        (mx + 6, my + 12),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.35,
                        color,
                        1,
                    )

        history = track.history[-20:]
        if len(history) >= 2:
            main_view = next(view for view in views if view["name"] == "main")
            trail = []
            for sample in history:
                projected = project_world_point(main_view["camera"], sample["world"])
                trail.append((int(round(projected[0])), int(round(projected[1]))))
            for idx in range(1, len(trail)):
                cv2.line(annotated, trail[idx - 1], trail[idx], color, 2)

        summary = (
            f"Track {track.id}: "
            f"x={point[0]:.2f} y={point[1]:.2f} z={point[2]:.2f} "
            f"v=({vx:.2f}, {vy:.2f}, {vz:.2f})"
        )
        cv2.putText(annotated, summary, (20, 160 + 24 * (track.id % 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    panel_w = 360
    panel_h = 220
    panel = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    draw_topdown_panel(panel, tracks)
    annotated[10:10 + panel_h, annotated.shape[1] - panel_w - 10:annotated.shape[1] - 10] = panel

    return annotated


def write_track_summary(output_dir, tracker):
    summary_path = os.path.join(output_dir, "track_summary.txt")
    with open(summary_path, "w") as f:
        for track in tracker.all_tracks():
            if track.hits < 5:
                continue
            first = track.history[0]
            last = track.history[-1]
            first_world = np.array(first["world"], dtype=np.float64)
            last_world = np.array(last["world"], dtype=np.float64)
            displacement = np.linalg.norm(last_world - first_world)
            f.write(
                f"Track {track.id}: {len(track.history)} pts, "
                f"frames {first['frame']}-{last['frame']}, "
                f"start=({first_world[0]:.3f}, {first_world[1]:.3f}, {first_world[2]:.3f}) "
                f"end=({last_world[0]:.3f}, {last_world[1]:.3f}, {last_world[2]:.3f}) "
                f"hits={track.hits} disp={displacement:.3f}m\n"
            )
    return summary_path


def run_tracking(video_path, start_frame=3000, end_frame=5000, output_dir="tracking_output"):
    os.makedirs(output_dir, exist_ok=True)

    video_path = resolve_video_path(video_path)
    views = build_views()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        cap.release()
        raise RuntimeError(
            f"Video opened but reported invalid FPS ({fps}) for: {video_path}"
        )
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    end_frame = min(end_frame, total_frames)

    tracker = WorldMultiTracker(dt=1 / fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(
        os.path.join(output_dir, "tracked.mp4"),
        fourcc,
        fps,
        (width, height),
    )

    max_concurrent = 0

    for frame_idx in range(start_frame, end_frame):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break

        prev_idx = max(0, frame_idx - FRAME_GAP)
        cap.set(cv2.CAP_PROP_POS_FRAMES, prev_idx)
        ret_prev, prev_frame = cap.read()
        if not ret_prev:
            prev_frame = frame

        detections_by_view = {
            view["name"]: detect_view(view, frame, prev_frame)
            for view in views
        }
        confirmed_tracks = tracker.update(detections_by_view, views, frame_idx)
        annotated = draw_tracks(frame, views, detections_by_view, confirmed_tracks)

        all_tracks = tracker.all_tracks()
        max_concurrent = max(max_concurrent, len(confirmed_tracks))
        total_2d = sum(len(dets) for dets in detections_by_view.values())

        cv2.putText(annotated, f"Frame: {frame_idx}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"2D detections: {total_2d}", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"3D updates/spawns: {tracker.last_frame_3d_count}", (10, 90),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Active 3D tracks: {len(confirmed_tracks)}", (10, 120),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(annotated, f"Total tracks: {len(all_tracks)}", (10, 150),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        out.write(annotated)

        if frame_idx % 60 == 0:
            counts = ", ".join(
                f"{view_name}:{len(detections_by_view[view_name])}"
                for view_name in detections_by_view
            )
            print(
                f"Frame {frame_idx}/{end_frame}: "
                f"2D [{counts}] -> 3D {tracker.last_frame_3d_count}, tracks {len(confirmed_tracks)}"
            )
            cv2.imwrite(os.path.join(output_dir, f"frame_{frame_idx:05d}.jpg"), annotated)

    cap.release()
    out.release()

    print(f"\nDone. {tracker.next_id} total 3D tracks created.")
    print(f"Max concurrent active tracks: {max_concurrent}")
    print(f"Output video: {output_dir}/tracked.mp4")

    summary_path = write_track_summary(output_dir, tracker)
    print(f"Track summaries: {summary_path}")


if __name__ == "__main__":
    video_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_VIDEO_PATH
    start = int(sys.argv[2]) if len(sys.argv) > 2 else 3000
    end = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
    run_tracking(video_path, start, end)
