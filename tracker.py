import numpy as np
from scipy.optimize import linear_sum_assignment


class KalmanTracker:
    """Kalman filter tracker for a single ball in 2D pixel space.

    State: [x, y, vx, vy]
    Measurement: [x, y]
    Model: constant velocity with process noise to handle acceleration (gravity).
    """

    def __init__(self, detection, track_id, dt=1/60):
        self.id = track_id
        self.dt = dt

        # State [x, y, vx, vy]
        cx, cy = detection['center']
        self.x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)

        # State transition: constant velocity
        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1,  0],
            [0, 0, 0,  1],
        ], dtype=np.float64)

        # Measurement matrix: observe x, y
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float64)

        # Covariance
        self.P = np.diag([10.0, 10.0, 100.0, 100.0])

        # Process noise — tuned for balls under gravity in perspective.
        # Higher values on velocity to accommodate acceleration.
        q_pos = 1.0
        q_vel = 50.0
        self.Q = np.diag([q_pos, q_pos, q_vel, q_vel])

        # Measurement noise
        r = 4.0  # pixels
        self.R = np.diag([r, r])

        # Track state
        self.age = 0             # total frames since creation
        self.hits = 1            # number of matched detections
        self.consecutive_misses = 0
        self.history = [{'center': (cx, cy), 'frame': None}]

    def predict(self):
        """Predict next state."""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.consecutive_misses += 1
        return self.x[:2]

    def update(self, detection):
        """Update state with a matched detection."""
        z = np.array(detection['center'], dtype=np.float64)
        y = z - self.H @ self.x  # innovation
        S = self.H @ self.P @ self.H.T + self.R  # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.hits += 1
        self.consecutive_misses = 0

    @property
    def position(self):
        return (int(self.x[0]), int(self.x[1]))

    @property
    def velocity(self):
        return (self.x[2], self.x[3])


class MultiTracker:
    """Multi-object tracker using Kalman filters and Hungarian assignment."""

    def __init__(self, dt=1/60, max_distance=80, min_hits_to_confirm=3,
                 max_misses_to_delete=10):
        self.dt = dt
        self.max_distance = max_distance
        self.min_hits_to_confirm = min_hits_to_confirm
        self.max_misses_to_delete = max_misses_to_delete
        self.tracks = []
        self.next_id = 0
        self.frame_idx = 0

    def update(self, detections, frame_idx=None):
        """Process a new frame's detections. Returns list of active tracks."""
        if frame_idx is not None:
            self.frame_idx = frame_idx

        # 1. Predict all existing tracks
        for track in self.tracks:
            track.predict()

        # 2. Build cost matrix (distance between predictions and detections)
        if self.tracks and detections:
            cost = np.zeros((len(self.tracks), len(detections)))
            for i, track in enumerate(self.tracks):
                pred = track.position
                for j, det in enumerate(detections):
                    dx = pred[0] - det['center'][0]
                    dy = pred[1] - det['center'][1]
                    cost[i, j] = np.sqrt(dx*dx + dy*dy)

            # 3. Hungarian assignment
            row_idx, col_idx = linear_sum_assignment(cost)

            matched_tracks = set()
            matched_dets = set()

            for r, c in zip(row_idx, col_idx):
                if cost[r, c] <= self.max_distance:
                    self.tracks[r].update(detections[c])
                    self.tracks[r].history.append({
                        'center': detections[c]['center'],
                        'frame': self.frame_idx,
                    })
                    matched_tracks.add(r)
                    matched_dets.add(c)

            unmatched_dets = [j for j in range(len(detections))
                             if j not in matched_dets]
        else:
            unmatched_dets = list(range(len(detections)))

        # 4. Create new tracks for unmatched detections
        for j in unmatched_dets:
            track = KalmanTracker(detections[j], self.next_id, self.dt)
            track.history[-1]['frame'] = self.frame_idx
            self.tracks.append(track)
            self.next_id += 1

        # 5. Remove dead tracks
        self.tracks = [t for t in self.tracks
                       if t.consecutive_misses <= self.max_misses_to_delete]

        # 6. Return confirmed tracks
        return self.confirmed_tracks()

    def confirmed_tracks(self):
        """Return tracks that have been matched enough times to be real."""
        return [t for t in self.tracks
                if t.hits >= self.min_hits_to_confirm]

    def all_tracks(self):
        return self.tracks
