import cv2
import numpy as np
import json
import sys
import os

INSTRUCTIONS = """
=== Dual Point Picker: Field Map + Camera Image ===

Click a point on the FIELD MAP (left window), then click the matching
point on the CAMERA IMAGE (right window).

Controls:
  Left click on field map  -> sets the 3D world point (x, y at z=0 for floor)
  Left click on camera     -> sets the 2D pixel point
  Right click (either)     -> remove last point pair
  'z'                      -> toggle zoom on camera image
  'g'                      -> toggle ground plane (z=0) vs elevated mode
  'e'                      -> enter custom z height for next point
  's'                      -> save points
  'q' / ESC                -> quit (auto-saves)
  'h'                      -> print this help
"""

FIELD_LENGTH = 16.541
FIELD_WIDTH = 8.069

# Field layout image file
FIELD_IMAGE_FILE = 'FE-2026-_REBUILT_Playing_Field_With_Fuel_With_Background.png'

# Field boundary in the layout image (pixels) — determined by probing the image
# In the image: RED alliance is on the LEFT, BLUE is on the RIGHT
# For this picker view, x=0 is the blue wall (right side) and y=0 is the top edge.
FIELD_IMG_LEFT = 16    # pixel x of red alliance wall (x=FIELD_LENGTH in world)
FIELD_IMG_RIGHT = 587  # pixel x of blue alliance wall (x=0 in world)
FIELD_IMG_TOP = 0      # pixel y of top wall (y=0 in world)
FIELD_IMG_BOTTOM = 314 # pixel y of bottom wall (y=FIELD_WIDTH in world)


class DualPicker:
    def __init__(self, image_path, output_path='calibration_main.json'):
        self.cam_image_orig = cv2.imread(image_path)
        if self.cam_image_orig is None:
            raise FileNotFoundError(f"Could not load: {image_path}")

        self.cam_h, self.cam_w = self.cam_image_orig.shape[:2]
        self.output_path = output_path
        self.field_display_scale = 2.0

        # Build field map image from the actual field layout artwork.
        self.field_image_orig = self._draw_field_map()
        self.field_h, self.field_w = self.field_image_orig.shape[:2]

        # State
        self.points = []  # list of {'pixel': (x,y), 'world': (x,y,z), 'label': str}
        self.pending_world = None  # world coord waiting for pixel click
        self.current_z = 0.0  # z height for floor points
        self.zoomed = False
        self.zoom_center = (self.cam_w // 2, self.cam_h // 2)
        self.zoom_factor = 3

        # Load AprilTags
        self.apriltags = self._load_apriltags()

        # Window names
        self.field_win = "Field Map (click here first)"
        self.cam_win = "Camera Image (click matching point)"

    def _load_apriltags(self):
        tags = {}
        json_path = os.path.join(os.path.dirname(__file__), '2026-rebuilt-welded.json')
        if os.path.exists(json_path):
            with open(json_path) as f:
                data = json.load(f)
            for tag in data['tags']:
                t = tag['pose']['translation']
                tags[tag['ID']] = (t['x'], t['y'], t['z'])
        return tags

    def _draw_field_map(self):
        """Render the field layout image with calibration guides."""
        field_path = os.path.join(os.path.dirname(__file__), FIELD_IMAGE_FILE)
        field_image = cv2.imread(field_path, cv2.IMREAD_COLOR)

        if field_image is None:
            raise FileNotFoundError(f"Could not load field image: {field_path}")

        img = field_image.copy()

        # Field boundary used for precise world<->image coordinate conversion.
        cv2.rectangle(img, (FIELD_IMG_LEFT, FIELD_IMG_TOP),
                      (FIELD_IMG_RIGHT, FIELD_IMG_BOTTOM), (255, 255, 255), 1)

        # Grid every 1 meter, aligned to the measured field bounds in the layout.
        for x_m in range(int(FIELD_LENGTH) + 1):
            px, _ = self._world_to_field_px(x_m, 0)
            cv2.line(img, (px, FIELD_IMG_TOP), (px, FIELD_IMG_BOTTOM), (60, 60, 60), 1)
            if x_m % 2 == 0:
                cv2.putText(img, f"{x_m}m", (px + 2, FIELD_IMG_BOTTOM - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)
        for y_m in range(int(FIELD_WIDTH) + 1):
            _, py = self._world_to_field_px(0, y_m)
            cv2.line(img, (FIELD_IMG_LEFT, py), (FIELD_IMG_RIGHT, py), (60, 60, 60), 1)
            if y_m % 2 == 0:
                cv2.putText(img, f"{y_m}m", (FIELD_IMG_LEFT + 4, py - 3),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (120, 120, 120), 1)

        # Center line
        mid_px, _ = self._world_to_field_px(FIELD_LENGTH / 2, 0)
        cv2.line(img, (mid_px, FIELD_IMG_TOP), (mid_px, FIELD_IMG_BOTTOM), (100, 100, 100), 2)

        # Alliance wall labels in FRC coordinates.
        blue_px, _ = self._world_to_field_px(0, 0)
        red_px, _ = self._world_to_field_px(FIELD_LENGTH, 0)
        cv2.line(img, (blue_px, FIELD_IMG_TOP), (blue_px, FIELD_IMG_BOTTOM), (255, 100, 100), 2)
        cv2.line(img, (red_px, FIELD_IMG_TOP), (red_px, FIELD_IMG_BOTTOM), (100, 100, 255), 2)
        cv2.putText(img, "BLUE", (max(5, blue_px - 55), 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 150, 150), 2)
        cv2.putText(img, "RED", (max(5, red_px + 8), 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 150, 255), 2)

        # AprilTags
        json_path = os.path.join(os.path.dirname(__file__), '2026-rebuilt-welded.json')
        if os.path.exists(json_path):
            with open(json_path) as f:
                data = json.load(f)
            for tag in data['tags']:
                t = tag['pose']['translation']
                px, py = self._world_to_field_px(t['x'], t['y'])
                cv2.drawMarker(img, (px, py), (0, 0, 255),
                               cv2.MARKER_DIAMOND, 10, 1)
                cv2.putText(img, str(tag['ID']), (px + 6, py - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 0, 255), 1)

        # Origin marker
        ox, oy = self._world_to_field_px(0, 0)
        cv2.drawMarker(img, (ox, oy), (0, 255, 0), cv2.MARKER_CROSS, 15, 2)
        cv2.putText(img, "Origin", (ox + 10, oy - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        return img

    def _field_px_to_world(self, fx, fy):
        """Convert field map pixel to world coordinates."""
        usable_w = FIELD_IMG_RIGHT - FIELD_IMG_LEFT
        usable_h = FIELD_IMG_BOTTOM - FIELD_IMG_TOP
        fx = np.clip(fx, FIELD_IMG_LEFT, FIELD_IMG_RIGHT)
        fy = np.clip(fy, FIELD_IMG_TOP, FIELD_IMG_BOTTOM)

        # The artwork has red on the left and blue on the right, opposite the
        # increasing FRC x axis, so x is mirrored across the measured bounds.
        # Y is also flipped: top of image = far side of field (high y),
        # bottom of image = audience/near side (low y).
        wx = (FIELD_IMG_RIGHT - fx) / usable_w * FIELD_LENGTH
        wy = (FIELD_IMG_BOTTOM - fy) / usable_h * FIELD_WIDTH
        return (wx, wy, self.current_z)

    def _world_to_field_px(self, wx, wy):
        """Convert world coordinates to field map pixel."""
        usable_w = FIELD_IMG_RIGHT - FIELD_IMG_LEFT
        usable_h = FIELD_IMG_BOTTOM - FIELD_IMG_TOP
        wx = np.clip(wx, 0.0, FIELD_LENGTH)
        wy = np.clip(wy, 0.0, FIELD_WIDTH)

        fx = int(round(FIELD_IMG_RIGHT - (wx / FIELD_LENGTH) * usable_w))
        fy = int(round(FIELD_IMG_BOTTOM - (wy / FIELD_WIDTH) * usable_h))
        return (fx, fy)

    def _cam_pixel_from_zoomed(self, zx, zy):
        """Convert zoomed camera window coords to original pixel coords."""
        if not self.zoomed:
            return (zx, zy)
        cx, cy = self.zoom_center
        zf = self.zoom_factor
        half_w = self.cam_w // (2 * zf)
        half_h = self.cam_h // (2 * zf)
        x1 = max(0, cx - half_w)
        y1 = max(0, cy - half_h)
        x2 = min(self.cam_w, cx + half_w)
        y2 = min(self.cam_h, cy + half_h)
        crop_w = x2 - x1
        crop_h = y2 - y1
        orig_x = x1 + int(zx * crop_w / self.cam_w)
        orig_y = y1 + int(zy * crop_h / self.cam_h)
        return (orig_x, orig_y)

    def _field_display_to_base(self, x, y):
        """Convert displayed field window coords back to base image coords."""
        scale = self.field_display_scale
        if scale == 1.0:
            base_x, base_y = x, y
        else:
            base_x = int(round(x / scale))
            base_y = int(round(y / scale))
        base_x = int(np.clip(base_x, 0, self.field_w - 1))
        base_y = int(np.clip(base_y, 0, self.field_h - 1))
        return (base_x, base_y)

    def _redraw_field(self):
        img = self.field_image_orig.copy()
        # Draw placed points
        for i, pt in enumerate(self.points):
            wx, wy, wz = pt['world']
            fx, fy = self._world_to_field_px(wx, wy)
            color = (0, 255, 0)
            cv2.circle(img, (fx, fy), 3, color, -1)
            cv2.putText(img, pt.get('label', f'P{i}'), (fx + 8, fy - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, color, 1)

        # Draw pending world point
        if self.pending_world:
            wx, wy, wz = self.pending_world
            fx, fy = self._world_to_field_px(wx, wy)
            cv2.circle(img, (fx, fy), 4, (0, 255, 255), 1)
            cv2.putText(img, "PENDING", (fx + 10, fy - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 255, 255), 1)

        # Status bar
        z_text = f"z={self.current_z:.2f}m"
        cv2.putText(img, f"Points: {len(self.points)} | {z_text}",
                    (10, self.field_h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        if self.pending_world:
            cv2.putText(img, "Now click matching point on camera ->",
                        (10, self.field_h - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        if self.field_display_scale != 1.0:
            display_size = (
                int(round(self.field_w * self.field_display_scale)),
                int(round(self.field_h * self.field_display_scale)),
            )
            img = cv2.resize(img, display_size, interpolation=cv2.INTER_LINEAR)

        cv2.imshow(self.field_win, img)

    def _redraw_cam(self):
        if self.zoomed:
            cx, cy = self.zoom_center
            zf = self.zoom_factor
            half_w = self.cam_w // (2 * zf)
            half_h = self.cam_h // (2 * zf)
            x1 = max(0, cx - half_w)
            y1 = max(0, cy - half_h)
            x2 = min(self.cam_w, cx + half_w)
            y2 = min(self.cam_h, cy + half_h)
            crop = self.cam_image_orig[y1:y2, x1:x2].copy()

            # Draw points in crop
            for i, pt in enumerate(self.points):
                px, py = pt['pixel']
                if x1 <= px <= x2 and y1 <= py <= y2:
                    cv2.circle(crop, (px - x1, py - y1), 4, (0, 255, 0), -1)
                    cv2.putText(crop, pt.get('label', f'P{i}'),
                                (px - x1 + 5, py - y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)

            img = cv2.resize(crop, (self.cam_w, self.cam_h),
                             interpolation=cv2.INTER_NEAREST)
        else:
            img = self.cam_image_orig.copy()
            for i, pt in enumerate(self.points):
                px, py = pt['pixel']
                cv2.circle(img, (px, py), 5, (0, 255, 0), -1)
                cv2.circle(img, (px, py), 7, (0, 255, 0), 1)
                cv2.putText(img, pt.get('label', f'P{i}'), (px + 8, py - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)

        # Status
        if self.pending_world:
            cv2.putText(img, "Click matching point here",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2)

        cv2.imshow(self.cam_win, img)

    def _on_field_click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            field_x, field_y = self._field_display_to_base(x, y)
            world = self._field_px_to_world(field_x, field_y)
            self.pending_world = world
            print(f"\nField click -> world=({world[0]:.3f}, {world[1]:.3f}, {world[2]:.3f})")
            print("Now click the matching point on the camera image...")
            self._redraw_field()
            self._redraw_cam()

        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.pending_world:
                self.pending_world = None
                print("Cancelled pending point.")
            elif self.points:
                removed = self.points.pop()
                print(f"Removed: {removed.get('label', '?')}")
            self._redraw_field()
            self._redraw_cam()

    def _on_cam_click(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            px, py = self._cam_pixel_from_zoomed(x, y)
            self.zoom_center = (px, py)

            if self.pending_world:
                label = f"P{len(self.points)}"
                self.points.append({
                    'pixel': (px, py),
                    'world': self.pending_world,
                    'label': label,
                })
                wx, wy, wz = self.pending_world
                print(f"  Paired: {label} pixel=({px},{py}) "
                      f"world=({wx:.3f}, {wy:.3f}, {wz:.3f})")
                self.pending_world = None
            else:
                print(f"\nCamera click at ({px}, {py}) - "
                      "click field map first to set world coords")

            self._redraw_field()
            self._redraw_cam()

        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.pending_world:
                self.pending_world = None
                print("Cancelled pending point.")
            elif self.points:
                removed = self.points.pop()
                print(f"Removed: {removed.get('label', '?')}")
            self._redraw_field()
            self._redraw_cam()

    def save(self):
        save_data = {
            'points': [
                {
                    'pixel': list(pt['pixel']),
                    'world': list(pt['world']),
                    'label': pt.get('label', ''),
                }
                for pt in self.points
            ],
            'image_size': [self.cam_w, self.cam_h],
        }
        with open(self.output_path, 'w') as f:
            json.dump(save_data, f, indent=2)
        print(f"Saved {len(self.points)} points to {self.output_path}")

    def load(self):
        if not os.path.exists(self.output_path):
            return
        with open(self.output_path) as f:
            data = json.load(f)
        self.points = [
            {
                'pixel': tuple(pt['pixel']),
                'world': tuple(pt['world']),
                'label': pt.get('label', f'P{i}'),
            }
            for i, pt in enumerate(data['points'])
        ]
        print(f"Loaded {len(self.points)} existing points from {self.output_path}")

    def run(self):
        print(INSTRUCTIONS)

        # Auto-load existing points
        self.load()

        cv2.namedWindow(self.field_win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(
            self.field_win,
            min(int(round(self.field_w * self.field_display_scale)), 1400),
            min(int(round(self.field_h * self.field_display_scale)), 900),
        )

        cv2.namedWindow(self.cam_win, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.cam_win, min(self.cam_w, 1200),
                         min(self.cam_h, 700))

        cv2.setMouseCallback(self.field_win, self._on_field_click)
        cv2.setMouseCallback(self.cam_win, self._on_cam_click)

        self._redraw_field()
        self._redraw_cam()

        while True:
            key = cv2.waitKey(50) & 0xFF

            if key == ord('q') or key == 27:
                self.save()
                break
            elif key == ord('z'):
                self.zoomed = not self.zoomed
                print(f"Camera zoom: {'ON' if self.zoomed else 'OFF'}")
                self._redraw_cam()
            elif key == ord('g'):
                self.current_z = 0.0 if self.current_z != 0.0 else 1.0
                print(f"Z height set to: {self.current_z}m")
                self._redraw_field()
            elif key == ord('e'):
                try:
                    z = float(input("Enter z height (meters): "))
                    self.current_z = z
                    print(f"Z height set to: {self.current_z}m")
                except ValueError:
                    print("Invalid number")
                self._redraw_field()
            elif key == ord('s'):
                self.save()
            elif key == ord('h'):
                print(INSTRUCTIONS)

        cv2.destroyAllWindows()
        print(f"\nFinal: {len(self.points)} calibration points")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == 'video':
        frame_num = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        view = sys.argv[3] if len(sys.argv) > 3 else 'main'

        cap = cv2.VideoCapture('video.mp4')
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        cap.release()

        os.makedirs('output', exist_ok=True)

        if view == 'main':
            img = frame[:720, :]
        elif view == 'pip_left':
            img = frame[720:, :950]
        elif view == 'pip_right':
            img = frame[720:, 970:]
        else:
            img = frame

        img_path = f'output/calibration_{view}_{frame_num}.jpg'
        cv2.imwrite(img_path, img)
        picker = DualPicker(img_path, f'calibration_{view}.json')
        picker.run()
    else:
        img_path = sys.argv[1] if len(sys.argv) > 1 else 'output/calibration_main_200.jpg'
        out_path = sys.argv[2] if len(sys.argv) > 2 else 'calibration_main.json'
        picker = DualPicker(img_path, out_path)
        picker.run()
