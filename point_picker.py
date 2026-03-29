import cv2
import numpy as np
import json
import sys
import os

INSTRUCTIONS = """
=== Point Picker for Camera Calibration ===

Click on known landmarks in the image, then enter their 3D world coordinates.

Controls:
  Left click  - Place a point
  Right click - Remove last point
  'z'         - Zoom toggle (2x around last click)
  's'         - Save points to file
  'l'         - Load points from file
  'q' / ESC   - Quit (auto-saves)
  'h'         - Print this help

After clicking, enter the 3D coordinates in the terminal as: x y z
(in meters, FRC field coordinate system)
"""


class PointPicker:
    def __init__(self, image_path, output_path=None):
        self.image = cv2.imread(image_path)
        if self.image is None:
            raise FileNotFoundError(f"Could not load image: {image_path}")

        self.original = self.image.copy()
        self.h, self.w = self.image.shape[:2]

        self.output_path = output_path or image_path.rsplit('.', 1)[0] + '_points.json'

        # Points: list of {'pixel': (x, y), 'world': (x, y, z), 'label': str}
        self.points = []

        # Zoom state
        self.zoomed = False
        self.zoom_center = (self.w // 2, self.h // 2)
        self.zoom_factor = 3

        # Load known AprilTag positions
        self.apriltags = self._load_apriltags()

        self.window_name = "Point Picker - Click landmarks, enter 3D coords in terminal"

    def _load_apriltags(self):
        """Load AprilTag positions from field JSON."""
        json_path = os.path.join(os.path.dirname(__file__), '2026-rebuilt-welded.json')
        if not os.path.exists(json_path):
            return {}
        with open(json_path) as f:
            data = json.load(f)
        tags = {}
        for tag in data['tags']:
            t = tag['pose']['translation']
            tags[tag['ID']] = (t['x'], t['y'], t['z'])
        return tags

    def _redraw(self):
        """Redraw image with all points annotated."""
        if self.zoomed:
            # Crop around zoom center
            cx, cy = self.zoom_center
            zf = self.zoom_factor
            half_w = self.w // (2 * zf)
            half_h = self.h // (2 * zf)
            x1 = max(0, cx - half_w)
            y1 = max(0, cy - half_h)
            x2 = min(self.w, cx + half_w)
            y2 = min(self.h, cy + half_h)
            crop = self.original[y1:y2, x1:x2].copy()

            # Draw points that are in the crop
            for i, pt in enumerate(self.points):
                px, py = pt['pixel']
                if x1 <= px <= x2 and y1 <= py <= y2:
                    draw_x = int((px - x1) * zf)
                    draw_y = int((py - y1) * zf)
                    cv2.circle(crop, (px - x1, py - y1), 3, (0, 255, 0), -1)
                    label = pt.get('label', f"P{i}")
                    cv2.putText(crop, label, (px - x1 + 5, py - y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.3, (0, 255, 0), 1)

            self.image = cv2.resize(crop, (self.w, self.h),
                                    interpolation=cv2.INTER_NEAREST)
        else:
            self.image = self.original.copy()
            for i, pt in enumerate(self.points):
                px, py = pt['pixel']
                color = (0, 255, 0) if 'world' in pt else (0, 0, 255)
                cv2.circle(self.image, (px, py), 5, color, -1)
                cv2.circle(self.image, (px, py), 7, color, 1)
                label = pt.get('label', f"P{i}")
                cv2.putText(self.image, label, (px + 10, py - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        cv2.imshow(self.window_name, self.image)

    def _pixel_from_zoomed(self, zx, zy):
        """Convert zoomed window coords back to original pixel coords."""
        if not self.zoomed:
            return (zx, zy)
        cx, cy = self.zoom_center
        zf = self.zoom_factor
        half_w = self.w // (2 * zf)
        half_h = self.h // (2 * zf)
        x1 = max(0, cx - half_w)
        y1 = max(0, cy - half_h)
        x2 = min(self.w, cx + half_w)
        y2 = min(self.h, cy + half_h)
        crop_w = x2 - x1
        crop_h = y2 - y1
        orig_x = x1 + int(zx * crop_w / self.w)
        orig_y = y1 + int(zy * crop_h / self.h)
        return (orig_x, orig_y)

    def _on_mouse(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            px, py = self._pixel_from_zoomed(x, y)
            self.zoom_center = (px, py)
            print(f"\nClicked pixel: ({px}, {py})")
            print("Enter 3D world coordinates (x y z in meters),")
            print("  or 'tag <ID>' for AprilTag center,")
            print("  or 'skip' to remove this point:")

            coord_input = input("  > ").strip()

            if coord_input.lower() == 'skip':
                print("  Skipped.")
                self._redraw()
                return

            if coord_input.lower().startswith('tag'):
                try:
                    tag_id = int(coord_input.split()[1])
                    if tag_id in self.apriltags:
                        wx, wy, wz = self.apriltags[tag_id]
                        label = f"Tag{tag_id}"
                        self.points.append({
                            'pixel': (px, py),
                            'world': (wx, wy, wz),
                            'label': label,
                        })
                        print(f"  Added {label}: pixel=({px},{py}) "
                              f"world=({wx:.3f}, {wy:.3f}, {wz:.3f})")
                    else:
                        print(f"  Unknown tag ID {tag_id}. Available: "
                              f"{sorted(self.apriltags.keys())}")
                except (ValueError, IndexError):
                    print("  Usage: tag <ID>  (e.g., 'tag 5')")
                self._redraw()
                return

            try:
                parts = coord_input.split()
                wx, wy, wz = float(parts[0]), float(parts[1]), float(parts[2])
                label = parts[3] if len(parts) > 3 else f"P{len(self.points)}"
                self.points.append({
                    'pixel': (px, py),
                    'world': (wx, wy, wz),
                    'label': label,
                })
                print(f"  Added {label}: pixel=({px},{py}) "
                      f"world=({wx:.3f}, {wy:.3f}, {wz:.3f})")
            except (ValueError, IndexError):
                print("  Invalid input. Expected: x y z [label]")

            self._redraw()

        elif event == cv2.EVENT_RBUTTONDOWN:
            if self.points:
                removed = self.points.pop()
                print(f"Removed: {removed.get('label', '?')} at {removed['pixel']}")
                self._redraw()

    def save(self):
        """Save points to JSON."""
        save_data = {
            'points': [
                {
                    'pixel': list(pt['pixel']),
                    'world': list(pt['world']),
                    'label': pt.get('label', ''),
                }
                for pt in self.points if 'world' in pt
            ],
            'image_size': [self.w, self.h],
        }
        with open(self.output_path, 'w') as f:
            json.dump(save_data, f, indent=2)
        print(f"Saved {len(save_data['points'])} points to {self.output_path}")

    def load(self):
        """Load points from JSON."""
        if not os.path.exists(self.output_path):
            print(f"No saved points at {self.output_path}")
            return
        with open(self.output_path) as f:
            data = json.load(f)
        self.points = [
            {
                'pixel': tuple(pt['pixel']),
                'world': tuple(pt['world']),
                'label': pt.get('label', f"P{i}"),
            }
            for i, pt in enumerate(data['points'])
        ]
        print(f"Loaded {len(self.points)} points from {self.output_path}")

    def run(self):
        print(INSTRUCTIONS)
        print(f"Image: {self.w}x{self.h}")
        print(f"Loaded {len(self.apriltags)} AprilTag positions from field JSON")
        print(f"Points will be saved to: {self.output_path}\n")

        # Auto-load if file exists
        if os.path.exists(self.output_path):
            self.load()

        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, min(self.w, 1600), min(self.h, 900))
        cv2.setMouseCallback(self.window_name, self._on_mouse)
        self._redraw()

        while True:
            key = cv2.waitKey(50) & 0xFF

            if key == ord('q') or key == 27:
                self.save()
                break
            elif key == ord('z'):
                self.zoomed = not self.zoomed
                print(f"Zoom: {'ON' if self.zoomed else 'OFF'}")
                self._redraw()
            elif key == ord('s'):
                self.save()
            elif key == ord('l'):
                self.load()
                self._redraw()
            elif key == ord('h'):
                print(INSTRUCTIONS)

        cv2.destroyAllWindows()

        # Print summary
        if self.points:
            print(f"\n=== {len(self.points)} calibration points ===")
            for pt in self.points:
                print(f"  {pt['label']}: pixel={pt['pixel']} "
                      f"world=({pt['world'][0]:.3f}, {pt['world'][1]:.3f}, "
                      f"{pt['world'][2]:.3f})")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        # Default: extract a frame and use it
        print("Usage: python point_picker.py <image_path> [output_json]")
        print("       python point_picker.py video <frame_number> [view]")
        print("         view: 'main', 'pip_left', 'pip_right'")
        print("\nExtracting frame 200 from video.mp4...")

        cap = cv2.VideoCapture('video.mp4')
        cap.set(cv2.CAP_PROP_POS_FRAMES, 200)
        ret, frame = cap.read()
        cap.release()
        if ret:
            img_path = 'output/calibration_frame.jpg'
            os.makedirs('output', exist_ok=True)
            cv2.imwrite(img_path, frame)
            picker = PointPicker(img_path, 'calibration_main.json')
            picker.run()
    elif sys.argv[1] == 'video':
        frame_num = int(sys.argv[2]) if len(sys.argv) > 2 else 200
        view = sys.argv[3] if len(sys.argv) > 3 else 'main'

        cap = cv2.VideoCapture('video.mp4')
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
        ret, frame = cap.read()
        cap.release()

        if not ret:
            print(f"Could not read frame {frame_num}")
            sys.exit(1)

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
        picker = PointPicker(img_path, f'calibration_{view}.json')
        picker.run()
    else:
        img_path = sys.argv[1]
        out_path = sys.argv[2] if len(sys.argv) > 2 else None
        picker = PointPicker(img_path, out_path)
        picker.run()
