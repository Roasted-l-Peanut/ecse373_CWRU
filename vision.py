from pathlib import Path
import argparse
import time

from ultralytics import YOLO
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import numpy as np
import cv2
import zmq


class Vision:
    """
    Object-oriented version of the conveyor vision and pickup handoff script.

    Responsibilities:
      - Connect to CoppeliaSim
      - Find the appropriate Lua controller(s)
      - Capture camera frames and depth data
      - Run YOLO detection
      - Estimate object grasp positions
      - Submit detections to the Lua pickup controller, or publish vision-only
        records when bridge_mode is enabled
      - Display diagnostics unless headless=True

    The Lua scripts remain responsible for robot-arm movement and grasping.
    """

    BIN_BY_CLASS = {
        'bottle': 'recycling',
        'cup': 'recycling',
        'apple': 'trash',
        'sports ball': 'trash'
    }

    ITEM_HEIGHT = {
        'bottle': 0.239,
        'cup': 0.151,
        'apple': 0.105,
        'sports ball': 0.09
    }

    DEFAULT_BELT_MATRIX = [
        1, 0, 0, .05,
        0, 1, 0, -.725,
        0, 0, 1, .205
    ]

    def __init__(
        self,
        model_path=None,
        headless=False,
        bridge_path=None,
        confidence=0.25,
        connect=True
    ):
        """
        Args:
            model_path: YOLO weights path. Defaults to yolo26s.pt beside this file.
            headless: Disable OpenCV display windows.
            bridge_path: Optional ConveyorCV script path for vision-only mode.
                         When set, detections are published and no arm is commanded.
            confidence: YOLO confidence threshold.
            connect: Connect to CoppeliaSim immediately.
        """
        self.headless = headless
        self.bridge_path = bridge_path
        self.confidence = confidence

        self.client = None
        self.sim = None
        self.controllers = []
        self.hardware = False
        self.multi_robot = False
        self.model = None
        self.connected = False

        if model_path is None:
            model_path = Path(__file__).with_name('yolo26s.pt')
        self.model_path = str(model_path)

        if connect:
            self.connect()

    # ---------------------------------------------------------
    # CONNECTION AND INITIALIZATION
    # ---------------------------------------------------------

    def connect(self):
        """Connect to CoppeliaSim, locate Lua controllers, and load YOLO."""
        if self.connected:
            return

        self.client = RemoteAPIClient()
        self.client.socket.setsockopt(zmq.RCVTIMEO, 5000)
        self.client.socket.setsockopt(zmq.LINGER, 0)

        try:
            self.sim = self.client.require('sim')
            self._find_controllers()
            self.model = YOLO(self.model_path)
            self.connected = True
        except Exception:
            self.close()
            raise

    def _find_controllers(self):
        """Find the Lua script object(s) used by the selected scene."""
        self.hardware = False
        self.multi_robot = False

        if self.bridge_path:
            self.controllers = [
                self.sim.getObject(self.bridge_path, {'noError': True})
            ]
        else:
            recycle = self.sim.getObject('/RecycleBotPicker', {'noError': True})

            if recycle != -1:
                self.controllers = [
                    recycle,
                    self.sim.getObject('/TrashBotPicker', {'noError': True})
                ]
                self.multi_robot = True
                self.hardware = True
            else:
                controller = self.sim.getObject(
                    '/RecycleBottleTest', {'noError': True}
                )
                self.hardware = controller != -1

                if not self.hardware:
                    controller = self.sim.getObject(
                        '/SawyerController', {'noError': True}
                    )

                self.controllers = [controller]

        if not self.controllers or -1 in self.controllers:
            raise RuntimeError(
                'Could not find the required Lua controller. Open '
                'sorting_hardware_items.ttt, a previous pickup demo, '
                'or specify bridge_path.'
            )

    def _mode_description(self):
        if self.bridge_path:
            return 'Vision-only conveyor bridge.'
        if self.multi_robot:
            return 'Two-robot pickup handoff.'
        if self.hardware:
            return 'RecycleBot bottle pickup.'
        return 'Vision-guided Sawyer pickup.'

    # ---------------------------------------------------------
    # CAMERA GEOMETRY AND OBJECT LOCALIZATION
    # ---------------------------------------------------------

    @staticmethod
    def pixel_to_world(u, v, depth, width, height, angle, matrix):
        """Convert image pixels and camera-Z depth into world coordinates."""
        focal = max(width, height) / (2 * np.tan(angle / 2))

        camera = np.stack((
            (width / 2 - (u + 0.5)) * depth / focal,
            (height / 2 - (v + 0.5)) * depth / focal,
            depth
        ), axis=-1)

        transform = np.asarray(matrix).reshape(3, 4)
        return camera @ transform[:, :3].T + transform[:, 3]

    def locate_items(
        self,
        result,
        raw_depth,
        angle,
        matrix,
        diagnostics=None,
        belt=None
    ):
        """Estimate the top grasp surface of each supported detected item."""
        height, width = raw_depth.shape
        config = belt or {}

        belt_transform = np.asarray(
            config.get('belt_matrix', self.DEFAULT_BELT_MATRIX)
        ).reshape(3, 4)

        heights = config.get('item_heights_m', self.ITEM_HEIGHT)
        items = []

        for box in result.boxes:
            name = result.names[int(box.cls.item())]
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

            info = {
                'box': (int(x1), int(y1), int(x2), int(y2)),
                'name': name,
                'confidence': float(box.conf.item()),
                'reason': ''
            }

            if diagnostics is not None:
                diagnostics.append(info)

            if name not in self.BIN_BY_CLASS or name not in heights:
                info['reason'] = 'class not configured for pickup'
                continue

            left, top = max(0, int(x1)), max(0, int(y1))
            right = min(width, int(x2) + 1)
            bottom = min(height, int(y2) + 1)

            if right <= left or bottom <= top:
                info['reason'] = 'box outside image'
                continue

            v, u = np.mgrid[top:bottom, left:right]
            z = raw_depth[top:bottom, left:right]

            world_points = self.pixel_to_world(
                u, v, z, width, height, angle, matrix
            )

            points = (
                world_points - belt_transform[:, 3]
            ) @ belt_transform[:, :3]

            # Known model sizes; evaluate height/width filters in conveyor frame.
            top_z = config.get('top_z', 0.0) + heights[name]

            valid = (
                np.isfinite(z) &
                (z > 0) &
                (points[..., 2] > top_z - 0.012) &
                (points[..., 2] < top_z + 0.006) &
                (
                    np.abs(
                        points[..., 1] - config.get('center_y', 0.0)
                    ) < config.get('half_width', 0.08)
                )
            )

            cap = points[valid]

            if len(cap) < 5:
                info['reason'] = f'top/depth filter: {len(cap)}/5 pixels'
                continue

            highest = np.percentile(cap[:, 2], 95)
            top_surface = cap[:, 2] >= highest - 0.003
            cap = cap[top_surface]

            if len(cap) < 5:
                info['reason'] = f'top surface: {len(cap)}/5 pixels'
                continue

            pixels = np.column_stack((u[valid], v[valid]))[top_surface]
            info['pixel'] = tuple(np.median(pixels, axis=0).astype(int))

            position = np.median(cap, axis=0)

            if name == 'cup':
                # The side camera sees the lid's front rim, not its centre.
                a = np.column_stack((
                    2 * cap[:, 0],
                    2 * cap[:, 1],
                    np.ones(len(cap))
                ))

                cx, cy, offset = np.linalg.lstsq(
                    a,
                    np.sum(cap[:, :2] ** 2, axis=1),
                    rcond=None
                )[0]

                radius = np.sqrt(max(0, offset + cx * cx + cy * cy))

                if (
                    not 0.035 < radius < 0.060 or
                    np.linalg.norm([
                        cx - position[0],
                        cy - position[1]
                    ]) > 0.065
                ):
                    info['reason'] = 'lid rim fit unreliable'
                    continue

                position[:2] = [cx, cy]

            elif name == 'apple':
                # Calibrated front-shoulder offset for this scanned apple and side view.
                camera_world = np.asarray(matrix).reshape(3, 4)[:, 3]
                camera_xy = (
                    (camera_world - belt_transform[:, 3]) @
                    belt_transform[:, :3]
                )[:2]

                away = position[:2] - camera_xy
                position[:2] += 0.032 * away / np.linalg.norm(away)

            position[2] = top_z
            info['position_belt_m'] = position.tolist()

            position = (
                position @ belt_transform[:, :3].T +
                belt_transform[:, 3]
            )

            transform = np.asarray(matrix).reshape(3, 4)
            local = (position - transform[:, 3]) @ transform[:, :3]

            focal = max(width, height) / (2 * np.tan(angle / 2))

            info['pixel'] = (
                int(width / 2 - 0.5 - local[0] * focal / local[2]),
                int(height / 2 - 0.5 - local[1] * focal / local[2])
            )

            info['position'] = position.tolist()
            info['destination'] = self.BIN_BY_CLASS[name]

            items.append((
                position,
                (int(x1), int(y1), int(x2), int(y2))
            ))

        return items

    # ---------------------------------------------------------
    # DISPLAY
    # ---------------------------------------------------------

    @staticmethod
    def centroid_display(items, frame, diagnostics=None):
        """Draw detections, grasp points, and rejection reasons."""
        display = frame.copy()

        for info in diagnostics or []:
            x1, y1, x2, y2 = info['box']

            cv2.rectangle(
                display, (x1, y1), (x2, y2), (0, 255, 255), 1
            )

            label = f"{info['name']} {info['confidence']:.2f}"

            if 'destination' in info:
                label += f" -> {info['destination']}"

            label_width = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1
            )[0][0]

            label_x = max(
                0, min(x1, display.shape[1] - label_width - 4)
            )

            cv2.putText(
                display, label, (label_x, max(15, y1 - 24)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1
            )

            if info['reason']:
                cv2.putText(
                    display, info['reason'],
                    (max(0, x1), min(display.shape[0] - 8, y2 + 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 165, 255), 1
                )
            elif 'pixel' in info:
                cv2.circle(display, info['pixel'], 4, (0, 255, 0), -1)

        for position, (x1, y1, x2, y2) in items:
            cv2.rectangle(
                display, (x1, y1), (x2, y2), (0, 255, 0), 2
            )

            label = 'XYZ: ' + ', '.join(
                f'{value:.3f}' for value in position
            ) + ' m'

            label_width = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1
            )[0][0]

            label_x = max(
                0, min(x1, display.shape[1] - label_width - 4)
            )

            cv2.putText(
                display, label, (label_x, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1
            )

        if diagnostics is not None:
            cv2.rectangle(
                display, (0, 0), (display.shape[1], 46),
                (25, 25, 25), -1
            )

            cv2.putText(
                display,
                f'Yellow: raw YOLO ({len(diagnostics)})',
                (10, 17), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, (0, 255, 255), 1
            )

            cv2.putText(
                display,
                f'Green: valid grasp ({len(items)}) | orange: rejection reason',
                (10, 37), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, (0, 255, 0), 1
            )

        return display

    # ---------------------------------------------------------
    # FRAME PROCESSING
    # ---------------------------------------------------------

    def process_controller(self, controller):
        """Capture, detect, localize, and submit detections for one controller."""
        snapshot = self.sim.callScriptFunction(
            'captureFrame', controller
        )

        image, depth_bytes, (width, height), matrix, angle, stamp = snapshot[:6]
        belt = snapshot[6] if len(snapshot) > 6 else None

        rgb = np.frombuffer(image, np.uint8).reshape(height, width, 3)
        frame = cv2.cvtColor(
            cv2.flip(rgb, 0), cv2.COLOR_RGB2BGR
        )

        depth = np.flipud(
            np.frombuffer(depth_bytes, dtype=np.float32).reshape(height, width)
        )

        result = self.model.predict(
            frame, conf=self.confidence, verbose=False
        )[0]

        diagnostics = []
        items = self.locate_items(
            result, depth, angle, matrix, diagnostics, belt
        )

        accepted = False

        if self.bridge_path:
            records = [
                {
                    'class_name': info['name'],
                    'bin': info['destination'],
                    'position_world_m': info['position'],
                    'position_belt_m': info['position_belt_m'],
                    'confidence': info['confidence'],
                    'bbox_px': list(info['box'])
                }
                for info in diagnostics if 'position' in info
            ]

            self.sim.callScriptFunction(
                'publishDetections', controller, records, stamp
            )

        else:
            payload = [
                info['position'] + [info['name']]
                for info in diagnostics if 'position' in info
            ]

            accepted = self.sim.callScriptFunction(
                'submitDetections', controller, payload, stamp
            )

            if accepted:
                alias = self.sim.getObjectAlias(controller)
                print(
                    f'{alias}: pickup accepted at simulation time '
                    f'{stamp:.2f}; {len(items)} visible item(s).',
                    flush=True
                )

        if not self.headless:
            self._show_frame(
                controller, frame, items, diagnostics, width, height
            )

        return {
            'controller': controller,
            'accepted': accepted,
            'items': items,
            'diagnostics': diagnostics,
            'stamp': stamp
        }

    def _show_frame(
        self, controller, frame, items, diagnostics, width, height
    ):
        display = self.centroid_display(items, frame, diagnostics)

        if self.bridge_path:
            status_text = (
                f'Vision only | {len(items)} grasp points published | '
                'arm controlled by teammate'
            )
            title = 'Conveyor vision'
        else:
            status = self.sim.callScriptFunction('status', controller)

            status_text = f"{status['state']} | picked {status['picked']}"

            if 'dropped' in status:
                status_text += f" | dropped {status['dropped']}"

            if status.get('ready_for_navigation'):
                status_text += ' | ready for navigation'

            if self.multi_robot:
                title = status['robot']
            elif self.hardware:
                title = 'RecycleBot bottle pickup'
            else:
                title = 'World coordinates + Sawyer pickup'

        cv2.putText(
            display, status_text, (10, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1
        )

        cv2.imshow(title, display)

    # ---------------------------------------------------------
    # MAIN LOOP
    # ---------------------------------------------------------

    def run(self, seconds=0):
        """
        Run vision processing.

        Args:
            seconds: Maximum run time. 0 means run until Q, Escape, or Ctrl+C.
        """
        if not self.connected:
            self.connect()

        started = time.monotonic()

        print(
            self._mode_description(),
            'Press Play; Q or Ctrl+C exits.',
            flush=True
        )

        while not seconds or time.monotonic() - started < seconds:
            if self.sim.getSimulationState() == self.sim.simulation_stopped:
                time.sleep(0.1)
                continue

            quit_requested = False

            for controller in self.controllers:
                self.process_controller(controller)
 
                if not self.headless and (cv2.waitKey(1) & 0xFF) in (
                    ord('q'), 27
                ):
                    quit_requested = True
                    break

            if quit_requested:
                break

            time.sleep(0.02)

    def close(self):
        """Close OpenCV windows and the ZeroMQ connection."""
        cv2.destroyAllWindows()

        if self.client is not None:
            try:
                self.client.socket.close(linger=0)
            except Exception:
                pass

            try:
                self.client.context.term()
            except Exception:
                pass

        self.connected = False

    def __enter__(self):
        if not self.connected:
            self.connect()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


def run_camera():
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--seconds', type=float, default=0)
    parser.add_argument(
        '--bridge',
        help='Vision-only mode: path to the conveyor ConveyorCV script; '
             'never commands an arm.'
    )
    parser.add_argument(
        '--model',
        default=None,
        help='Path to YOLO weights. Defaults to yolo26s.pt beside this file.'
    )
    args = parser.parse_args()

    try:
        with Vision(
            model_path=args.model,
            headless=args.headless,
            bridge_path=args.bridge
        ) as vision:
            vision.run(seconds=args.seconds)

    except KeyboardInterrupt:
        pass
    except zmq.Again:
        print(
            'CoppeliaSim did not respond within 5 seconds. '
            'Check the scene and ZMQ add-on.'
        )


if __name__ == '__main__':
    run_camera()
