from pathlib import Path
import argparse
import time

from ultralytics import YOLO
from coppeliasim_zmqremoteapi_client import RemoteAPIClient
import numpy as np
import cv2
import zmq

BIN_BY_CLASS = {'bottle': 'recycling', 'cup': 'recycling', 'apple': 'trash', 'sports ball': 'trash'}
ITEM_HEIGHT = {'bottle': 0.239, 'cup': 0.151, 'apple': 0.105, 'sports ball': 0.09}

def pixel_to_world(u, v, depth, width, height, angle, matrix):
    """CoppeliaSim depth is camera Z; image X points left."""
    focal = max(width, height) / (2 * np.tan(angle / 2))
    camera = np.stack(((width / 2 - (u + 0.5)) * depth / focal,
                       (height / 2 - (v + 0.5)) * depth / focal, depth), axis=-1)
    transform = np.asarray(matrix).reshape(3, 4)
    return camera @ transform[:, :3].T + transform[:, 3]


def locate_items(result, raw_depth, angle, matrix, diagnostics=None, belt=None):
    """Estimate the top grasp surface of a known upright item."""
    height, width = raw_depth.shape
    config = belt or {}
    belt_transform = np.asarray(config.get('belt_matrix', [1,0,0,.05,0,1,0,-.725,0,0,1,.205])).reshape(3,4)
    heights = config.get('item_heights_m', ITEM_HEIGHT)
    items = []
    for box in result.boxes:
        name = result.names[int(box.cls.item())]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        info = {'box': (int(x1), int(y1), int(x2), int(y2)),
                'name': name, 'confidence': float(box.conf.item()), 'reason': ''}
        if diagnostics is not None:
            diagnostics.append(info)
        if name not in BIN_BY_CLASS or name not in heights:
            info['reason'] = 'class not configured for pickup'
            continue
        left, top = max(0, int(x1)), max(0, int(y1))
        right, bottom = min(width, int(x2) + 1), min(height, int(y2) + 1)
        if right <= left or bottom <= top:
            info['reason'] = 'box outside image'
            continue
        v, u = np.mgrid[top:bottom, left:right]
        z = raw_depth[top:bottom, left:right]
        world_points = pixel_to_world(u, v, z, width, height, angle, matrix)
        points = (world_points-belt_transform[:,3]) @ belt_transform[:,:3]
        # Known model sizes; evaluate height/width filters in the conveyor's frame.
        top_z = config.get('top_z', 0.0) + heights[name]
        valid = (np.isfinite(z) & (z > 0) &
                 (points[..., 2] > top_z - 0.012) & (points[..., 2] < top_z + 0.006) &
                 (np.abs(points[..., 1] - config.get('center_y',0.0)) < config.get('half_width',0.08)))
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
            a = np.column_stack((2*cap[:,0], 2*cap[:,1], np.ones(len(cap))))
            cx, cy, offset = np.linalg.lstsq(a, np.sum(cap[:,:2]**2,axis=1), rcond=None)[0]
            radius = np.sqrt(max(0, offset+cx*cx+cy*cy))
            if not 0.035 < radius < 0.060 or np.linalg.norm([cx-position[0],cy-position[1]]) > 0.065:
                info['reason'] = 'lid rim fit unreliable'
                continue
            position[:2] = [cx,cy]
        elif name == 'apple':
            # Calibrated front-shoulder offset for this scanned apple and side view.
            camera_world = np.asarray(matrix).reshape(3,4)[:,3]
            camera_xy = ((camera_world-belt_transform[:,3]) @ belt_transform[:,:3])[:2]
            away = position[:2] - camera_xy
            position[:2] += 0.032 * away / np.linalg.norm(away)
        position[2] = top_z
        info['position_belt_m'] = position.tolist()
        position = position @ belt_transform[:,:3].T + belt_transform[:,3]
        transform = np.asarray(matrix).reshape(3,4)
        local = (position-transform[:,3]) @ transform[:,:3]
        focal = max(width,height)/(2*np.tan(angle/2))
        info['pixel'] = (int(width/2-0.5-local[0]*focal/local[2]),
                         int(height/2-0.5-local[1]*focal/local[2]))
        info['position'] = position.tolist()
        info['destination'] = BIN_BY_CLASS[name]
        items.append((position, (int(x1), int(y1), int(x2), int(y2))))
    return items


def centroidDisplay(items, frame, diagnostics=None):
    display = frame.copy()
    for info in diagnostics or []:
        x1, y1, x2, y2 = info['box']
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 255), 1)
        label = f"{info['name']} {info['confidence']:.2f}"
        if 'destination' in info:
            label += f" -> {info['destination']}"
        label_width=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.42,1)[0][0]
        label_x=max(0,min(x1,display.shape[1]-label_width-4))
        cv2.putText(display, label, (label_x, max(15, y1 - 24)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 255, 255), 1)
        if info['reason']:
            cv2.putText(display, info['reason'], (max(0, x1), min(display.shape[0] - 8, y2 + 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 165, 255), 1)
        elif 'pixel' in info:
            cv2.circle(display, info['pixel'], 4, (0, 255, 0), -1)
    for position, (x1, y1, x2, y2) in items:
        cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = 'XYZ: ' + ', '.join(f'{value:.3f}' for value in position) + ' m'
        label_width=cv2.getTextSize(label,cv2.FONT_HERSHEY_SIMPLEX,0.45,1)[0][0]
        label_x=max(0,min(x1,display.shape[1]-label_width-4))
        cv2.putText(display, label, (label_x, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
    if diagnostics is not None:
        cv2.rectangle(display, (0, 0), (display.shape[1], 46), (25, 25, 25), -1)
        cv2.putText(display, f'Yellow: raw YOLO ({len(diagnostics)})', (10, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 255), 1)
        cv2.putText(display, f'Green: valid grasp ({len(items)}) | orange: rejection reason', (10, 37),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 255, 0), 1)
    return display


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--headless', action='store_true')
    parser.add_argument('--seconds', type=float, default=0)
    parser.add_argument('--bridge', help='Vision-only mode: path to the conveyor ConveyorCV script; never commands an arm.')
    args = parser.parse_args()
    client = RemoteAPIClient()
    client.socket.setsockopt(zmq.RCVTIMEO, 5000)
    client.socket.setsockopt(zmq.LINGER, 0)
    try:
        sim = client.require('sim')
        hardware = False
        multi = False
        if args.bridge:
            controllers = [sim.getObject(args.bridge, {'noError': True})]
        else:
            recycle = sim.getObject('/RecycleBotPicker', {'noError': True})
            if recycle != -1:
                controllers = [recycle, sim.getObject('/TrashBotPicker', {'noError': True})]
                multi = hardware = True
            else:
                controller = sim.getObject('/RecycleBottleTest', {'noError': True})
                hardware = controller != -1
                if not hardware:
                    controller = sim.getObject('/SawyerController', {'noError': True})
                controllers = [controller]
        if -1 in controllers:
            raise SystemExit('Open sorting_hardware_items.ttt, a previous pickup demo, or specify --bridge.')
        model = YOLO(str(Path(__file__).with_name('yolo26s.pt')))
        started = time.monotonic()
        mode = 'Vision-only conveyor bridge.' if args.bridge else ('Two-robot pickup handoff.' if multi else ('RecycleBot bottle pickup.' if hardware else 'Vision-guided Sawyer pickup.'))
        print(mode, 'Press Play; Q or Ctrl+C exits.', flush=True)
        while not args.seconds or time.monotonic() - started < args.seconds:
            if sim.getSimulationState() == sim.simulation_stopped:
                time.sleep(0.1)
                continue
            quit_requested = False
            for controller in controllers:
                snapshot = sim.callScriptFunction('captureFrame', controller)
                image, depth_bytes, (width, height), matrix, angle, stamp = snapshot[:6]
                belt = snapshot[6] if len(snapshot) > 6 else None
                rgb = np.frombuffer(image, np.uint8).reshape(height, width, 3)
                frame = cv2.cvtColor(cv2.flip(rgb, 0), cv2.COLOR_RGB2BGR)
                depth = np.flipud(np.frombuffer(depth_bytes, dtype=np.float32).reshape(height, width))
                result = model.predict(frame, conf=0.25, verbose=False)[0]
                diagnostics = []
                items = locate_items(result, depth, angle, matrix, diagnostics, belt)
                if args.bridge:
                    records = [{'class_name': info['name'], 'bin': info['destination'],
                                'position_world_m': info['position'], 'position_belt_m': info['position_belt_m'],
                                'confidence': info['confidence'], 'bbox_px': list(info['box'])}
                               for info in diagnostics if 'position' in info]
                    sim.callScriptFunction('publishDetections', controller, records, stamp)
                else:
                    payload = [info['position'] + [info['name']] for info in diagnostics if 'position' in info]
                    accepted = sim.callScriptFunction('submitDetections', controller, payload, stamp)
                    if accepted:
                        print(f'{sim.getObjectAlias(controller)}: pickup accepted at simulation time {stamp:.2f}; {len(items)} visible item(s).', flush=True)
                if not args.headless:
                    display = centroidDisplay(items, frame, diagnostics)
                    if args.bridge:
                        status_text = f'Vision only | {len(items)} grasp points published | arm controlled by teammate'
                        title = 'Conveyor vision'
                    else:
                        status = sim.callScriptFunction('status', controller)
                        status_text = f"{status['state']} | picked {status['picked']}"
                        if 'dropped' in status:
                            status_text += f" | dropped {status['dropped']}"
                        if status.get('ready_for_navigation'):
                            status_text += ' | ready for navigation'
                        title = status['robot'] if multi else ('RecycleBot bottle pickup' if hardware else 'World coordinates + Sawyer pickup')
                    cv2.putText(display, status_text,
                                (10, height - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    cv2.imshow(title, display)
                    if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                        quit_requested = True
                        break
            if quit_requested:
                break
    except KeyboardInterrupt:
        pass
    except zmq.Again:
        print('CoppeliaSim did not respond within 5 seconds. Check the scene and ZMQ add-on.')
    finally:
        cv2.destroyAllWindows()
        client.socket.close(linger=0)
        client.context.term()


if __name__ == '__main__':
    main()
