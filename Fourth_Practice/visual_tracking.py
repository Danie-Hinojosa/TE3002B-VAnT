# Practice 4 - UAV Visual Tracking
# Evidence 2: Visual tracking with PD controller (yaw + height) - browser stream
# Daniel Eduardo Hinojosa Alvarado - A00838156
# Module: Unmanned Aerial Vehicles

from djitellopy import Tello
import cv2
import numpy as np
import json
import os
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


# HSV range for blue detection (OpenCV H is 0-179: blue ~100-130).
# S >= 130 rejects jeans, sky and bluish-white walls; lower it if a dim
# screen drops out far away.
LOWER = np.array([100, 130, 70])
UPPER = np.array([130, 255, 255])

FRAME_W, FRAME_H = 480, 360
CX_REF = FRAME_W // 2   # 240, horizontal center of the frame
CY_REF = FRAME_H // 2   # 180, vertical center of the frame

# PD controller gains (from practice document)
Kp_yaw = 0.4
Kd_yaw = 0.2
Kp_z = 0.4
Kd_z = 0.1

# Forward/backward (distance) PD gains + target apparent size
# Follows you when you move away/closer using the object's apparent size.
Kp_fb = 60
Kd_fb = 20
AREA_REF = 14000       # target bounding-box area in px; tune with the 'area=' print
FB_DEADBAND = 0.15     # relative area error below this -> no fb movement (anti-creep)
FB_LIMIT = 30          # max forward/backward speed (20 saturated 65% of a flight)
UD_LIMIT = 35          # max up/down speed (20 let a fast-raised target exit the top)

# Detection robustness
MIN_AREA = 500                      # ignore blobs smaller than this (anti-noise)
KERNEL = np.ones((5, 5), np.uint8)  # for morphological clean-up

# Tracking robustness
MIN_SOLIDITY = 0.75      # to ACQUIRE: contour area / hull area (phone/card ~0.9-1.0)
MIN_SOLIDITY_LOCKED = 0.5  # once locked the position gate protects us; motion blur /
                           # a finger over the screen drops solidity to ~0.75-0.8
MAX_JUMP_PX = 150        # while locked, ignore blobs farther than this from the target
JUMP_GROW_PX = 10        # ...widened by this per lost frame (target keeps moving)
SMOOTH_ALPHA = 0.5       # EMA on cx, cy, area (1.0 = no smoothing)
LOST_HOLD_FRAMES = 12    # dropout up to ~0.6 s: keep turning/climbing as before
LOST_RESET_FRAMES = 40   # lost ~2 s: drop the lock and accept any blob again
YAW_DEADBAND_PX = 20     # no yaw correction inside this band (avoids jitter)
Z_DEADBAND_PX = 20
MIN_RC = 15              # the Tello barely reacts to |rc| < ~15
LOG_PATH = "tracking_log.csv"

# HSV range / AREA_REF calibrated with color_detection.py ("Guardar")
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hsv_config.json")
if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH) as f:
        _cfg = json.load(f)
    LOWER = np.array([_cfg["h_min"], _cfg["s_min"], _cfg["v_min"]])
    UPPER = np.array([_cfg["h_max"], _cfg["s_max"], _cfg["v_max"]])
    AREA_REF = int(_cfg.get("area_ref", AREA_REF))
    MIN_SOLIDITY = float(_cfg.get("min_solidity", MIN_SOLIDITY))
    print(f"Loaded {CONFIG_PATH}: LOWER={LOWER.tolist()} UPPER={UPPER.tolist()} "
          f"AREA_REF={AREA_REF} MIN_SOLIDITY={MIN_SOLIDITY}")
else:
    print(f"No {CONFIG_PATH}; using default blue range")

BATTERY_THRESHOLD = 20

PORT = 8080
JPEG_QUALITY = 80
TARGET_FPS = 20


tl_drone = Tello()
tl_drone.connect()
battery = tl_drone.get_battery()
print("Drone battery soc: {0}%".format(battery))
if battery < BATTERY_THRESHOLD:
    print("Battery too low. Aborting.")
    tl_drone.end()
    raise SystemExit

tl_drone.streamon()
frame_read = tl_drone.get_frame_read()


latest_jpeg = None
latest_jpeg_lock = threading.Lock()
stop_event = threading.Event()


HTML_PAGE = b"""<!doctype html>
<html><head><title>Practice 4 - Visual tracking</title>
<style>body{margin:0;background:#111;display:flex;justify-content:center;align-items:center;height:100vh}
img{max-width:100%;max-height:100vh}</style></head>
<body><img src="/stream.mjpg"></body></html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Content-Length', str(len(HTML_PAGE)))
            self.end_headers()
            self.wfile.write(HTML_PAGE)
            return

        if self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Cache-Control', 'no-cache')
            self.send_header('Content-Type',
                             'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            period = 1.0 / TARGET_FPS
            try:
                while not stop_event.is_set():
                    loop_start = time.time()
                    with latest_jpeg_lock:
                        data = latest_jpeg
                    if data is None:
                        time.sleep(0.03)
                        continue
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(
                        "Content-Length: {0}\r\n\r\n".format(len(data)).encode())
                    self.wfile.write(data)
                    self.wfile.write(b"\r\n")
                    elapsed = time.time() - loop_start
                    if elapsed < period:
                        time.sleep(period - elapsed)
            except (BrokenPipeError, ConnectionResetError):
                return
            return

        self.send_error(404)

    def log_message(self, *_):
        pass


def pick_target(contours, lock, lost_frames=0, last_area=None):
    """Best blob: big, compact (solidity) and, if locked, close to the
    last target position, so a bigger same-color thing in the background
    can't steal the track."""
    best, best_score = None, -1.0
    min_sol = MIN_SOLIDITY if lock is None else MIN_SOLIDITY_LOCKED
    max_jump = MAX_JUMP_PX + JUMP_GROW_PX * lost_frames
    for c in contours:
        a = cv2.contourArea(c)
        if a < MIN_AREA:
            continue
        hull_a = cv2.contourArea(cv2.convexHull(c))
        solidity = a / hull_a if hull_a > 0 else 0.0
        if solidity < min_sol:
            continue
        x, y, w, h = cv2.boundingRect(c)
        cx, cy = x + w / 2.0, y + h / 2.0
        if lock is not None:
            d = float(np.hypot(cx - lock[0], cy - lock[1]))
            if d > max_jump:
                continue
            # Re-acquiring after a dropout: size must be plausible (a 800 px
            # blob right after losing a 14000 px target is something else)
            if lost_frames > 0 and last_area and not (0.2 * last_area <= w * h <= 5 * last_area):
                continue
            score = a / (1.0 + d / 50.0)
        else:
            score = a
        if score > best_score:
            best, best_score = (x, y, w, h, solidity), score
    return best


def shape_cmd(cmd, error, deadband):
    """Deadband + minimum effective command (the Tello ignores tiny rc)."""
    if abs(error) <= deadband:
        return 0
    if cmd * error > 0 and abs(cmd) < MIN_RC:
        return int(np.sign(cmd) * MIN_RC)
    return int(cmd)


def control_loop():
    period = 1.0 / TARGET_FPS
    global latest_jpeg

    prev_error_yaw = 0
    prev_error_z = 0
    prev_error_fb = 0

    lock = None            # last smoothed target center (cx, cy)
    s_cx = s_cy = s_area = None
    lost_frames = LOST_RESET_FRAMES + 1
    last_cmd = (0, 0, 0, 0)
    t0 = time.time()
    n = 0

    log = open(LOG_PATH, "w")
    log.write("t,status,cx,cy,area,solidity,lost_frames,mask_max,fb,ud,yaw\n")

    # Initial hovering
    tl_drone.takeoff()
    time.sleep(2)

    while not stop_event.is_set():
        loop_start = time.time()
        frame = frame_read.frame
        if frame is None:
            time.sleep(0.03)
            continue

        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, LOWER, UPPER)
        # Clean the mask: OPEN removes speckle noise, CLOSE fills glare holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        target = pick_target(contours, lock, lost_frames, s_area)
        # Diagnostics: biggest blob in the mask even if rejected
        # (0 -> color/light problem; >0 while LOST -> filter rejected it)
        mask_max = max((cv2.contourArea(c) for c in contours), default=0.0)
        solidity = 0.0
        if target is not None:
            x, y, w, h, solidity = target
            raw_cx, raw_cy, raw_area = x + w / 2.0, y + h / 2.0, float(w * h)

            reacquired = lost_frames > 0
            if s_cx is None or lost_frames > LOST_HOLD_FRAMES:
                s_cx, s_cy, s_area = raw_cx, raw_cy, raw_area
            else:
                a = SMOOTH_ALPHA
                s_cx = a * raw_cx + (1 - a) * s_cx
                s_cy = a * raw_cy + (1 - a) * s_cy
                s_area = a * raw_area + (1 - a) * s_area
            lock = (s_cx, s_cy)
            lost_frames = 0

            error_yaw = s_cx - CX_REF
            error_z = CY_REF - s_cy
            # Small area = far away -> go forward; big area = too close -> go back.
            error_fb = (AREA_REF - s_area) / AREA_REF

            # Re-seed the D terms after a dropout so they don't kick
            if reacquired:
                prev_error_yaw, prev_error_z, prev_error_fb = error_yaw, error_z, error_fb

            # Yaw (center horizontally by rotating)
            yaw_speed = Kp_yaw * error_yaw + Kd_yaw * (error_yaw - prev_error_yaw)
            yaw_speed = shape_cmd(int(np.clip(yaw_speed, -90, 90)), error_yaw, YAW_DEADBAND_PX)

            # Height (center vertically -> follows up/down)
            ud = Kp_z * error_z + Kd_z * (error_z - prev_error_z)
            ud = shape_cmd(int(np.clip(ud, -UD_LIMIT, UD_LIMIT)), error_z, Z_DEADBAND_PX)

            # Distance (follows when you move away/closer)
            if abs(error_fb) < FB_DEADBAND:
                fb = 0
            else:
                fb = Kp_fb * error_fb + Kd_fb * (error_fb - prev_error_fb)
                fb = int(np.clip(fb, -FB_LIMIT, FB_LIMIT))
                if fb * error_fb > 0 and abs(fb) < MIN_RC:
                    fb = int(np.sign(fb) * MIN_RC)

            prev_error_yaw, prev_error_z, prev_error_fb = error_yaw, error_z, error_fb
            last_cmd = (0, fb, ud, yaw_speed)
            status = "TRACK"

            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            cv2.circle(frame, (int(s_cx), int(s_cy)), 5, (0, 0, 255), -1)
        else:
            lost_frames += 1
            if lost_frames <= LOST_HOLD_FRAMES:
                # Brief dropout: keep turning/climbing toward where it went,
                # but never drive forward blind
                _, _, ud_h, yaw_h = last_cmd
                last_cmd = (0, 0, ud_h, yaw_h)
                status = "HOLD"
            else:
                last_cmd = (0, 0, 0, 0)
                status = "LOST"
            if lost_frames > LOST_RESET_FRAMES:
                lock = None

        # send_rc_control(lr, fb, ud, yaw)
        tl_drone.send_rc_control(*last_cmd)

        _, fb_c, ud_c, yaw_c = last_cmd
        color = {"TRACK": (0, 200, 0), "HOLD": (0, 200, 255), "LOST": (0, 0, 255)}[status]
        cv2.putText(frame, f"{status}  fb={fb_c} ud={ud_c} yaw={yaw_c}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        t = time.time() - t0
        if status == "TRACK":
            log.write(f"{t:.2f},{status},{s_cx:.0f},{s_cy:.0f},{s_area:.0f},"
                      f"{solidity:.2f},{lost_frames},{mask_max:.0f},{fb_c},{ud_c},{yaw_c}\n")
        else:
            log.write(f"{t:.2f},{status},,,,,{lost_frames},{mask_max:.0f},"
                      f"{fb_c},{ud_c},{yaw_c}\n")
        n += 1
        if n % 10 == 0:
            log.flush()
            print(f"[{status}] area={s_area or 0:.0f} (AREA_REF={AREA_REF}) "
                  f"fb={fb_c} ud={ud_c} yaw={yaw_c}")

        ok, buf = cv2.imencode('.jpg', frame,
                               [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            with latest_jpeg_lock:
                latest_jpeg = buf.tobytes()

        elapsed = time.time() - loop_start
        if elapsed < period:
            time.sleep(period - elapsed)

    log.close()


server = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
server.daemon_threads = True
print("Open http://localhost:{0} in your browser (Ctrl+C to land)".format(PORT))

server_thread = threading.Thread(target=server.serve_forever, daemon=True)
server_thread.start()

worker = threading.Thread(target=control_loop, daemon=True)
worker.start()

try:
    while worker.is_alive():
        worker.join(0.5)
except KeyboardInterrupt:
    print("\nRemote stop - L A N D I N G ...")
finally:
    stop_event.set()
    try:
        tl_drone.send_rc_control(0, 0, 0, 0)
        tl_drone.land()
    except Exception as e:
        print(f"Landing error: {e}")
    server.shutdown()
    server.server_close()
    try:
        tl_drone.streamoff()
    except Exception:
        pass
    tl_drone.end()
