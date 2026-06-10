# Practice 4 - UAV Visual Tracking
# Evidence 2: Visual tracking with PD controller (yaw + height) - browser stream
# Daniel Eduardo Hinojosa Alvarado - A00838156
# Module: Unmanned Aerial Vehicles

from djitellopy import Tello
import cv2
import numpy as np
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


# HSV range for green detection (from practice document)
LOWER = np.array([50, 100, 100])
UPPER = np.array([70, 255, 255])

FRAME_W, FRAME_H = 480, 360
CX_REF = FRAME_W // 2   # 240, horizontal center of the frame
CY_REF = FRAME_H // 2   # 180, vertical center of the frame

# PD controller gains (from practice document)
Kp_yaw = 0.4
Kd_yaw = 0.2
Kp_z = 0.3
Kd_z = 0.1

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


def control_loop():
    period = 1.0 / TARGET_FPS
    global latest_jpeg

    prev_error_yaw = 0
    prev_error_z = 0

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
        contours, _ = cv2.findContours(mask, cv2.RETR_TREE,
                                       cv2.CHAIN_APPROX_SIMPLE)

        if contours:
            largest = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest)
            cx = x + w // 2
            cy = y + h // 2
            area = w * h

            object_region = hsv[y:y+h, x:x+w]
            avg_color_rgb = cv2.mean(object_region)[:3]
            print(f"RGB color: R={avg_color_rgb[2]:.2f}, "
                  f"G={avg_color_rgb[1]:.2f}, "
                  f"B={avg_color_rgb[0]:.2f}")

            # Yaw control
            error_yaw = cx - CX_REF
            derivative_yaw = error_yaw - prev_error_yaw
            yaw_speed = int(Kp_yaw * error_yaw + Kd_yaw * derivative_yaw)
            yaw_speed = int(np.clip(yaw_speed, -90, 90))

            # Height (z) control
            error_z = CY_REF - cy
            derivative_z = error_z - prev_error_z
            ud = int(Kp_z * error_z + Kd_z * derivative_z)
            ud = int(np.clip(ud, -20, 20))

            # send_rc_control(lr, fb, ud, yaw)
            tl_drone.send_rc_control(0, 0, ud, yaw_speed)
            prev_error_yaw = error_yaw
            prev_error_z = error_z

            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.circle(frame, (cx, cy), 5, (255, 0, 0), -1)
            cv2.putText(frame, "Green detected", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            print("[INFO] Green not detected.")
            tl_drone.send_rc_control(0, 0, 0, 0)

        ok, buf = cv2.imencode('.jpg', frame,
                               [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            with latest_jpeg_lock:
                latest_jpeg = buf.tobytes()

        elapsed = time.time() - loop_start
        if elapsed < period:
            time.sleep(period - elapsed)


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
