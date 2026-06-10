from djitellopy import Tello
import cv2
import av
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


BATTERY_THRESHOLD = 20
OUTPUT_FILE = "flight.mp4"
FPS = 30

# Circular trajectory (same parameters as circular_trajectory.py)
FB_VEL = 25            # forward stick value
YAW_RATE = 36          # yaw stick value
UP_BIAS = 5            # small upward bias to counter altitude drift
FLIGHT_SECONDS = 20    # one full 360 deg lap

PORT = 8080
JPEG_QUALITY = 80
STREAM_WIDTH = 480
STREAM_FPS = 20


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

# wait for the first valid frame
t0 = time.time()
while frame_read.frame is None and time.time() - t0 < 5:
    time.sleep(0.05)
if frame_read.frame is None:
    print("No video frames received.")
    tl_drone.streamoff()
    tl_drone.end()
    raise SystemExit

height, width = frame_read.frame.shape[:2]


class AVVideoWriter:
    """H.264 mp4 writer using PyAV (avoids opencv-python's broken mp4v encoder)."""

    def __init__(self, filename, fps, width, height):
        self.container = av.open(filename, mode='w')
        self.stream = self.container.add_stream('h264', rate=fps)
        self.stream.width = width
        self.stream.height = height
        self.stream.pix_fmt = 'yuv420p'
        self.stream.options = {'crf': '23'}

    def write(self, frame_bgr):
        frame = av.VideoFrame.from_ndarray(frame_bgr, format='bgr24')
        for packet in self.stream.encode(frame):
            self.container.mux(packet)

    def release(self):
        for packet in self.stream.encode():  # flush
            self.container.mux(packet)
        self.container.close()


writer = AVVideoWriter(OUTPUT_FILE, FPS, width, height)
print("Recording H.264 -> {0}".format(OUTPUT_FILE))


HTML_PAGE = b"""<!doctype html>
<html><head><title>Tello flight</title>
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
            period = 1.0 / STREAM_FPS
            try:
                while True:
                    loop_start = time.time()
                    f = frame_read.frame
                    if f is None:
                        time.sleep(0.03)
                        continue
                    f = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
                    h, w = f.shape[:2]
                    if w != STREAM_WIDTH:
                        f = cv2.resize(f, (STREAM_WIDTH,
                                           int(h * STREAM_WIDTH / w)))
                    ok, buf = cv2.imencode(
                        '.jpg', f,
                        [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
                    if not ok:
                        continue
                    data = buf.tobytes()
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(
                        "Content-Length: {0}\r\n\r\n".format(len(data)).encode())
                    self.wfile.write(data)
                    self.wfile.write(b"\r\n")
                    dt = time.time() - loop_start
                    if dt < period:
                        time.sleep(period - dt)
            except (BrokenPipeError, ConnectionResetError):
                return
            return

        self.send_error(404)

    def log_message(self, *_):
        pass


server = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
server.daemon_threads = True
server_thread = threading.Thread(target=server.serve_forever, daemon=True)
server_thread.start()
print("Live stream: http://localhost:{0}".format(PORT))

try:
    tl_drone.takeoff()
    time.sleep(2)
    tl_drone.move_up(50)

    print("Starting circular trajectory")
    tl_drone.send_rc_control(0, FB_VEL, UP_BIAS, YAW_RATE)

    period = 1.0 / FPS
    frames_written = 0
    start = time.time()
    while time.time() - start < FLIGHT_SECONDS:
        loop_start = time.time()
        frame = frame_read.frame
        if frame is not None:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)
            frames_written += 1
        dt = time.time() - loop_start
        if dt < period:
            time.sleep(period - dt)

    # Mandatory rc stop per PDF
    tl_drone.send_rc_control(0, 0, 0, 0)
    time.sleep(2)
    print("Frames written: {0}".format(frames_written))

    try:
        tl_drone.land()
    except Exception:
        print("Drone already on the ground, skipping land.")
        tl_drone.is_flying = False

except KeyboardInterrupt:
    print("\nInterrupted — landing.")
    try:
        tl_drone.send_rc_control(0, 0, 0, 0)
    except Exception:
        pass
    try:
        tl_drone.land()
    except Exception:
        tl_drone.is_flying = False
finally:
    writer.release()
    server.shutdown()
    server.server_close()
    try:
        tl_drone.streamoff()
    except Exception:
        pass
    tl_drone.end()
    print("Video saved to {0}".format(OUTPUT_FILE))
