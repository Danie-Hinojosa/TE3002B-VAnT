from djitellopy import Tello
import cv2
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


PORT = 8080
JPEG_QUALITY = 80
TARGET_WIDTH = 480   # downscaled from native 960 -> faster over HTTP
TARGET_FPS = 20


tl_drone = Tello()
tl_drone.connect()
print("Drone battery soc: {0}%".format(tl_drone.get_battery()))
tl_drone.streamon()
frame_read = tl_drone.get_frame_read()


HTML_PAGE = b"""<!doctype html>
<html><head><title>Tello stream</title>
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
                while True:
                    loop_start = time.time()
                    frame = frame_read.frame
                    if frame is None:
                        time.sleep(0.03)
                        continue
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    h, w = frame.shape[:2]
                    if w != TARGET_WIDTH:
                        frame = cv2.resize(frame, (TARGET_WIDTH,
                                                   int(h * TARGET_WIDTH / w)))
                    ok, buf = cv2.imencode(
                        '.jpg', frame,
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
                    elapsed = time.time() - loop_start
                    if elapsed < period:
                        time.sleep(period - elapsed)
            except (BrokenPipeError, ConnectionResetError):
                return
            return

        self.send_error(404)

    def log_message(self, *_):
        pass


server = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
server.daemon_threads = True   # streaming handlers die with the program
print("Open http://localhost:{0} in your browser (Ctrl+C to stop)".format(PORT))

server_thread = threading.Thread(target=server.serve_forever, daemon=True)
server_thread.start()

try:
    while server_thread.is_alive():
        server_thread.join(0.5)
except KeyboardInterrupt:
    print("\nShutting down...")
finally:
    server.shutdown()
    server.server_close()
    try:
        tl_drone.streamoff()
    except Exception:
        pass
    tl_drone.end()
