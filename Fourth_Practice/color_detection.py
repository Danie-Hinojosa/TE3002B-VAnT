# Practice 4 - UAV Visual Tracking
# Evidence 1: Color-based visual detection (no flight) - browser stream
# Daniel Eduardo Hinojosa Alvarado - A00838156
# Module: Unmanned Aerial Vehicles
#
# HSV calibrator: open http://localhost:8080 and tune the H/S/V sliders while
# watching the mask, or click the object in the image to auto-fill a range.
# "Guardar" writes hsv_config.json, which visual_tracking.py loads at start.

from djitellopy import Tello
import cv2
import numpy as np
import json
import os
import time
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs


CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hsv_config.json")

# Default HSV range for blue (OpenCV H is 0-179: blue ~100-130).
# Overridden by hsv_config.json if it exists.
LOWER = np.array([100, 130, 70])
UPPER = np.array([130, 255, 255])

FRAME_W, FRAME_H = 480, 360
PORT = 8080
JPEG_QUALITY = 80
TARGET_FPS = 20

# Detection robustness (same as visual_tracking.py)
MIN_AREA = 500                      # ignore blobs smaller than this (anti-noise)
KERNEL = np.ones((5, 5), np.uint8)  # for morphological clean-up
MIN_SOLIDITY = 0.75                 # visual_tracking needs this to ACQUIRE the target

# Click-to-pick: half-widths of the range built around the clicked color
PICK_DH, PICK_DS, PICK_DV = 10, 60, 70

params_lock = threading.Lock()
hsv_params = {"h_min": int(LOWER[0]), "s_min": int(LOWER[1]), "v_min": int(LOWER[2]),
              "h_max": int(UPPER[0]), "s_max": int(UPPER[1]), "v_max": int(UPPER[2])}
stats = {"area": 0, "solidity": 0.0}
latest_hsv = None

if os.path.exists(CONFIG_PATH):
    with open(CONFIG_PATH) as f:
        cfg = json.load(f)
    hsv_params.update({k: int(cfg[k]) for k in hsv_params if k in cfg})
    print(f"Loaded {CONFIG_PATH}: {hsv_params}")


tl_drone = Tello()
tl_drone.connect()
print("Drone battery soc: {0}%".format(tl_drone.get_battery()))
tl_drone.streamon()
frame_read = tl_drone.get_frame_read()


latest_jpeg = None
latest_jpeg_lock = threading.Lock()
stop_event = threading.Event()


HTML_PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Practice 4 - HSV calibration</title>
<style>
body{margin:0;background:#111;color:#ddd;font-family:sans-serif}
#wrap{display:flex;flex-direction:column;align-items:center;gap:10px;padding:10px}
img{max-width:100%;cursor:crosshair;border:1px solid #333}
#panel{display:grid;grid-template-columns:repeat(2,minmax(260px,1fr));gap:6px 30px}
label{display:flex;align-items:center;gap:8px}
label span{width:48px}
input[type=range]{flex:1}
output{width:36px;text-align:right;font-family:monospace}
button{padding:8px 16px;font-size:15px;cursor:pointer}
#msg{font-family:monospace;min-height:1.2em}
small{color:#888}
</style></head>
<body><div id="wrap">
<img id="cam" src="/stream.mjpg" title="Click the object to pick its color">
<small>Izquierda: camara (click sobre el sueter para auto-calibrar). Derecha: mascara (blanco = detectado).</small>
<div id="panel"></div>
<div><button id="save">Guardar en hsv_config.json</button>
<button id="reset">Ampliar S/V (+-20)</button></div>
<div id="msg"></div>
</div>
<script>
const keys=[["h_min",179],["h_max",179],["s_min",255],["s_max",255],["v_min",255],["v_max",255]];
const panel=document.getElementById("panel"), msg=document.getElementById("msg");
const inputs={};
for(const [k,max] of keys){
  const l=document.createElement("label");
  l.innerHTML=`<span>${k}</span><input type=range min=0 max=${max} id=${k}><output id=o_${k}></output>`;
  panel.appendChild(l);
  inputs[k]=l.querySelector("input");
  inputs[k].addEventListener("input",send);
}
function show(p){for(const k in inputs){inputs[k].value=p[k];document.getElementById("o_"+k).textContent=p[k];}}
let t=null;
function send(){
  const q=new URLSearchParams();
  for(const k in inputs){q.set(k,inputs[k].value);document.getElementById("o_"+k).textContent=inputs[k].value;}
  clearTimeout(t); t=setTimeout(()=>fetch("/set?"+q),40);
}
fetch("/params").then(r=>r.json()).then(show);
document.getElementById("cam").addEventListener("click",e=>{
  const r=e.target.getBoundingClientRect();
  const x=(e.clientX-r.left)/r.width, y=(e.clientY-r.top)/r.height;
  fetch(`/pick?x=${x}&y=${y}`).then(r=>r.json()).then(p=>{show(p);msg.textContent="Color tomado: "+JSON.stringify(p.picked||{});});
});
document.getElementById("save").onclick=()=>fetch("/save").then(r=>r.json()).then(p=>msg.textContent="Guardado: "+JSON.stringify(p));
document.getElementById("reset").onclick=()=>{
  for(const k of ["s_min","v_min"]) inputs[k].value=Math.max(0,+inputs[k].value-20);
  for(const k of ["s_max","v_max"]) inputs[k].value=Math.min(255,+inputs[k].value+20);
  send();
};
</script></body></html>
""".encode()


def json_reply(handler, obj):
    data = json.dumps(obj).encode()
    handler.send_response(200)
    handler.send_header('Content-Type', 'application/json')
    handler.send_header('Content-Length', str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}

        if url.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(HTML_PAGE)))
            self.end_headers()
            self.wfile.write(HTML_PAGE)
            return

        if url.path == '/params':
            with params_lock:
                return json_reply(self, dict(hsv_params))

        if url.path == '/set':
            with params_lock:
                for k in hsv_params:
                    if k in q:
                        hsv_params[k] = int(q[k])
                return json_reply(self, dict(hsv_params))

        if url.path == '/pick':
            # Click position is relative to the combined image (camera | mask)
            fx, fy = float(q.get('x', 0)), float(q.get('y', 0))
            px, py = int(fx * 2 * FRAME_W), int(fy * FRAME_H)
            hsv = latest_hsv
            if hsv is None or px >= FRAME_W:
                with params_lock:
                    return json_reply(self, dict(hsv_params))
            x0, x1 = max(0, px - 5), min(FRAME_W, px + 6)
            y0, y1 = max(0, py - 5), min(FRAME_H, py + 6)
            h, s, v = [int(c) for c in np.median(hsv[y0:y1, x0:x1].reshape(-1, 3), axis=0)]
            with params_lock:
                hsv_params.update({
                    "h_min": max(0, h - PICK_DH), "h_max": min(179, h + PICK_DH),
                    "s_min": max(0, s - PICK_DS), "s_max": 255,
                    "v_min": max(0, v - PICK_DV), "v_max": 255})
                out = dict(hsv_params)
            out["picked"] = {"h": h, "s": s, "v": v}
            print(f"Picked HSV=({h},{s},{v}) -> {hsv_params}")
            return json_reply(self, out)

        if url.path == '/save':
            with params_lock:
                cfg = dict(hsv_params)
            if stats["area"] > 0:
                cfg["area_ref"] = int(stats["area"])   # current size = desired following distance
            with open(CONFIG_PATH, "w") as f:
                json.dump(cfg, f, indent=2)
            print(f"Saved {CONFIG_PATH}: {cfg}")
            return json_reply(self, cfg)

        if url.path == '/stream.mjpg':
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


def detection_loop():
    period = 1.0 / TARGET_FPS
    global latest_jpeg, latest_hsv
    n = 0
    while not stop_event.is_set():
        loop_start = time.time()
        frame = frame_read.frame
        if frame is None:
            time.sleep(0.03)
            continue

        # djitellopy delivers RGB; convert to BGR
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        frame = cv2.resize(frame, (FRAME_W, FRAME_H))

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        latest_hsv = hsv
        with params_lock:
            p = dict(hsv_params)
        lower = np.array([p["h_min"], p["s_min"], p["v_min"]])
        upper = np.array([p["h_max"], p["s_max"], p["v_max"]])
        mask = cv2.inRange(hsv, lower, upper)
        # Clean the mask: OPEN removes speckle noise, CLOSE fills glare holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL, iterations=1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, KERNEL, iterations=2)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)

        largest = max(contours, key=cv2.contourArea) if contours else None
        n += 1
        if largest is not None and cv2.contourArea(largest) >= MIN_AREA:
            x, y, w, h = cv2.boundingRect(largest)
            cx, cy = x + w // 2, y + h // 2
            area = w * h
            hull_a = cv2.contourArea(cv2.convexHull(largest))
            solidity = cv2.contourArea(largest) / hull_a if hull_a > 0 else 0.0
            stats["area"], stats["solidity"] = area, solidity

            ok_sol = solidity >= MIN_SOLIDITY
            color = (0, 255, 0) if ok_sol else (0, 165, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.circle(frame, (cx, cy), 5, (0, 0, 255), -1)
            cv2.putText(frame, f"area={area}  solidity={solidity:.2f}"
                        + ("" if ok_sol else " (<0.75!)"), (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            if n % 10 == 0:
                # area -> AREA_REF in visual_tracking.py (saved automatically)
                print(f"area={area} fill={area/(FRAME_W*FRAME_H)*100:.1f}% "
                      f"solidity={solidity:.2f}")
        else:
            stats["area"], stats["solidity"] = 0, 0.0
            cv2.putText(frame, "No detectado", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        cv2.putText(frame, f"H {p['h_min']}-{p['h_max']}  S {p['s_min']}-{p['s_max']}  "
                    f"V {p['v_min']}-{p['v_max']}", (10, FRAME_H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        combined = np.hstack([frame, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)])
        ok, buf = cv2.imencode('.jpg', combined,
                               [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        if ok:
            with latest_jpeg_lock:
                latest_jpeg = buf.tobytes()

        elapsed = time.time() - loop_start
        if elapsed < period:
            time.sleep(period - elapsed)


server = ThreadingHTTPServer(('0.0.0.0', PORT), Handler)
server.daemon_threads = True
print("Open http://localhost:{0} in your browser (Ctrl+C to stop)".format(PORT))

server_thread = threading.Thread(target=server.serve_forever, daemon=True)
server_thread.start()

worker = threading.Thread(target=detection_loop, daemon=True)
worker.start()

try:
    while worker.is_alive():
        worker.join(0.5)
except KeyboardInterrupt:
    print("\nShutting down...")
finally:
    stop_event.set()
    server.shutdown()
    server.server_close()
    try:
        tl_drone.streamoff()
    except Exception:
        pass
    tl_drone.end()
