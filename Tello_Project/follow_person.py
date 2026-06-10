"""Person following via IBVS (MediaPipe Pose) — REAL FLIGHT.

The drone keeps a person centered (yaw), at constant image height (altitude), and at a
calibrated standoff distance (forward/back). It points at and approaches a HUMAN, so it
carries hard safety interlocks. READ SAFETY.md and pass person_test.py (props off) first.
Set SAFETY_CHECKLIST_ACK = True in config.py to enable takeoff.

Manual controls (work even if the video window is not focused, via pynput — REQUIRED):
    e  → EMERGENCY STOP (motors off immediately; drone drops; only for an imminent strike)
    l  → land now
    q  → land (only when the OpenCV window is focused)
    Ctrl+C → land (a second Ctrl+C during landing forces the default handler)

Loop-level safety (per-frame law + range floor live in control_person.py / pose_features.py):
    - all Tello commands serialized through one cmd_lock (single owner of the UDP channel)
    - independent WATCHDOG thread, armed ONLY during the main loop: neutralize → land → emergency
    - detection-loss / stale-video: active brake → hover → retreat-and-land after timeout
    - per-loop battery, fail-safe altitude clamp, max flight time, loop-rate floor
    - target-swap (centroid jump) rejection; flicker-robust lost timer
"""
import csv
import signal
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from djitellopy import Tello

from config import (
    CLIMB_TIMEOUT_S,
    CLIMB_UD,
    CTRL_HZ_PERSON,
    CONFIRM_FRAMES,
    FRAME_STALE_S,
    H_MAX_CM,
    H_MIN_CM,
    BRAKE_FB,
    BRAKE_TIME_S,
    JUMP_THRESH_PX,
    SEARCH_DELAY_S,
    SEARCH_YAW,
    SEARCH_TIMEOUT_S,
    STALE_GRACE_S,
    TAKEOFF_ALT_CM,
    MAX_FLIGHT_TIME_S,
    MIN_BATTERY_PCT,
    MIN_LOOP_HZ,
    SAFETY_CHECKLIST_ACK,
    VIDEO_BITRATE_MBPS,
    WATCHDOG_S,
    IMG_H,
    IMG_W,
)
from control_person import compute_command
from pose_detector import PoseDetector, draw_pose
from pose_features import PoseFeatureExtractor

try:
    from pynput import keyboard
    HAVE_PYNPUT = True
except Exception:
    HAVE_PYNPUT = False


class FrameGrabber(threading.Thread):
    """Background reader. Tracks a per-frame timestamp so the loop can detect a frozen stream."""

    def __init__(self, tello):
        super().__init__(daemon=True)
        self.tello = tello
        self.frame = None
        self.frame_ts = 0.0
        self.lock = threading.Lock()
        self.running = True

    def run(self):
        fr = self.tello.get_frame_read()
        last = None
        while self.running:
            f = fr.frame
            # Only stamp as fresh when the frame actually changed; djitellopy hands back the last
            # decoded frame forever on an H.264 stall, which must read as STALE not fresh.
            if f is not None and (last is None or f is not last):
                bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
                with self.lock:
                    self.frame = bgr
                    self.frame_ts = time.time()
                last = f
            time.sleep(1.0 / 60)

    def get(self):
        with self.lock:
            if self.frame is None:
                return None, 0.0
            return self.frame.copy(), self.frame_ts


def main():
    if not SAFETY_CHECKLIST_ACK:
        raise SystemExit(
            "SAFETY_CHECKLIST_ACK is False. Read SAFETY.md, run person_test.py with props "
            "removed to verify signs and gates, then set SAFETY_CHECKLIST_ACK = True in config.py."
        )

    tello = Tello()
    tello.connect()
    batt = tello.get_battery()
    print(f"Battery: {batt}%  Height: {tello.get_height()} cm")
    if batt < MIN_BATTERY_PCT:
        raise SystemExit(f"Battery {batt}% < {MIN_BATTERY_PCT}% — recharge first.")

    # ── one lock owns the Tello command channel (main loop + watchdog + listener) ──
    cmd_lock = threading.Lock()

    # Lower the video bitrate before streaming to reduce H.264 stalls on congested 2.4 GHz WiFi.
    if VIDEO_BITRATE_MBPS in (1, 2, 3, 4, 5):
        try:
            tello.set_video_bitrate(getattr(Tello, f"BITRATE_{VIDEO_BITRATE_MBPS}MBPS"))
            print(f"Video bitrate set to {VIDEO_BITRATE_MBPS} Mbps")
        except Exception as exc:
            print(f"Could not set video bitrate ({exc}); using AUTO.")

    tello.streamon()
    grabber = FrameGrabber(tello)
    grabber.start()

    detector = PoseDetector()
    extractor = PoseFeatureExtractor()

    # ── manual abort (set from any thread). 'e' cuts motors IMMEDIATELY, not via the loop. ──
    flags = {"emergency": False, "land": False}

    def trigger_emergency():
        flags["emergency"] = True
        try:
            with cmd_lock:
                tello.emergency()      # motor cut must not depend on main-loop liveness
        except Exception:
            pass

    def on_press(key):
        try:
            k = key.char
        except AttributeError:
            return
        if k == "e":
            trigger_emergency()
        elif k in ("l", "q"):
            flags["land"] = True

    # A working global emergency hotkey is a HARD precondition for flight.
    if not HAVE_PYNPUT:
        raise SystemExit("pynput unavailable — global emergency stop ('e') would not work. "
                         "Install pynput (pip install pynput) before flying.")
    listener = keyboard.Listener(on_press=on_press)
    try:
        listener.start()
    except Exception as exc:
        raise SystemExit(f"Could not start the global key listener ({exc}); refusing to fly "
                         "without a working emergency stop.")

    signal.signal(signal.SIGINT, lambda *_: flags.__setitem__("land", True))

    # ── independent watchdog: acts ONLY while armed (i.e. during the main loop) ──
    heartbeat = [time.time()]
    wd_stop = {"v": False}
    armed = {"v": False}

    def watchdog():
        landed = False
        emerg = False
        while not wd_stop["v"]:
            if armed["v"]:
                stale = time.time() - heartbeat[0]
                if stale > WATCHDOG_S:
                    try:
                        with cmd_lock:
                            tello.send_rc_control(0, 0, 0, 0)  # kill any lingering command
                    except Exception:
                        pass
                    if stale > 2.0 and not landed:
                        try:
                            with cmd_lock:
                                tello.land()
                        except Exception:
                            pass
                        landed = True
                    if stale > 3.5 and not emerg:
                        try:
                            with cmd_lock:
                                tello.emergency()   # last resort: cut motors
                        except Exception:
                            pass
                        emerg = True
            time.sleep(0.1)

    wd = threading.Thread(target=watchdog, daemon=True)

    # wait for the first REAL frame (keep heartbeat fresh; watchdog not armed yet)
    t0 = time.time()
    while grabber.get()[0] is None and time.time() - t0 < 5.0:
        heartbeat[0] = time.time()
        time.sleep(0.05)
    if grabber.get()[0] is None:
        wd_stop["v"] = True
        listener.stop()
        tello.end()
        raise SystemExit("No video frames received from Tello.")

    log_dir = Path(__file__).parent / "logs"
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / f"follow_{int(time.time())}.csv"
    log = open(log_path, "w", newline="")
    writer = csv.writer(log)
    writer.writerow([
        "t", "detected", "reason",
        "phi_x", "phi_y", "phi_z",
        "range_m", "aspect", "eps",
        "v_lr", "v_fb", "v_ud", "v_yaw",
        "height_cm", "batt", "loop_hz",
    ])

    print("Taking off...")
    with cmd_lock:
        tello.takeoff()
    time.sleep(2.0)
    with cmd_lock:
        tello.send_rc_control(0, 0, 0, 0)

    # ── climb to working altitude BEFORE engaging the follower ──
    # takeoff() settles at ~0.7 m: too low to frame torso+arms → instant "person lost".
    # Height-checked climb to TAKEOFF_ALT_CM; CLIMB_TIMEOUT_S bounds it if the height
    # sensor reads 0 (watchdog not armed yet — keep the heartbeat fresh by hand).
    # 'e'/'l' (pynput) stay live: the flags break the climb and the main loop lands at entry.
    print(f"Climbing to {TAKEOFF_ALT_CM} cm...")
    t_climb = time.time()
    while not flags["emergency"] and not flags["land"]:
        heartbeat[0] = time.time()
        h = tello.get_height()
        h = h if isinstance(h, (int, float)) and h > 0 else None
        if (h is not None and h >= TAKEOFF_ALT_CM) or time.time() - t_climb > CLIMB_TIMEOUT_S:
            print(f"Climb done: height={h if h is not None else '?'} cm")
            break
        with cmd_lock:
            tello.send_rc_control(0, 0, CLIMB_UD, 0)
        time.sleep(0.05)
    with cmd_lock:
        tello.send_rc_control(0, 0, 0, 0)

    phi_prev = None
    prev_centroid = None
    was_detected = False
    brake_until = 0.0
    consec_valid = 0
    search_dir = 1.0   # +1 search right, -1 search left (toward the side the person exited)
    t_now = time.time()
    last_seen = t_now
    t_prev = t_now
    t_takeoff = t_now
    dt_hist = deque(maxlen=20)
    dt_nom = 1.0 / CTRL_HZ_PERSON

    land_mode = "inplace"   # "retreat" for auto-aborts, "emergency" for kill

    # Arm the watchdog only now that takeoff is done and the heartbeat is fresh.
    heartbeat[0] = time.time()
    armed["v"] = True
    wd.start()

    try:
        while True:
            heartbeat[0] = time.time()
            t_now = time.time()
            dt = max(t_now - t_prev, 1e-3)
            t_prev = t_now
            dt_hist.append(dt)
            loop_hz = len(dt_hist) / sum(dt_hist)

            # ── manual aborts ──
            if flags["emergency"]:
                land_mode = "emergency"
                print("EMERGENCY STOP")
                break
            if flags["land"]:
                land_mode = "inplace"
                print("Manual land")
                break

            frame, ts = grabber.get()
            fresh = frame is not None and (t_now - ts) <= FRAME_STALE_S

            if fresh:
                landmarks = detector.process(frame, t_now * 1000)
                det = extractor.extract(landmarks)
            else:
                landmarks = None
                det = None

            if det is not None:
                consec_valid += 1
                if prev_centroid is not None and \
                        np.hypot(*(det.centroid_px - prev_centroid)) > JUMP_THRESH_PX:
                    cmd, reason = (0, 0, 0, 0), "reject:jump"   # target swap → reset derivative
                    phi_prev = None
                    extractor.reset()
                else:
                    cmd, reason = compute_command(det, phi_prev, dt)
                    phi_prev = det.phi
                prev_centroid = det.centroid_px
                was_detected = True
                brake_until = 0.0
                if abs(det.phi[0]) > 0.02:           # remember exit side for a later search
                    search_dir = 1.0 if det.phi[0] > 0 else -1.0
                if consec_valid >= CONFIRM_FRAMES:   # flicker must not postpone the lost timer
                    last_seen = t_now
            else:
                consec_valid = 0
                phi_prev = None
                prev_centroid = None
                if was_detected:                 # detected → lost: start active brake
                    brake_until = t_now + BRAKE_TIME_S
                    was_detected = False
                stale_video = frame is not None and not fresh
                lost_for = t_now - last_seen
                if t_now < brake_until:
                    cmd, reason = (0, BRAKE_FB, 0, 0), "loss:brake"
                elif stale_video:
                    cmd, reason = (0, 0, 0, 0), "stale-video"   # blind: hover, do NOT search
                elif lost_for < SEARCH_DELAY_S:
                    cmd, reason = (0, 0, 0, 0), "loss:hover"     # brief blip → hover, don't yaw yet
                else:
                    # active search: yaw in place toward the side the person exited
                    cmd = (0, 0, 0, int(SEARCH_YAW * search_dir))
                    reason = "search:R" if search_dir > 0 else "search:L"
                # Frozen stream → hover-grace; genuine person-loss → search then abort.
                timeout = STALE_GRACE_S if stale_video else SEARCH_TIMEOUT_S
                if lost_for > timeout:
                    land_mode = "retreat"
                    print(f"{'Video stalled' if stale_video else 'Search failed'} > {timeout}s — retreat and land.")
                    break

            v_lr, v_fb, v_ud, v_yaw = cmd

            # Fail-safe altitude clamp: 0 / non-numeric height = unknown → forbid DESCENT
            # (block climb only on a confirmed high reading; climb is the safe-from-ground way).
            h = tello.get_height()
            h = h if isinstance(h, (int, float)) and h > 0 else None
            if (h is None or h <= H_MIN_CM) and v_ud < 0:
                v_ud = 0
            if h is not None and h >= H_MAX_CM and v_ud > 0:
                v_ud = 0

            # per-loop battery / max flight time / loop-rate floor
            batt = tello.get_battery()
            if batt < MIN_BATTERY_PCT:
                land_mode = "retreat"; print(f"Battery {batt}% — retreat and land."); break
            if t_now - t_takeoff > MAX_FLIGHT_TIME_S:
                land_mode = "retreat"; print("Max flight time — retreat and land."); break
            if len(dt_hist) == dt_hist.maxlen and loop_hz < MIN_LOOP_HZ:
                land_mode = "retreat"; print(f"Loop {loop_hz:.1f} Hz < {MIN_LOOP_HZ} — retreat and land."); break

            with cmd_lock:
                tello.send_rc_control(v_lr, v_fb, v_ud, v_yaw)

            writer.writerow([
                f"{t_now - t_takeoff:.3f}", int(det is not None), reason,
                *(det.phi[:3].tolist() if det is not None else [0, 0, 0]),
                f"{det.range_m:.3f}" if det is not None else 0,
                f"{det.aspect:.3f}" if det is not None else 0,
                f"{det.eps:.0f}" if det is not None else 0,
                v_lr, v_fb, v_ud, v_yaw,
                h if h is not None else 0, batt, f"{loop_hz:.1f}",
            ])

            # HUD
            if frame is not None:
                if det is not None and landmarks is not None:
                    draw_pose(frame, landmarks, IMG_W, IMG_H)
                    cv2.circle(frame, tuple(det.centroid_px.astype(int)), 6, (0, 0, 255), -1)
                cv2.line(frame, (IMG_W // 2, 0), (IMG_W // 2, IMG_H), (80, 80, 80), 1)
                cv2.line(frame, (0, IMG_H // 2), (IMG_W, IMG_H // 2), (80, 80, 80), 1)
                col = (0, 255, 0) if reason.startswith("ok") else (0, 165, 255)
                info = (f"r={det.range_m:.2f}m a={det.aspect:.2f} pt{det.point_dir:+d}"
                        if det is not None else reason)
                cv2.putText(frame, f"v=[{v_lr:+d} {v_fb:+d} {v_ud:+d} {v_yaw:+d}] {info}",
                            (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
                cv2.putText(frame, f"[{reason}] {loop_hz:.0f}Hz batt={batt}% (e=STOP l=land q=land)",
                            (10, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                cv2.imshow("Person following (e=STOP)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                land_mode = "inplace"; break

            sleep_t = dt_nom - (time.time() - t_now)
            if sleep_t > 0:
                time.sleep(sleep_t)

    except Exception as exc:
        print(f"Loop error: {exc} — landing.")
    finally:
        # Disarm + join the watchdog FIRST so it cannot fight the retreat or double-land.
        armed["v"] = False
        wd_stop["v"] = True
        if wd.is_alive():
            wd.join(timeout=0.5)
        # A second Ctrl+C should now break a hung land instead of being swallowed.
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        try:
            if land_mode == "emergency":
                with cmd_lock:
                    tello.emergency()
            else:
                with cmd_lock:
                    tello.send_rc_control(0, 0, 0, 0)
                if land_mode == "retreat":          # back away from the person, then land
                    t_r = time.time()
                    while time.time() - t_r < 1.0:
                        with cmd_lock:
                            tello.send_rc_control(0, -20, 0, 0)
                        time.sleep(0.05)
                    with cmd_lock:
                        tello.send_rc_control(0, 0, 0, 0)
                    time.sleep(0.2)
                with cmd_lock:
                    tello.land()
        except Exception as exc:
            print(f"Land error: {exc}")
        # We have already handled landing/motor-cut; stop end() from re-issuing a blocking land().
        tello.is_flying = False
        grabber.running = False
        listener.stop()
        time.sleep(0.2)
        tello.end()           # end() also does streamoff once
        detector.close()
        log.close()
        cv2.destroyAllWindows()
        print(f"Log: {log_path}")


if __name__ == "__main__":
    main()
