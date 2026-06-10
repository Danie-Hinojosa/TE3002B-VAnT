"""Ground test for person following — NO FLYING.

Verifies, with props REMOVED, everything follow_person.py will do:
  - MediaPipe detects your torso, landmarks drawn
  - phi = [phi_x, phi_y, phi_z, phi_psi] computed
  - the SAFETY gates (range/D_MIN floor, aspect/sideways, eps band) fire correctly
  - the rc command the drone WOULD send (so you can verify SIGNS before powering props)

Sign check (move yourself relative to the held drone, watch the HUD command line):
  - step RIGHT  → v_yaw should be POSITIVE (drone would rotate to face you)
  - crouch DOWN → v_ud  should be NEGATIVE (drone would descend)
  - step BACK   → v_fb  should be POSITIVE (drone would move forward to close distance)
  If any is reversed, negate the matching KP_PERSON/KD_PERSON index in config.py.

Also try turning SIDEWAYS: the 'GATE: sideways' flag must appear and command go to 0.
Press 'q' to quit.
"""
import time

import cv2

from config import IMG_H, IMG_W
from control_person import compute_command  # shared control + safety logic
from djitellopy import Tello
from pose_detector import PoseDetector, draw_pose
from pose_features import PoseFeatureExtractor


def main():
    tello = Tello()
    tello.connect()
    print(f"Battery: {tello.get_battery()}%  (NO TAKEOFF — ground test)")
    tello.streamon()

    detector = PoseDetector()
    extractor = PoseFeatureExtractor()
    fr = tello.get_frame_read()

    win = "Person test (NO FLY) — q to quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, IMG_W, IMG_H)

    # Wait for a REAL frame. djitellopy seeds fr.frame with a 300x400 black placeholder;
    # the live stream is 720x960. Reject anything smaller than ~700 rows.
    print("Waiting for live video...")
    t_wait = time.time()
    while True:
        f = fr.frame
        if f is not None and f.shape[0] >= 700:
            print(f"Video OK: shape={f.shape} mean_brightness={f.mean():.1f}")
            break
        if time.time() - t_wait > 8.0:
            shp = None if f is None else f.shape
            tello.streamoff(); tello.end(); detector.close()
            raise SystemExit(
                f"No live video after 8s (last frame shape={shp}). The Tello H.264 stream "
                "often wedges after repeated streamon/streamoff. POWER-CYCLE the Tello "
                "(remove/reinsert battery) and rerun."
            )
        time.sleep(0.05)

    phi_prev = None
    t_prev = time.time()
    try:
        while True:
            frame = fr.frame
            if frame is None or frame.shape[0] < 700:
                time.sleep(0.01)
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            t_now = time.time()
            dt = max(t_now - t_prev, 1e-3)
            t_prev = t_now

            landmarks = detector.process(frame, t_now * 1000)
            det = extractor.extract(landmarks)

            cmd, reason = compute_command(det, phi_prev, dt)
            phi_prev = det.phi if det is not None else None
            v_lr, v_fb, v_ud, v_yaw = cmd

            if det is not None and landmarks is not None:
                draw_pose(frame, landmarks, IMG_W, IMG_H)
                c = det.centroid_px.astype(int)
                cv2.circle(frame, tuple(c), 6, (0, 0, 255), -1)

            cv2.line(frame, (IMG_W // 2, 0), (IMG_W // 2, IMG_H), (80, 80, 80), 1)
            cv2.line(frame, (0, IMG_H // 2), (IMG_W, IMG_H // 2), (80, 80, 80), 1)
            y = 25
            if det is not None:
                cv2.putText(frame, f"phi=[{det.phi[0]:+.2f} {det.phi[1]:+.2f} {det.phi[2]:+.2f} 0]",
                            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2); y += 28
                cv2.putText(frame, f"range={det.range_m:.2f}m  aspect={det.aspect:.2f}  eps={det.eps:.0f}  "
                            f"pt_raw={det.point_dir:+d}",
                            (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2); y += 28
            else:
                cv2.putText(frame, "no detection", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2); y += 28
            col = (0, 255, 0) if "ok" in reason else (0, 165, 255)
            cv2.putText(frame, f"WOULD send lr={v_lr:+d} fb={v_fb:+d} ud={v_ud:+d} yaw={v_yaw:+d}",
                        (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2); y += 28
            cv2.putText(frame, f"[{reason}]", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)

            cv2.imshow(win, frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()
        tello.streamoff()
        tello.end()
        detector.close()


if __name__ == "__main__":
    main()
