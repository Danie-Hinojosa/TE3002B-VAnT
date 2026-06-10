"""Calibrate EPSILON_D_PERSON and the sideways-gate aspect at the desired follow distance.

NO FLYING. Procedure:
  1. The TARGET person stands at the desired follow distance (suggest 2.0 m), facing the drone.
  2. Hold the powered Tello at nominal hover height, camera horizontal and squared to the person.
  3. Run this script. It averages frames where all 4 torso landmarks are confident.
  4. Copy the printed values into config.py (EPSILON_D_PERSON, and sanity-check ASPECT_MIN).

Per-subject: re-run when switching the tracked person. Press 'q' to abort.
"""
import time

import cv2
import numpy as np
from djitellopy import Tello

from config import (
    F_PIX,
    IMG_H,
    IMG_W,
    REAL_SHOULDER_WIDTH_M,
    TORSO_LANDMARKS,
    VIS_MIN,
)
from pose_detector import PoseDetector, draw_pose


def main():
    tello = Tello()
    tello.connect()
    print(f"Battery: {tello.get_battery()}%")
    tello.streamon()

    detector = PoseDetector()
    fr = tello.get_frame_read()

    eps_samples, aspect_samples, span_samples = [], [], []
    target_n = 60
    print(f"Collecting {target_n} samples — person stands at desired follow distance, facing drone.")
    try:
        while len(eps_samples) < target_n:
            frame = fr.frame
            if frame is None:
                time.sleep(0.01)
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            landmarks = detector.process(frame, time.time() * 1000)

            ok = landmarks is not None and all(
                landmarks[i].visibility >= VIS_MIN for i in TORSO_LANDMARKS
            )
            if ok:
                pts_px = np.array([[landmarks[i].x * IMG_W, landmarks[i].y * IMG_H]
                                   for i in TORSO_LANDMARKS])
                u = pts_px[:, 0] - IMG_W / 2.0
                n = IMG_H / 2.0 - pts_px[:, 1]
                u_g, n_g = u.mean(), n.mean()
                mu20 = ((u - u_g) ** 2).sum()
                mu02 = ((n - n_g) ** 2).sum()
                eps_samples.append(mu20 + mu02)

                span = float(np.hypot(*(pts_px[0] - pts_px[1])))
                sh_mid = (pts_px[0] + pts_px[1]) / 2.0
                hip_mid = (pts_px[2] + pts_px[3]) / 2.0
                torso_h = abs(sh_mid[1] - hip_mid[1]) + 1e-6
                aspect_samples.append(span / torso_h)
                span_samples.append(span)
                draw_pose(frame, landmarks, IMG_W, IMG_H)

            cv2.putText(frame, f"samples: {len(eps_samples)}/{target_n}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.imshow("Person calibration", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                return
    finally:
        cv2.destroyAllWindows()
        tello.streamoff()
        tello.end()
        detector.close()

    eps = np.array(eps_samples)
    aspect = np.array(aspect_samples)
    span = np.array(span_samples)
    range_est = F_PIX * REAL_SHOULDER_WIDTH_M / span.mean()
    print()
    print(f"EPSILON_D_PERSON (median): {np.median(eps):.0f}")
    print(f"  eps mean {eps.mean():.0f}  std {eps.std():.0f} ({100*eps.std()/eps.mean():.1f}%)")
    print(f"aspect (shoulder/torso) mean: {aspect.mean():.2f}  min seen: {aspect.min():.2f}")
    print(f"shoulder span mean: {span.mean():.1f} px → est. follow distance: {range_est:.2f} m")
    print(f"  (assumes REAL_SHOULDER_WIDTH_M={REAL_SHOULDER_WIDTH_M}; adjust if distance is off)")
    print()
    print("→ paste into config.py:")
    print(f"    EPSILON_D_PERSON = {np.median(eps):.0f}")
    print(f"    # frontal aspect ~{aspect.mean():.2f}; keep ASPECT_MIN well below it (~{0.6*aspect.mean():.2f})")


if __name__ == "__main__":
    main()
