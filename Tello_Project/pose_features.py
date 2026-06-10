"""MediaPipe Pose → IBVS features for person following.

Design (from the design+safety workflow):
  - 4 torso landmarks (L/R shoulder, L/R hip) as the point set.
  - phi_z = sqrt(EPSILON_D_PERSON / eps_filtered), eps = mu20 + mu02   (apparent size → depth)
  - phi_x = phi_z * u_g / F_PIX   (torso centroid horizontal offset → YAW)
  - phi_y = phi_z * n_g / F_PIX   (torso centroid vertical offset → UD)
  - phi_psi = 0                   (in-plane torso tilt is gait noise — not controlled)

Conventions (per the course's virtual-camera IBVS scheme): centered image coords (origin
at center, n axis UP), F_PIX scaling, image-moment formulas.

This module also returns SAFETY-relevant fields that are independent of phi_z:
  - range_m:   absolute distance estimate from shoulder span (for the D_MIN floor)
  - aspect:    shoulder_span / torso_height (sideways-turn gate)
  - centroid_px, shoulder_span_px (for target-swap detection / HUD)

A PoseFeatureExtractor instance holds the EMA depth state so it can be reset on
detection loss (avoids stale depth after re-acquisition).
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np

from config import (
    ARM_WRISTS,
    ASPECT_MIN,
    ASPECT_NOMINAL,
    EPS_ALPHA,
    EPS_MAX,
    EPS_MIN,
    EPSILON_D_PERSON,
    F_PIX,
    IMG_H,
    IMG_W,
    POINT_EXTEND_FRAC,
    POINT_LEVEL_FRAC,
    POINT_VIS_MIN,
    REAL_SHOULDER_WIDTH_M,
    TORSO_LANDMARKS,
    VIS_MIN,
)

L_SH, R_SH, L_HIP, R_HIP = TORSO_LANDMARKS


@dataclass
class Detection:
    phi: np.ndarray          # [phi_x, phi_y, phi_z, phi_psi]
    eps: float               # smoothed mu20+mu02 (depth size)
    range_m: float           # absolute range estimate from shoulder span (D_MIN floor)
    aspect: float            # shoulder_span_px / torso_height_px (sideways gate)
    centroid_px: np.ndarray  # torso centroid in raw pixel coords (target-swap detection)
    shoulder_span_px: float
    point_dir: int = 0       # RAW pointing gesture this frame: -1 image-left, +1 image-right,
                             # 0 none/ambiguous. Debounced in control_person (POINT_CONFIRM_FRAMES).


def _to_centered(pts_px: np.ndarray) -> np.ndarray:
    """Pixel coords (x right, y down) → centered coords (origin at center, n axis UP)."""
    u = pts_px[:, 0] - IMG_W / 2.0
    n = IMG_H / 2.0 - pts_px[:, 1]
    return np.stack([u, n], axis=1)


def arm_point_dir(lm, sh_i: int, wr_i: int, shoulder_span_px: float,
                  torso_height_px: float) -> int:
    """RAW per-arm pointing test: +1/-1 (image right/left) when THIS arm is extended
    sideways at shoulder height with a confident wrist, else 0. Single source of truth —
    shared by extract() (control path) and draw_pose() (HUD), so what lights up on screen
    is exactly what the controller acts on."""
    # POINT_VIS_MIN, not VIS_MIN: the lite model reads wrists far less confidently than
    # the torso; the torso gate must not veto the gesture.
    if lm[wr_i].visibility < POINT_VIS_MIN:
        return 0
    dx = (lm[wr_i].x - lm[sh_i].x) * IMG_W
    dy = (lm[wr_i].y - lm[sh_i].y) * IMG_H
    if abs(dx) >= POINT_EXTEND_FRAC * shoulder_span_px and \
            abs(dy) <= POINT_LEVEL_FRAC * torso_height_px:
        return 1 if dx > 0 else -1
    return 0


class PoseFeatureExtractor:
    def __init__(self):
        self._eps_f: Optional[float] = None  # EMA of eps; None when detection lost

    def reset(self):
        """Call on every detection loss so re-acquisition starts fresh."""
        self._eps_f = None

    def extract(self, landmarks) -> Optional[Detection]:
        """landmarks: primary person's landmark list (Tasks API: list of NormalizedLandmark,
        each with .x, .y in [0,1] and .visibility). Returns Detection or None."""
        if landmarks is None:
            self.reset()
            return None
        lm = landmarks

        # Visibility gate: ALL 4 torso joints must be confident.
        if any(lm[i].visibility < VIS_MIN for i in TORSO_LANDMARKS):
            self.reset()
            return None

        pts_px = np.array([[lm[i].x * IMG_W, lm[i].y * IMG_H] for i in TORSO_LANDMARKS])
        pts = _to_centered(pts_px)
        u, n = pts[:, 0], pts[:, 1]
        u_g, n_g = float(u.mean()), float(n.mean())

        mu20 = float(((u - u_g) ** 2).sum())
        mu02 = float(((n - n_g) ** 2).sum())
        eps = mu20 + mu02
        # Reject the RAW per-frame eps outside the plausible band BEFORE the EMA, so a transient
        # out-of-band spike can never blend the filtered value back inside the band (which would
        # let a bad frame command spurious forward motion / corrupt depth).
        if eps < 1e-3 or not (EPS_MIN <= eps <= EPS_MAX):
            self.reset()
            return None

        # Low-pass eps to tame torso-size chatter (slouch/stand).
        self._eps_f = eps if self._eps_f is None else EPS_ALPHA * eps + (1.0 - EPS_ALPHA) * self._eps_f
        eps_f = self._eps_f

        phi_z = float(np.sqrt(EPSILON_D_PERSON / eps_f))
        phi_x = phi_z * u_g / F_PIX      # >0 → torso RIGHT of center → yaw drone toward it
        phi_y = phi_z * n_g / F_PIX      # >0 → torso ABOVE center → move UP
        phi_psi = 0.0                    # in-plane tilt not controlled
        phi = np.array([phi_x, phi_y, phi_z, phi_psi])

        # ── Safety-relevant geometry, INDEPENDENT of phi_z ──
        # Shoulder span (px) for absolute range estimate.
        sh_l = pts_px[0]  # L shoulder
        sh_r = pts_px[1]  # R shoulder
        shoulder_span_px = float(np.hypot(*(sh_l - sh_r)))
        # Torso height (px): shoulder-midpoint to hip-midpoint vertical extent.
        sh_mid = (pts_px[0] + pts_px[1]) / 2.0
        hip_mid = (pts_px[2] + pts_px[3]) / 2.0
        torso_height_px = float(abs(sh_mid[1] - hip_mid[1])) + 1e-6
        aspect = shoulder_span_px / torso_height_px

        # Absolute range from pinhole: range = f * real_width / pixel_width.
        # De-skew for obliquity: in an accepted oblique pose the shoulder span foreshortens
        # (~cos), which would INFLATE range (the dangerous direction — floor engages too late).
        # Scale the span UP by the aspect deficit so range reads conservatively short (safe).
        skew = ASPECT_NOMINAL / max(aspect, ASPECT_MIN)
        span_corr = shoulder_span_px * max(1.0, skew)
        range_m = (F_PIX * REAL_SHOULDER_WIDTH_M / span_corr
                   if span_corr > 1e-3 else float("inf"))

        centroid_px = pts_px.mean(axis=0)

        # ── Pointing gesture (raw, per frame): arm extended sideways at shoulder height ──
        # An arm qualifies when the wrist is well BEYOND its shoulder horizontally (no gait
        # swing — arms hang low while walking) and roughly LEVEL with it. Both arms out in
        # opposite directions (T-pose) is ambiguous → 0. A resting/hanging arm always reads
        # 0 here, so it can never influence the command.
        dirs = [d for sh_i, wr_i in ARM_WRISTS
                if (d := arm_point_dir(lm, sh_i, wr_i, shoulder_span_px, torso_height_px))]
        point_dir = dirs[0] if dirs and all(d == dirs[0] for d in dirs) else 0

        return Detection(
            phi=phi,
            eps=eps_f,
            range_m=range_m,
            aspect=aspect,
            centroid_px=centroid_px,
            shoulder_span_px=shoulder_span_px,
            point_dir=point_dir,
        )
