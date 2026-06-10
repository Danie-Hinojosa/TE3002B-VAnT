"""Per-frame control + safety law for person following.

compute_command(det, phi_prev, dt) → ((v_lr, v_fb, v_ud, v_yaw), reason)

Shared by person_test.py (props off, no fly) and follow_person.py (real flight) so the
ground test exercises the EXACT command logic used in the air.

This function owns the PER-FRAME interlocks:
  - eps sanity band            → reject frame (hover)
  - sideways / aspect gate     → reject frame (hover, no forward)
  - |e_z| cap + standoff dead-band on the depth (fb) channel
  - PD law u = KP*e + KD*de, derivative zeroed across stalls (dt>DT_MAX) and first frame
  - channel mapping: phi_x→YAW, phi_y→UD, phi_z→FB
  - lr normally 0 (yaw does horizontal work); a HELD pointing gesture engages a lateral
    strafe (POINT_LR) toward the pointed side → drone orbits the person (outside D_MIN only)
  - HARD D_MIN range floor (forward forbidden inside it) + asymmetric range-scaled forward limit

Loop-level interlocks (detection-loss brake/timeout, watchdog, battery, altitude clamp,
max flight time, target-swap centroid jump) live in follow_person.py.
"""
import numpy as np

from config import (
    ASPECT_MIN,
    CMD_MAX,
    D_MIN,
    D_TAPER,
    DT_MAX,
    E_Z_CAP,
    E_Z_DEADBAND,
    EPS_MAX,
    EPS_MIN,
    FB_FWD_MAX,
    KD_PERSON,
    KP_PERSON,
    PHI_D,
    POINT_CONFIRM_FRAMES,
    POINT_ENABLE,
    POINT_LR,
)

# ── Pointing-gesture debounce state (one controller per process) ──
# The raw per-frame gesture must be HELD for POINT_CONFIRM_FRAMES consecutive frames in the
# SAME direction before it engages; releasing the arm (raw 0) disengages immediately.
_pt = {"dir": 0, "count": 0}


def _update_pointing(raw_dir: int) -> int:
    if raw_dir != 0 and raw_dir == _pt["dir"]:
        _pt["count"] += 1
    else:
        _pt["dir"] = raw_dir
        _pt["count"] = 1 if raw_dir != 0 else 0
    return _pt["dir"] if _pt["count"] >= POINT_CONFIRM_FRAMES else 0


def _limit_forward(v_fb_raw: float, range_m: float):
    """Asymmetric, range-scaled forward limiter. Returns (v_fb, floored_flag)."""
    if v_fb_raw <= 0:
        return v_fb_raw, False           # reverse always allowed (clamped to -CMD_MAX later)
    if range_m <= D_MIN:
        return 0.0, True                 # HARD floor: never command forward inside D_MIN
    scale = float(np.clip((range_m - D_MIN) / D_TAPER, 0.0, 1.0))
    fwd_cap = FB_FWD_MAX * scale         # 0 at D_MIN → FB_FWD_MAX at D_MIN + D_TAPER
    return min(v_fb_raw, fwd_cap), (v_fb_raw > fwd_cap)


def compute_command(det, phi_prev, dt):
    if det is None:
        _pt["dir"], _pt["count"] = 0, 0   # detection lost → gesture must re-confirm
        return (0, 0, 0, 0), "no-detection"

    # Frame-validity gates (independent of the PD output).
    if not (EPS_MIN <= det.eps <= EPS_MAX):
        return (0, 0, 0, 0), "gate:eps-band"
    if det.aspect < ASPECT_MIN:
        return (0, 0, 0, 0), "gate:sideways"

    phi = det.phi
    e = (phi - PHI_D).astype(float)
    e[2] = float(np.clip(e[2], -E_Z_CAP, E_Z_CAP))   # cap depth error: one bad frame can't saturate

    if phi_prev is None or dt > DT_MAX:
        de = np.zeros(4)                              # don't differentiate across a stall / first frame
    else:
        de = (phi - phi_prev) / dt

    u = KP_PERSON * e + KD_PERSON * de

    # Channel mapping. phi_x→yaw (horizontal), phi_y→ud, phi_z→fb. lr stays 0.
    v_yaw = float(u[0])
    v_ud = float(u[1])
    v_fb_raw = 0.0 if abs(e[2]) < E_Z_DEADBAND else float(u[2])   # standoff dead-band

    v_fb, floored = _limit_forward(v_fb_raw, det.range_m)

    # Pointing gesture → lateral strafe (yaw keeps centering, so the drone ORBITS the person
    # toward the pointed side). Only outside the D_MIN floor: never strafe at close quarters.
    point = _update_pointing(getattr(det, "point_dir", 0)) if POINT_ENABLE else 0
    v_lr = int(POINT_LR * point) if point != 0 and det.range_m > D_MIN else 0

    v_yaw = int(np.clip(v_yaw, -CMD_MAX, CMD_MAX))
    v_ud = int(np.clip(v_ud, -CMD_MAX, CMD_MAX))
    v_fb = int(np.clip(v_fb, -CMD_MAX, FB_FWD_MAX))   # forward already range-limited; reverse to -CMD_MAX

    reason = "floor:D_MIN" if floored and det.range_m <= D_MIN else ("ok" if not floored else "ok:fwd-taper")
    if v_lr != 0:
        reason += "+pt:R" if v_lr > 0 else "+pt:L"
    return (v_lr, v_fb, v_ud, v_yaw), reason
