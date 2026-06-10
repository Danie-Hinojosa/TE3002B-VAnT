"""Configuration for the Tello person-following IBVS project.

Controller stack: follow_person.py (flight) + person_test.py (props-off ground test) +
calibrate_person.py (per-subject calibration). The SAFETY section is mandatory: the
drone points at and approaches a human. See SAFETY.md.
"""
import numpy as np

# ───────────────────────── Camera (Tello default stream) ─────────────────────────
IMG_W = 960
IMG_H = 720
F_PIX = 920.0  # approximate focal length in pixels; calibrate per drone if needed

# Tello rc command clamp (cm/s and deg/s, -100..100). Keep low while tuning.
CMD_MAX = 30

MIN_BATTERY_PCT = 30

# ════════════════════════ PERSON FOLLOWING (MediaPipe Pose) ══════════════════════
# Desired IBVS feature vector (PDF 6 virtual-camera scheme): centered, normalized depth,
# zero yaw-feature. phi = [phi_x, phi_y, phi_z, phi_psi].
PHI_D = np.array([0.0, 0.0, 1.0, 0.0])
#   phi_x  → YAW   (keep torso centroid horizontally centered on a walking person)
#   phi_y  → UD    (keep torso centroid at constant image height)
#   phi_z  → FB    (apparent torso size → distance; phi_z>1 = too far)
#   phi_psi = 0    (in-plane torso tilt is gait noise — NOT controlled)

# Torso landmark indices (MediaPipe Pose): L/R shoulder, L/R hip.
TORSO_LANDMARKS = (11, 12, 23, 24)

# MediaPipe Pose params.
MP_MODEL_COMPLEXITY = 1   # 0=fast/noisy, 1=balanced, 2=accurate/slow
MP_MIN_DET_CONF = 0.5
MP_MIN_TRK_CONF = 0.5
VIS_MIN = 0.5             # all 4 torso landmarks must exceed this visibility, else no-detection

# Depth feature: phi_z = sqrt(EPSILON_D_PERSON / eps_filtered), eps = mu20+mu02 over torso set.
# Anchored 2026-06-03 (flight subject): eps=61380 measured at a true 2.0 m frontal pose.
# Target follow distance 1.5 m → EPSILON_D_PERSON = 61380*(2.0/1.5)^2 ≈ 109120 (phi_z=1 at ~1.5 m).
# To follow closer/farther, scale by (2.0/D_follow)^2 or re-run calibrate_person.py at D_follow.
EPSILON_D_PERSON = 109120.0
EPS_ALPHA = 0.5           # EMA factor on eps (depth) low-pass: higher = snappier, lower = smoother

# Person PD gains [x→yaw, y→ud, z→fb, psi(unused)].
# Tuned 2026-06-03 from flight log: yaw/ud doubled (phi_x~0.12 & phi_y~0.27 stayed uncentered
# with the old gains); KD scaled to keep the same damping ratio (~0.18).
KP_PERSON = np.array([45.0, 45.0, 28.0, 0.0])
KD_PERSON = np.array([8.0, 8.0, 5.0, 0.0])

CTRL_HZ_PERSON = 20       # MediaPipe CPU inference ~30-50 ms/frame caps the loop

# ───────────────────────── Pointing-gesture lateral control ──────────────────────
# Extend an arm sideways at shoulder height → the drone strafes (lr) in the pointed
# direction. Yaw keeps centering the person, so the net motion is an ORBIT around them
# while still following. Drop the arm → strafe stops. Walking arm-swing does not trigger
# (arms hang low + the gesture must be HELD for POINT_CONFIRM_FRAMES).
POINT_ENABLE = True
POINT_LR = 18              # cm/s lateral speed while pointing (modest: orbit, not dart)
POINT_EXTEND_FRAC = 0.6    # wrist beyond shoulder by ≥ this × shoulder span → arm is OUT
POINT_LEVEL_FRAC = 0.45    # |wrist - shoulder| vertical ≤ this × torso height → arm is LEVEL
                           # (0.45: tolerant of a slightly drooped arm + camera looking up)
POINT_VIS_MIN = 0.3        # wrist visibility for the gesture. SEPARATE from VIS_MIN: the lite
                           # model reads wrists much less confidently than the torso; 0.5
                           # silently discarded most real pointing gestures in flight.
POINT_CONFIRM_FRAMES = 8   # consecutive frames (~0.4 s @ 20 Hz) before the gesture engages
ARM_WRISTS = ((11, 15), (12, 16))  # (shoulder, wrist) landmark pairs: left arm, right arm

# ──────────────────────────── MANDATORY SAFETY (person) ──────────────────────────
# The drone APPROACHES a human. These interlocks are independent of the PD output.
# Do not relax without re-running the ground test. See SAFETY.md.

# Absolute range estimate (independent of phi_z) from shoulder span:
#   range_m ≈ F_PIX * REAL_SHOULDER_WIDTH_M / shoulder_span_px
REAL_SHOULDER_WIDTH_M = 0.327  # empirical range scale (flight subject): tuned 2026-06-03 so range
                               # reads ~2.0 m at a true 2.0 m FRONTAL pose (span ~150.5 px @ 2.0 m).
                               # Oblique poses foreshorten the span and would over-read range;
                               # pose_features de-skews using ASPECT_NOMINAL to keep it conservative.

# Hard physical floor: inside D_MIN the drone may NEVER command forward.
D_MIN = 1.0                    # meters — hard floor below the 1.5 m follow distance (0.5 m margin).
                               # Lowered from 1.5 on 2026-06-03 to allow a 1.5 m follow (user choice).
D_TAPER = 0.5                  # meters above D_MIN over which forward speed tapers to 0 → forward
                               # is throttled across the 1.0–1.5 m danger zone, full only beyond 1.5 m.

# Asymmetric forward speed: gentle toward person, full speed to retreat.
FB_FWD_MAX = 22                # cm/s max forward (raised from 15 — too slow to close distance;
                               # still tapers to 0 across the 1.0-1.5 m danger zone). reverse uses
                               # full CMD_MAX so the drone can always back off faster than it advances.

# Depth-feature guards.
E_Z_DEADBAND = 0.06            # |phi_z - 1| below this → v_fb = 0 (no twitchy approach)
E_Z_CAP = 0.8                  # clamp |phi_z - 1| before PD (raised from 0.5 so a large distance
                               # error drives a stronger approach; FB_FWD_MAX still caps the speed)
EPS_MIN = 8000.0               # plausible torso spread band; outside → frame rejected (hover)
EPS_MAX = 600000.0

# Turned-sideways / aspect gate: reject frames where shoulder span collapses.
#   aspect = shoulder_span_px / torso_height_px. calibrate_person.py prints the nominal value.
ASPECT_MIN = 0.50              # below → person turned/oblique (range inflates) → reject (hover).
                               # Lowered from 0.60 on 2026-06-03: in-MOTION aspect runs ~0.62 (std
                               # 0.04) so 0.60 gated ~18% of frames → stutter. 0.50 still rejects a
                               # true side-on turn (~0.2-0.3); the de-skew handles the 0.50-0.70 band.
ASPECT_NOMINAL = 0.70          # frontal aspect at range calibration (flight subject). Used to de-skew
                               # the range estimate in accepted oblique poses (span up → range short = safe).

# Detection-loss handling.
BRAKE_TIME_S = 0.3             # active reverse-bias to arrest forward momentum on loss
BRAKE_FB = -12                 # cm/s reverse during brake
# When the PERSON is lost (fresh video, no detection — e.g. they walked out the side of the
# frame): brake → brief hover → ACTIVE SEARCH (yaw toward the last-seen side) → abort if not
# re-acquired. Search is yaw-only (no translation), so the drone never approaches while blind-ish.
SEARCH_DELAY_S = 0.6           # lost < this → just hover (ignore brief blips, don't yaw yet)
SEARCH_YAW = 25                # deg/s yaw rate while searching toward the side the person exited
SEARCH_TIMEOUT_S = 4.0         # total person-lost time (brake+hover+search) before retreat-and-land
STALE_GRACE_S = 4.0            # FROZEN-stream grace: drone hovers still (NO search — blind), rides
                               # out a WiFi stall this long, resumes if video returns, else aborts.
CONFIRM_FRAMES = 3             # consecutive valid detections before "seen" resets the lost timer
                               # (a flickering target must not indefinitely postpone the abort)
FRAME_STALE_S = 0.3            # frame older than this (frozen H.264 stream) → treat as no-detection

# Video stream robustness. The Tello streams H.264 over 2.4 GHz WiFi; congestion causes stalls.
VIDEO_BITRATE_MBPS = 2         # 1-5, or 0 for AUTO. Lower = less WiFi data = fewer freezes
                               # (720p kept so F_PIX/calibration are unchanged; only bitrate drops).

# Loop-rate / latency guard.
DT_MAX = 0.15                  # s — above this the loop stalled: zero de and v_fb that frame
MIN_LOOP_HZ = 8.0              # sustained below this → retreat-and-land

# Watchdog: Tello keeps executing the LAST rc command if the main loop hangs.
WATCHDOG_S = 0.5               # heartbeat staleness → independent thread sends (0,0,0,0) + land

# Target-swap / re-acquisition guard.
JUMP_THRESH_PX = 250           # single-frame centroid jump → reject + reset PD derivative

# Altitude clamp (from tello.get_height(), cm).
H_MIN_CM = 40
H_MAX_CM = 220

# Post-takeoff climb. Tello's takeoff() settles at ~0.7 m — too low to frame the torso AND
# arms of a standing adult → instant "person lost" → search/abort. Climb to working altitude
# (height-checked) BEFORE engaging the follower. The timeout bounds the climb if the height
# sensor reads 0/garbage: 3.5 s × 35 cm/s = ~1.2 m above takeoff, still under H_MAX_CM.
TAKEOFF_ALT_CM = 150           # climb target right after takeoff
CLIMB_UD = 35                  # cm/s ascent rate during the climb phase
CLIMB_TIMEOUT_S = 3.5          # hard time bound on the climb (sensor-failure backstop)

# Session limit.
MAX_FLIGHT_TIME_S = 120        # retreat-and-land after this many seconds airborne

# Acknowledge you have read SAFETY.md and done the props-off ground test.
# follow_person.py refuses to take off until this is True.
SAFETY_CHECKLIST_ACK = True
