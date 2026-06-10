# Safety — Person Following

This controller points a drone at a person and **approaches** them. An adversarial safety
review gave **conditional approval**: the IBVS design is sound, but a static-marker hover
controller is *not* automatically safe when the target is a human. Read this before flying.

## The killer risk

`phi_z` (distance) comes from the **apparent size** of the torso landmarks. When the person
**turns sideways**, the shoulder span collapses 2–3×, `eps` drops, and `phi_z` reads
"too far" → the drone would accelerate **into** the person. The code defends against this
with several independent interlocks; do not disable them.

## Layered interlocks (in code)

| Interlock | Where | What it does |
|---|---|---|
| Hard `D_MIN` floor | `control_person._limit_forward` | Inside `D_MIN` (1.0 m; follow distance is 1.5 m) the drone may **never** command forward. Range is estimated from shoulder span, independent of `phi_z`. |
| Asymmetric forward limit | same | Forward capped at `FB_FWD_MAX` (15 cm/s), tapered to 0 at `D_MIN`; reverse keeps full `CMD_MAX` so it always retreats faster than it advances. |
| Sideways / aspect gate | `compute_command` | If shoulder/torso aspect < `ASPECT_MIN`, the frame is rejected (hover, no forward) — defeats the turn-sideways runaway. |
| `eps` sanity band + `|e_z|` cap + dead-band | `pose_features` (raw, pre-EMA) + `compute_command` | Implausible raw torso sizes rejected BEFORE the depth low-pass (a spike can't blend back in-band); one bad frame can't saturate `fb`; no twitchy approach near target. |
| Detection-loss brake → hover → retreat-land | `follow_person` | On loss, briefly reverses to arrest momentum, hovers, then backs away and lands after `LOST_TIMEOUT_PERSON_S` (1.5 s). PD state reset. Flicker-robust: a target seen only intermittently does NOT postpone the timeout (`CONFIRM_FRAMES`). |
| Stale-video guard | `FrameGrabber` + loop | Frame unchanged for > `FRAME_STALE_S` (0.3 s, frozen H.264) → treated as no-detection so the loss machine neutralizes instead of servoing on a frozen pose. |
| Target-swap reject | `follow_person` | Large centroid jump (another person crosses) → reject frame + reset PD derivative. |
| Pointing-gesture guards | `pose_features` + `compute_command` | Lateral strafe (orbit) engages only after the arm is HELD level+extended for `POINT_CONFIRM_FRAMES` (~0.4 s — gait swing can't trigger it), is BLOCKED inside `D_MIN`, stops the instant the arm drops or detection is lost, and T-pose (both arms) is ambiguous → no strafe. |
| Single command-channel lock | `cmd_lock` | Every Tello command (takeoff/rc/land/emergency/streamoff) is serialized — no two threads interleave on the UDP response queue. |
| Independent watchdog | `follow_person.watchdog` | Armed ONLY during the main loop (never during the blocking takeoff or teardown). On a loop hang: neutralize (rc 0) → land (>2 s) → emergency motor-cut (>3.5 s). Disarmed + joined first thing in the finally. |
| Dead-man | `pynput` listener (REQUIRED) | `e` cuts motors **immediately** (not via the loop), `l` lands — regardless of window focus. `q`/`l` in the focused window and Ctrl+C also land. If pynput is unavailable the program **refuses to take off**. |
| Fail-safe altitude clamp | `follow_person` | Unknown/zero `get_height()` (common right after takeoff) forbids DESCENT; climb blocked only on a confirmed high reading. |
| Per-loop battery / max flight time / loop-Hz floor | `follow_person` | Auto retreat-and-land on any breach. |

## Operational checklist (before each session)

1. **Recalibrate per person**: run `calibrate_person.py`; paste `EPSILON_D_PERSON`. `D_MIN`
   protects any body size (incl. children) regardless of calibration — never lower it casually.
2. **Cleared space**: one person in frame, no posters / screens / mirrors / photos of people
   in the camera FOV (MediaPipe locks onto flat images of people too; `D_MIN` stops a crash
   into the wall but avoid it). Padded volume, spotter present, adequate ceiling.
3. **Props-OFF ground test** with `person_test.py`. Verify on the HUD:
   - step RIGHT → `yaw` POSITIVE; crouch → `ud` NEGATIVE; step BACK → `fb` POSITIVE.
     If any is reversed, negate the matching index of `KP_PERSON`/`KD_PERSON` in `config.py`.
   - turn SIDEWAYS → `GATE: sideways`, command → 0.
   - walk close → `floor:D_MIN`, `fb` never positive inside ~1.0 m (drone holds at ~1.5 m).
   - hold an arm OUT level → after ~0.4 s `+pt:R`/`+pt:L` appears and `lr` goes nonzero in
     the pointed direction; drop the arm → `lr` back to 0. Walk normally → no `+pt` ever.
   - confirm loop ≥ ~15 Hz.
4. **Lateral clearance**: the orbit strafes the drone sideways, where it has no camera.
   Keep ≥ 2 m of clear space on BOTH sides of the drone's orbit path before using gestures.
4. Battery > 50 % recommended (results/behavior degrade as it sags).
5. Set `SAFETY_CHECKLIST_ACK = True` in `config.py` only after the above pass.

## Abort

- `e` — emergency stop (motors off; drone **drops** — only for an imminent strike to a person).
- `l` / `q` / Ctrl+C — controlled land.
- Physical: be ready to cut power. The OpenCV `q` is a convenience, not the safety stop.
