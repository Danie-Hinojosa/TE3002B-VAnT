from djitellopy import Tello
import time


BATTERY_THRESHOLD = 10

# Tello rc parameters are relative velocities in [-100, 100], not cm/s or deg/s.
# Tune empirically: with FB_VEL=25 and YAW_RATE=36, one lap takes ~20 s.
FB_VEL = 25          # forward stick value
YAW_RATE = 36        # yaw stick value
UP_BIAS = 5          # small upward bias to counter altitude drift during rc
DURATION = 20        # seconds for one full 360 deg lap


if __name__ == '__main__':
    tl_drone = Tello()
    tl_drone.connect()

    battery = tl_drone.get_battery()
    print("Drone battery soc: {0}%".format(battery))

    if battery < BATTERY_THRESHOLD:
        print("Battery too low. Aborting.")
        tl_drone.end()
        raise SystemExit

    tl_drone.takeoff()
    time.sleep(2)

    tl_drone.move_up(50)

    print("Starting circular trajectory")
    tl_drone.send_rc_control(0, FB_VEL, UP_BIAS, YAW_RATE)
    time.sleep(DURATION)

    # Mandatory stop per PDF: allows the drone to stabilize
    tl_drone.send_rc_control(0, 0, 0, 0)
    time.sleep(2)

    try:
        tl_drone.land()
    except Exception:
        print("Drone already on the ground, skipping land.")
        tl_drone.is_flying = False  # stop end()/__del__ from retrying land

    tl_drone.end()
