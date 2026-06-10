from djitellopy import Tello
import time


BATTERY_THRESHOLD = 10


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

    # djitellopy: send_rc_control(lr, fb, ud, yaw) — each in [-100, 100]
    # maps to PDF's rc(a=roll, b=pitch, c=throttle, d=yaw)
    print("Initiating movement")
    tl_drone.send_rc_control(30, 0, 0, 0)
    time.sleep(4)
    tl_drone.send_rc_control(0, 30, 0, 0)
    time.sleep(4)
    tl_drone.send_rc_control(0, 30, 0, 30)
    time.sleep(4)
    tl_drone.send_rc_control(0, 0, 0, 0)
    time.sleep(1)

    tl_drone.land()
    tl_drone.end()
