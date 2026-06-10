from djitellopy import Tello
import time


BATTERY_THRESHOLD = 10
SIDE = 100
CRUISE_HEIGHT = 50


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

    tl_drone.move_up(CRUISE_HEIGHT)

    # Square contour: forward, right, back, left — matches Figure 1 sides 1-4
    for _ in range(4):
        tl_drone.move_forward(SIDE)
        tl_drone.rotate_clockwise(90)

    tl_drone.move_down(CRUISE_HEIGHT)

    tl_drone.land()
    tl_drone.end()
