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

    tl_drone.move_up(40)
    tl_drone.move_left(80)
    tl_drone.move_right(80)
    tl_drone.move_down(40)

    tl_drone.land()
    tl_drone.end()
