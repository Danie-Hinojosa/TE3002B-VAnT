from djitellopy import Tello
import time


BATTERY_THRESHOLD = 10


if __name__ == '__main__':
    tl_drone = Tello()
    tl_drone.connect()

    battery = tl_drone.get_battery()
    print("Drone battery soc: {0}%".format(battery))

    if battery < BATTERY_THRESHOLD:
        print("Battery too low ({0}% < {1}%). Aborting take-off.".format(
            battery, BATTERY_THRESHOLD))
    else:
        tl_drone.takeoff()
        time.sleep(5)
        tl_drone.land()

    tl_drone.end()
