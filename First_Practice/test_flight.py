from djitellopy import Tello
import time


if __name__ == '__main__':
    tl_drone = Tello()
    tl_drone.connect()

    # Set the QUAV to takeoff
    tl_drone.takeoff()

    # Add a delay to remain in hover
    time.sleep(5)

    # Set the QUAV to land
    tl_drone.land()

    # Close resources
    tl_drone.end()
