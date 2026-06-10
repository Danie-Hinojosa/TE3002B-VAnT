from djitellopy import Tello


if __name__ == '__main__':
    tl_drone = Tello()
    tl_drone.connect()

    # Get the SDK version of the QUAV
    print("Drone sdk version:", tl_drone.query_sdk_version())

    tl_drone.end()
