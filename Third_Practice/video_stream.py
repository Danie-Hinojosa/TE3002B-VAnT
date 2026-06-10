from djitellopy import Tello
import cv2
import time


MAX_FRAMES = 300
TARGET_WIDTH = 480   # downscaled from native 960 -> less lag


if __name__ == '__main__':
    tl_drone = Tello()
    tl_drone.connect()
    print("Drone battery soc: {0}%".format(tl_drone.get_battery()))

    tl_drone.streamon()
    frame_read = tl_drone.get_frame_read()

    # Wait for the first valid frame (up to 5 s)
    start = time.time()
    while frame_read.frame is None and time.time() - start < 5:
        time.sleep(0.05)

    if frame_read.frame is None:
        print("No video frames received. Check Wi-Fi to the drone.")
    else:
        print("First frame received. Press 'q' on the video window to quit.")

    try:
        shown = 0
        while shown < MAX_FRAMES:
            frame = frame_read.frame
            if frame is None:
                if cv2.waitKey(10) & 0xFF == ord('q'):
                    break
                continue
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            h, w = frame.shape[:2]
            if w != TARGET_WIDTH:
                frame = cv2.resize(frame, (TARGET_WIDTH,
                                           int(h * TARGET_WIDTH / w)))
            cv2.imshow("Drone", frame)
            shown += 1
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        print("Displayed {0} frames".format(shown))
    except KeyboardInterrupt:
        print("Interrupted by user")
    finally:
        cv2.destroyAllWindows()
        tl_drone.streamoff()
        tl_drone.end()
