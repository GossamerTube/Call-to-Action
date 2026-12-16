import argparse
# Imports the standard library tool for reading the camera index from the terminal.

import cv2
# Imports OpenCV for capturing and displaying frames.


class Camera:
    # Keeps one OpenCV capture device available for reading and releasing.

    def __init__(self, camera_index=0):
        # Uses the default camera unless the caller provides a different index.

        self.capture = cv2.VideoCapture(camera_index)
        # Asks OpenCV to open the camera with the selected index.

        if not self.is_open():
            # Checks whether OpenCV was able to open the camera.

            self.close()
            # Releases the capture object before reporting the failure.

            raise RuntimeError(f"Could not open camera index {camera_index}.")
            # Reports which camera index failed so the caller can try another one.

    def is_open(self):
        # Provides the current status of the capture device.

        return self.capture.isOpened()
        # Asks OpenCV whether the device is open.

    def read_frame(self):
        # Reads one frame for the caller to display or process.

        success, frame = self.capture.read()
        # Unpacks the read status and image returned by OpenCV.

        if not success or frame is None or frame.size == 0:
            # Rejects reads that failed or returned a missing or empty image.

            return None
            # Signals that the caller did not receive a usable frame.

        return frame
        # Returns the original image as a NumPy array.

    def close(self):
        # Gives the caller a way to release the capture device.

        self.capture.release()
        # Lets the operating system make the camera available again.


def get_frame_info(frame):
    # Reads dimensions and channel count from a valid image array.

    height, width = frame.shape[:2]
    # Takes the first two dimensions of the array, which count rows and columns.

    channels = 1
    # Uses one channel for a grayscale image with no separate channel axis.

    if frame.ndim == 3:
        # Checks whether the image has a third dimension for channels.

        channels = frame.shape[2]
        # Reads the actual channel count from the third dimension.

    return width, height, channels
    # Returns the image width and height in pixels, followed by the channel count.


def show_live_camera(camera_index=0, frame_processor=None):
    # Runs the live preview with an optional function that prepares each frame for display.

    camera = Camera(camera_index)
    # Opens the camera before starting the display loop.

    try:
        # Protects camera and window cleanup during the preview.

        while True:
            # Keeps reading frames until the user quits or the camera fails.

            frame = camera.read_frame()
            # Gets one image from the camera.

            if frame is None:
                # Stops the loop immediately if no usable image arrives.

                raise RuntimeError(f"Could not read a frame from camera index {camera_index}.")
                # Reports the read failure using the selected camera index.

            if frame_processor is not None:
                # Checks whether the caller supplied a function to process the captured frame.

                frame = frame_processor(frame)
                # Uses the image returned by that function for the preview.

            cv2.imshow("Live Camera", frame)
            # Displays the frame in the live preview window.

            key = cv2.waitKey(1)
            # Lets OpenCV update the window and checks for a key press.

            if key == ord("q") or key == ord("Q"):
                # Compares the code from OpenCV with the codes for lowercase and uppercase Q.

                break
                # Leaves the preview loop so the resources can be released.

    finally:
        # Runs when the loop ends, including when an error interrupts it.

        camera.close()
        # Releases the webcam so another program can use it.

        cv2.destroyAllWindows()
        # Closes the OpenCV preview window.


if __name__ == "__main__":
    # Starts the preview only when the camera module is run as a script.

    parser = argparse.ArgumentParser(description="Show a live OpenCV camera preview.")
    # Creates the terminal help and argument parser.

    parser.add_argument("--index", type=int, default=0, help="Camera index (default: 0).")
    # Accepts an optional integer camera index from the terminal.

    args = parser.parse_args()
    # Reads the camera index from the command line.

    try:
        # Handles camera and OpenCV errors at the terminal entry point.

        show_live_camera(args.index)
        # Runs the live preview using the requested camera index.

    except (RuntimeError, cv2.error) as error:
        # Catches camera failures and errors reported by OpenCV.

        raise SystemExit(str(error))
        # Prints the error message and exits with a failure status.
