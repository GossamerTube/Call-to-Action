import argparse
# Imports the standard library parser for the camera index argument.

import cv2
# Imports OpenCV so the command can report its capture or display errors.

from src.ball_detection import detect_balls, draw_detections
# Imports the functions that detect balls and draw the preview.

from src.camera import show_live_camera
# Reuses the existing camera loop, key handling, and cleanup.


def annotate_frame(frame):
    # Turns one captured frame into the image shown by the live demo.

    perceived_balls = detect_balls(frame)
    # Gets the current frame's Ball objects before drawing any labels.

    return draw_detections(frame, perceived_balls)
    # Sends a separate annotated image back to the live camera preview.


if __name__ == "__main__":
    # Starts the demo only when this module is run from the terminal.

    parser = argparse.ArgumentParser(description="Detect colored balls in a live camera preview.")
    # Creates the command-line parser and help text for the demo.

    parser.add_argument("--index", type=int, default=0, help="Camera index (default: 0).")
    # Lets the user select a camera, with index 0 as the default.

    args = parser.parse_args()
    # Reads the requested index from the terminal arguments.

    try:
        # Lets the script report camera and display failures cleanly.

        show_live_camera(args.index, frame_processor=annotate_frame)
        # Starts the existing camera preview with ball detection on each frame.

    except (RuntimeError, cv2.error) as error:
        # Handles camera and OpenCV failures after the preview has cleaned up.

        raise SystemExit(str(error))
        # Prints the error and exits the demo with a failure status.
