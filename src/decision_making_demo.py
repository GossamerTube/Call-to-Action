import argparse
# Imports the terminal parser used by the existing camera demos.

from functools import partial
# Imports a tool for passing the same user request to each frame.

import cv2
# Imports OpenCV to draw the selection and report camera errors.

from src.ball_detection import detect_balls, draw_detections
# Reuses the existing detector and its markers for all balls.

from src.camera import show_live_camera
# Reuses the camera loop, keyboard handling, and cleanup.

from src.decision_making import SIZE_PREFERENCES, SUPPORTED_COLORS, evaluate_target_ball
# Imports the decision rules and the command choices accepted by the terminal.


def draw_text(output, text, position, color):
    # Draws outlined text so it remains visible on light and dark backgrounds.

    font = cv2.FONT_HERSHEY_SIMPLEX
    # Uses OpenCV's built-in font for the live preview.

    font_scale = 0.5
    # Starts with the standard text size for the preview.

    (text_width, _), _ = cv2.getTextSize(text, font, font_scale, 1)
    # Measures how much horizontal space the text needs.

    available_width = output.shape[1] - position[0] - 3
    # Leaves space for the outline at the right edge of the frame.

    if 0 < available_width < text_width:
        # Checks whether the text would be clipped on a narrow frame.

        font_scale = font_scale * available_width / text_width
        # Scales the text down to fit in the remaining space.

    cv2.putText(output, text, position, font, font_scale, (0, 0, 0), 3)
    # Adds a thicker dark outline behind the foreground text.

    cv2.putText(output, text, position, font, font_scale, color, 1)
    # Draws the requested text color over the outline.


def annotate_frame(frame, target_color, size_preference=None):
    # Detects and evaluates the balls visible in this frame, then draws the decision.

    perceived_balls = detect_balls(frame)
    # Gets a fresh list from the current image before using any decision rules.

    selected_ball, _, reason = evaluate_target_ball(perceived_balls, target_color, size_preference)
    # Gets the current decision and its explanation without saving a previous target.

    output = draw_detections(frame, perceived_balls)
    # Draws every ball on a preview copy and preserves the original frame.

    preference_label = "none"
    # Shows that no size preference was supplied when the request uses color alone.

    if size_preference is not None:
        # Checks whether the user asked for a particular size comparison.

        preference_label = size_preference.strip().lower()
        # Shows the normalized rule in the preview.

    request_label = f"Requested: {target_color.strip().lower()} | Size: {preference_label}"
    # Includes the requested color and size criterion even when there is no target.

    height, width = output.shape[:2]
    # Gets the preview dimensions for placing the labels.

    draw_text(output, request_label, (10, height - 31), (255, 255, 255))
    # Shows the active request near the bottom of the window.

    draw_text(output, reason, (10, height - 9), (255, 255, 255))
    # Shows why the current frame did or did not produce a target.

    if selected_ball is not None:
        # Adds a target marker only when the current frame has an unambiguous selection.

        center = (round(selected_ball.x), round(selected_ball.y))
        # Converts the selected center into integer drawing coordinates.

        radius = round(selected_ball.radius) + 4
        # Places a second ring just outside the original detection outline.

        yellow = (0, 255, 255)
        # Uses a different BGR color for the selected ball.

        cv2.circle(output, center, radius, (0, 0, 0), 5)
        # Gives the target ring a dark border for visibility.

        cv2.circle(output, center, radius, yellow, 3)
        # Draws the visible yellow target ring.

        (text_width, text_height), _ = cv2.getTextSize("TARGET", cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        # Measures the target label so it fits within the image where possible.

        label_x = max(0, min(center[0] - text_width // 2, width - text_width - 1))
        # Centers the text over the target and keeps its start within the image.

        label_y = min(center[1] + text_height + 3, height - 3)
        # Moves the text below the center dot while keeping its baseline on the image.

        draw_text(output, "TARGET", (label_x, label_y), yellow)
        # Labels the selected object with the same color as its highlight.

    return output
    # Returns the finished preview for this frame.


if __name__ == "__main__":
    # Starts the live demo only when the module is run from the terminal.

    parser = argparse.ArgumentParser(description="Select a colored ball in a live camera preview.")
    # Creates the terminal help and command parser.

    parser.add_argument("--color", type=str.lower, choices=SUPPORTED_COLORS, required=True)
    # Requires a supported target color before opening the camera.

    parser.add_argument("--size", type=str.lower, choices=SIZE_PREFERENCES)
    # Lets the user optionally choose the smallest or largest measured radius.

    parser.add_argument("--index", type=int, default=0, help="Camera index (default: 0).")
    # Uses camera index 0 unless the user selects another device.

    args = parser.parse_args()
    # Validates all terminal arguments before any camera operation.

    frame_processor = partial(annotate_frame, target_color=args.color, size_preference=args.size)
    # Gives the preview loop a one-argument function with the request already filled in.

    try:
        # Reports camera or display errors from the shared preview.

        show_live_camera(args.index, frame_processor=frame_processor)
        # Opens the selected camera and processes its frames until the user quits.

    except (RuntimeError, cv2.error) as error:
        # Catches camera and OpenCV failures after the shared loop has handled cleanup.

        raise SystemExit(str(error))
        # Exits with the error message instead of a traceback.
