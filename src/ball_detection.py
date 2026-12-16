from math import pi
# Imports pi for comparing a contour with the shape of a circle.

import cv2
# Imports OpenCV for color conversion, contours, and drawing.

import numpy as np
# Imports NumPy for checking images and creating binary masks.

from src.ball import Ball
# Reuses the existing class for the detected objects.


HSV_RANGES = {
    # Stores the starting HSV ranges for saturated red, green, and blue objects.
    "red": (
        # Groups the two red ranges because hue wraps around at the ends of the scale.
        ((0, 100, 70), (10, 255, 255)),
        # Includes reds near the beginning of the OpenCV hue scale.
        ((170, 100, 70), (179, 255, 255)),
        # Includes reds near the end of the OpenCV hue scale.
    ),
    "green": (((40, 80, 60), (85, 255, 255)),),
    # Stores one range for green, with lower limits for saturation and brightness.
    "blue": (((95, 80, 60), (135, 255, 255)),),
    # Stores one range for blue, with lower limits for saturation and brightness.
}

MIN_CONTOUR_AREA = 80
# Sets the starting contour area in square pixels so tiny spots are ignored.

MIN_CIRCULARITY = 0.80
# Sets the starting shape threshold so contours must be reasonably round.


def create_color_mask(hsv_frame, color_ranges):
    # Creates one binary mask for all HSV ranges of a single color.

    mask = np.zeros(hsv_frame.shape[:2], dtype=np.uint8)
    # Starts with a black mask that has one value per image pixel.

    for lower_color, upper_color in color_ranges:
        # Reads each pair of inclusive HSV limits, including both red ranges when needed.

        range_mask = cv2.inRange(hsv_frame, lower_color, upper_color)
        # Marks pixels white when all three channel values fall inside the current range.

        mask = cv2.bitwise_or(mask, range_mask)
        # Keeps pixels selected by any range for this color.

    return mask
    # Returns the combined mask for contour detection.


def detect_balls(frame, min_area=MIN_CONTOUR_AREA, min_circularity=MIN_CIRCULARITY):
    # Finds colored round objects in a single 8-bit BGR image.

    perceived_balls = []
    # Starts a new list for this frame so detections do not accumulate.

    if not isinstance(frame, np.ndarray) or frame.size == 0:
        # Handles a missing, empty, or non-array image before calling OpenCV.

        return perceived_balls
        # Reports no detections for an unusable input.

    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        # Checks for three channels and the 8-bit format used by the HSV limits.

        return perceived_balls
        # Reports no detections for an unsupported image format.

    hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    # Separates hue, color saturation, and brightness so each can be filtered independently.

    for color, color_ranges in HSV_RANGES.items():
        # Processes each target color while keeping separate objects of that color.

        mask = create_color_mask(hsv_frame, color_ranges)
        # Selects pixels within the HSV limits for this color.

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Finds the outer boundary of each connected region and skips inner holes.

        for contour in contours:
            # Checks each candidate region on its own.

            area = cv2.contourArea(contour)
            # Measures the area inside the boundary in square pixels.

            if area < min_area:
                # Uses the area cutoff to filter small blobs and isolated noise.

                continue
                # Moves on to the next contour.

            perimeter = cv2.arcLength(contour, True)
            # Measures the length of the closed boundary in pixels.

            if perimeter == 0:
                # Guards against division by zero for a contour with no boundary length.

                continue
                # Skips the degenerate contour.

            circularity = 4 * pi * area / (perimeter ** 2)
            # Calculates a roundness score that is 1 for an ideal circle.

            if circularity < min_circularity:
                # Rejects contours whose area and perimeter differ too much from a circle.

                continue
                # Moves on without creating a Ball for this contour.

            (x, y), radius = cv2.minEnclosingCircle(contour)
            # Estimates the center and radius in pixels using the smallest enclosing circle.

            new_ball = Ball(color, radius, None, x, y)
            # Stores the measured image properties and leaves the unknown mass as None.

            perceived_balls.append(new_ball)
            # Adds this contour's Ball object to the current frame's list.

    return perceived_balls
    # Returns every accepted object found in the frame.


def draw_detections(frame, perceived_balls):
    # Draws a circle, center, and label for each detected ball.

    output = frame.copy()
    # Preserves the original image by drawing on a separate array.

    font = cv2.FONT_HERSHEY_SIMPLEX
    # Uses a font built into OpenCV for the detection labels.

    white = (255, 255, 255)
    # Uses white markers and text on the preview.

    for ball in perceived_balls:
        # Draws one set of markers for each object in the current frame.

        center = (round(ball.x), round(ball.y))
        # Rounds the measured center to integer pixels for drawing.

        radius = round(ball.radius)
        # Converts the measured radius to integer pixels for the circle outline.

        cv2.circle(output, center, radius, white, 2)
        # Draws the circle around the detected object.

        cv2.circle(output, center, 3, white, -1)
        # Fills a small dot to mark the estimated center.

        label = f"{ball.color} r={ball.radius:.1f} px"
        # Shows the color and the measured pixel radius to one decimal place.

        (text_width, text_height), _ = cv2.getTextSize(label, font, 0.5, 1)
        # Measures the label so it can be placed within the image where possible.

        right_limit = output.shape[1] - text_width - 1
        # Finds the rightmost starting column that can fit the label.

        label_x = max(0, min(center[0] - radius, right_limit))
        # Places the label near the left edge of the circle within the available width.

        label_y = max(text_height + 1, center[1] - radius - 5)
        # Places the label above the circle while keeping its text below the top edge.

        cv2.putText(output, label, (label_x, label_y), font, 0.5, white, 1)
        # Draws the per-ball label on the preview copy.

    count_label = f"Balls: {len(perceived_balls)}"
    # Counts every ball in the current list, including when the list is empty.

    cv2.putText(output, count_label, (10, 24), font, 0.7, white, 2)
    # Shows the current count in the top-left corner.

    return output
    # Returns the annotated image for display or saving.
