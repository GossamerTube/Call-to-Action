import importlib
# Imports the tools for checking the demo's module import behavior.

import runpy
# Imports run_path to exercise the demo as a script without launching another process.

import unittest
# Imports Python's standard unit testing tools.

from unittest.mock import DEFAULT, patch
# Imports the tools for replacing camera, keyboard, and window calls with mocks.

import cv2
# Imports OpenCV to draw synthetic balls and run the real image processing.

import numpy as np
# Imports NumPy to build test images without a webcam.

from src.ball import Ball
# Imports the model used for the detected objects.

from src.ball_detection import detect_balls, draw_detections
# Imports the camera-independent functions under test.


RED = (0, 0, 255)
# Defines a bright red pixel in OpenCV's BGR channel order.

GREEN = (0, 255, 0)
# Defines a bright green pixel in BGR order.

BLUE = (255, 0, 0)
# Defines a bright blue pixel in BGR order.


class TestBallDetection(unittest.TestCase):
    # Tests the detector and visualization with images created in memory.

    def setUp(self):
        # Starts each test with an independent, black BGR image.

        self.frame = np.zeros((180, 240, 3), dtype=np.uint8)
        # Creates a canvas large enough to hold several separated circles.

    def test_no_balls(self):
        # Checks that the black background produces no detections.

        self.assertEqual(detect_balls(self.frame), [])
        # Expects an empty list for the current frame.

    def test_one_red_ball(self):
        # Checks detection of a single red object.

        cv2.circle(self.frame, (55, 60), 20, RED, -1)
        # Draws a filled red circle at a known position.

        perceived_balls = detect_balls(self.frame)
        # Detects balls in the synthetic image.

        self.assertEqual(len(perceived_balls), 1)
        # Checks that exactly one object was detected.

        self.assertEqual(perceived_balls[0].color, "red")
        # Checks the detected color name.

    def test_one_green_ball(self):
        # Checks detection of a single green object.

        cv2.circle(self.frame, (55, 60), 20, GREEN, -1)
        # Draws a filled green circle at a known position.

        perceived_balls = detect_balls(self.frame)
        # Detects balls in the synthetic image.

        self.assertEqual(len(perceived_balls), 1)
        # Checks that exactly one object was detected.

        self.assertEqual(perceived_balls[0].color, "green")
        # Checks the detected color name.

    def test_one_blue_ball(self):
        # Checks detection of a single blue object.

        cv2.circle(self.frame, (55, 60), 20, BLUE, -1)
        # Draws a filled blue circle at a known position.

        perceived_balls = detect_balls(self.frame)
        # Detects balls in the synthetic image.

        self.assertEqual(len(perceived_balls), 1)
        # Checks that exactly one object was detected.

        self.assertEqual(perceived_balls[0].color, "blue")
        # Checks the detected color name.

    def test_three_different_colors(self):
        # Checks that all three target colors can be detected from the same frame.

        cv2.circle(self.frame, (40, 60), 16, RED, -1)
        # Adds a red circle on the left.

        cv2.circle(self.frame, (110, 75), 20, GREEN, -1)
        # Adds a green circle in the middle.

        cv2.circle(self.frame, (190, 100), 24, BLUE, -1)
        # Adds a blue circle on the right.

        colors = []
        # Prepares a list for the detected color names.

        for ball in detect_balls(self.frame):
            # Visits every object returned by the detector.

            colors.append(ball.color)
            # Adds the object's color name to the list.

        self.assertCountEqual(colors, ["red", "green", "blue"])
        # Checks that the expected colors each appear once, regardless of detection order.

    def test_two_separate_balls_of_the_same_color(self):
        # Checks that one color mask can produce two individual objects.

        cv2.circle(self.frame, (45, 70), 16, RED, -1)
        # Draws the first red ball.

        cv2.circle(self.frame, (165, 70), 16, RED, -1)
        # Draws the second red ball with a gap between the circles.

        centers = []
        # Collects the distinct horizontal centers found in the red mask.

        for ball in detect_balls(self.frame):
            # Visits both candidates without assuming the contour order.

            self.assertEqual(ball.color, "red")
            # Checks that both objects kept the same color.

            centers.append(round(ball.x))
            # Records the horizontal pixel coordinate of this detection.

        self.assertCountEqual(centers, [45, 165])
        # Verifies that each red ball was detected at its own position.

    def test_same_color_balls_keep_different_radii(self):
        # Checks that the detector measures each contour independently.

        cv2.circle(self.frame, (45, 70), 12, GREEN, -1)
        # Draws a smaller green ball.

        cv2.circle(self.frame, (165, 70), 30, GREEN, -1)
        # Draws a larger green ball with the same color.

        radii = []
        # Prepares to collect the measured radius of each ball.

        for ball in detect_balls(self.frame):
            # Reads the objects in whatever order OpenCV finds the contours.

            radii.append(ball.radius)
            # Keeps the radius from this individual detection.

        radii.sort()
        # Places the measurements in ascending order for the comparison.

        self.assertEqual(len(radii), 2)
        # Checks that the circles produced two measurements.

        self.assertAlmostEqual(radii[0], 12, delta=1)
        # Checks the smaller radius within one pixel.

        self.assertAlmostEqual(radii[1], 30, delta=1)
        # Checks the larger radius within one pixel.

    def test_small_colored_noise_is_filtered(self):
        # Checks that small colored spots are ignored even when one valid ball is present.

        cv2.circle(self.frame, (100, 100), 20, RED, -1)
        # Draws a valid ball above the default area threshold.

        cv2.circle(self.frame, (15, 15), 3, RED, -1)
        # Adds a small spot of the same color below the area threshold.

        self.frame[5, 5] = BLUE
        # Adds an isolated blue pixel.

        perceived_balls = detect_balls(self.frame)
        # Runs the same mask and contour filters used by the demo.

        self.assertEqual(len(perceived_balls), 1)
        # Checks that the two small spots were filtered out.

        self.assertAlmostEqual(perceived_balls[0].x, 100, delta=1)
        # Confirms that the remaining object is the valid ball.

    def test_center_coordinates_are_in_pixels(self):
        # Checks that x and y match the drawn center in image coordinates.

        cv2.circle(self.frame, (63, 117), 23, BLUE, -1)
        # Uses different x and y values to catch swapped coordinates.

        perceived_balls = detect_balls(self.frame)
        # Measures the known blue circle.

        self.assertAlmostEqual(perceived_balls[0].x, 63, delta=1)
        # Checks the horizontal center within one pixel.

        self.assertAlmostEqual(perceived_balls[0].y, 117, delta=1)
        # Checks the vertical center within one pixel.

    def test_radius_is_in_pixels(self):
        # Checks that the enclosure reports the radius rather than the diameter.

        cv2.circle(self.frame, (85, 100), 27, RED, -1)
        # Draws a circle with a radius of 27 pixels.

        perceived_balls = detect_balls(self.frame)
        # Measures the known red circle.

        self.assertAlmostEqual(perceived_balls[0].radius, 27, delta=1)
        # Checks the reported radius within one pixel.

    def test_returns_existing_ball_class(self):
        # Checks compatibility with the Ball class used by the manual prototype.

        cv2.circle(self.frame, (90, 90), 22, GREEN, -1)
        # Draws a circle that should become a Ball object.

        perceived_balls = detect_balls(self.frame)
        # Runs detection on the circle.

        self.assertIsInstance(perceived_balls[0], Ball)
        # Verifies that the detector used the existing class.

    def test_mass_is_unknown(self):
        # Checks that image measurements leave the physical mass unknown.

        cv2.circle(self.frame, (90, 90), 22, GREEN, -1)
        # Draws a valid ball with no physical mass information.

        perceived_balls = detect_balls(self.frame)
        # Runs detection on the valid ball.

        self.assertIsNone(perceived_balls[0].mass)
        # Verifies that the Ball's mass is None.

    def test_invalid_images_return_empty_lists(self):
        # Checks that missing, empty, and unsupported images are handled safely.

        invalid_images = {
            # Names each invalid input so a failed case is easy to identify.
            "missing": None,
            # Represents a missing image, such as a failed file read.
            "list": [],
            # Represents a value that is not a NumPy image.
            "empty": np.empty((0, 0, 3), dtype=np.uint8),
            # Represents an image array with no pixels.
            "grayscale": np.zeros((20, 20), dtype=np.uint8),
            # Represents an image without the required color channels.
            "alpha": np.zeros((20, 20, 4), dtype=np.uint8),
            # Represents an image with an extra alpha channel.
            "float": np.zeros((20, 20, 3), dtype=np.float32),
            # Represents an image that does not use 8-bit values.
        }

        for name, image in invalid_images.items():
            # Checks each invalid input separately.

            with self.subTest(input_type=name):
                # Identifies this case by its input name.

                self.assertEqual(detect_balls(image), [])
                # Expects a safe empty list without invoking the detection pipeline.

    def test_detections_do_not_accumulate(self):
        # Checks that successive frames have independent object lists.

        cv2.circle(self.frame, (100, 100), 20, RED, -1)
        # Draws a ball that will be present in two successive calls.

        first_balls = detect_balls(self.frame)
        # Gets the first frame's list of detected objects.

        second_balls = detect_balls(self.frame)
        # Processes the same pixels again, as if the ball did not move.

        blank_frame = np.zeros_like(self.frame)
        # Creates a follow-up frame where the ball has been removed.

        self.assertEqual(len(first_balls), 1)
        # Checks that the first list still contains exactly one object.

        self.assertEqual(len(second_balls), 1)
        # Checks that the second frame did not append to the first result.

        self.assertIsNot(first_balls, second_balls)
        # Verifies that each call returns its own list.

        self.assertEqual(detect_balls(blank_frame), [])
        # Checks that a ball does not persist in a frame where it is absent.

    def test_both_red_hue_ranges(self):
        # Checks that both ends of the hue scale contribute to the red mask.

        hsv_frame = np.zeros_like(self.frame)
        # Creates a black HSV canvas so each circle can use a specific hue.

        cv2.circle(hsv_frame, (50, 80), 20, (2, 255, 255), -1)
        # Draws a red candidate near the low end of the hue scale.

        cv2.circle(hsv_frame, (160, 80), 20, (175, 255, 255), -1)
        # Draws a red candidate near the high end of the hue scale.

        bgr_frame = cv2.cvtColor(hsv_frame, cv2.COLOR_HSV2BGR)
        # Converts the synthetic image to the BGR format accepted by the detector.

        colors = []
        # Collects the colors detected from both circles.

        for ball in detect_balls(bgr_frame):
            # Visits all returned objects without using their contour order.

            colors.append(ball.color)
            # Records the detected color for this candidate.

        self.assertCountEqual(colors, ["red", "red"])
        # Checks that both hue ranges result in red balls.

    def test_non_circular_objects_are_filtered(self):
        # Checks that the shape filter rejects prominent rectangular regions.

        cv2.rectangle(self.frame, (10, 15), (90, 45), BLUE, -1)
        # Draws an elongated blue rectangle well above the minimum area.

        cv2.rectangle(self.frame, (10, 95), (60, 145), BLUE, -1)
        # Adds a blue square as a more compact non-circular candidate.

        cv2.circle(self.frame, (180, 100), 20, BLUE, -1)
        # Adds a circle of the same color that should remain after filtering.

        perceived_balls = detect_balls(self.frame)
        # Runs shape filtering on the three contours.

        self.assertEqual(len(perceived_balls), 1)
        # Expects both rectangular contours to be rejected.

        self.assertAlmostEqual(perceived_balls[0].x, 180, delta=1)
        # Confirms that the remaining blue object is the circle.

    def test_minimum_area_can_be_adjusted(self):
        # Checks that callers can change the contour area threshold.

        cv2.circle(self.frame, (90, 90), 20, RED, -1)
        # Draws a ball large enough for the default threshold.

        self.assertEqual(len(detect_balls(self.frame)), 1)
        # Verifies that the default threshold accepts this ball.

        self.assertEqual(detect_balls(self.frame, min_area=2_000), [])
        # Verifies that raising the threshold beyond the contour area rejects it.

    def test_visualization_preserves_input_frame(self):
        # Checks that annotation is drawn on a separate image.

        cv2.circle(self.frame, (100, 100), 20, RED, -1)
        # Draws a ball that should receive a visible annotation.

        original = self.frame.copy()
        # Saves the unannotated pixels for comparison.

        perceived_balls = detect_balls(self.frame)
        # Gets the current detections from the original frame.

        output = draw_detections(self.frame, perceived_balls)
        # Renders the markers and count on a new array.

        np.testing.assert_array_equal(self.frame, original)
        # Confirms that detection and drawing left the source pixels intact.

        self.assertFalse(np.array_equal(output, original))
        # Confirms that drawing changed pixels in the returned image.


class TestBallDetectionDemo(unittest.TestCase):
    # Exercises the demo's real frame pipeline with fake camera and window functions.

    def setUp(self):
        # Replaces the OpenCV calls that would access a physical device or window.

        opencv_patch = patch.multiple(
            # Creates one mock for each selected OpenCV function.
            cv2,
            # Patches the OpenCV module shared by the demo and the Phase 3 camera code.
            VideoCapture=DEFAULT,
            # Prevents opening a physical camera.
            imshow=DEFAULT,
            # Prevents displaying a graphical window.
            waitKey=DEFAULT,
            # Supplies keyboard input without a real window.
            destroyAllWindows=DEFAULT,
            # Records window cleanup without using the display system.
        )
        self.addCleanup(opencv_patch.stop)
        # Restores the real OpenCV functions after each test.

        opencv_patch.start()
        # Activates the replacements before importing the demo.

        self.demo = importlib.import_module("src.ball_detection_demo")
        # Loads the demo while camera and window operations are intercepted.

        self.capture = cv2.VideoCapture.return_value
        # Gets the fake capture device returned when the demo opens its camera.

    def test_import_has_no_camera_or_window_side_effects(self):
        # Checks that importing the demo does not run a live session.

        importlib.reload(self.demo)
        # Runs the demo's module body again under the OpenCV mocks.

        cv2.VideoCapture.assert_not_called()
        # Verifies that importing did not open a camera.

        cv2.imshow.assert_not_called()
        # Verifies that importing did not display anything.

    def test_live_demo_updates_count_and_cleans_up_on_q(self):
        # Checks the live path on two synthetic frames and verifies camera cleanup.

        ball_frame = np.zeros((120, 180, 3), dtype=np.uint8)
        # Creates a synthetic frame for the first camera read.

        cv2.circle(ball_frame, (80, 80), 20, BLUE, -1)
        # Adds one detectable blue ball to the first frame.

        empty_frame = np.zeros_like(ball_frame)
        # Creates a second frame after the ball has left the scene.

        self.capture.isOpened.return_value = True
        # Simulates a successful connection to the requested camera.

        self.capture.read.side_effect = [(True, ball_frame), (True, empty_frame)]
        # Feeds the known frames into the Phase 3 camera loop.

        cv2.waitKey.side_effect = [-1, ord("q")]
        # Lets the demo display both frames and then exit with q.

        with patch("sys.argv", ["ball_detection_demo.py", "--index", "2"]):
            # Supplies a camera index as if entered on the command line.

            with patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
                # Records the rendered labels and still draws them on the NumPy image.

                runpy.run_path(self.demo.__file__, run_name="__main__")
                # Runs the demo with real detection and drawing on fake frames.

        cv2.VideoCapture.assert_called_once_with(2)
        # Verifies that the terminal index reached the Phase 3 camera.

        self.assertEqual(cv2.imshow.call_count, 2)
        # Checks that the demo displayed both annotated frames.

        self.assertEqual(put_text.call_count, 3)
        # Checks for one ball label and a count on each of the two frames.

        self.assertEqual(put_text.call_args_list[0].args[1], "blue r=20.0 px")
        # Checks that the first ball label includes its color and pixel radius.

        self.assertEqual(put_text.call_args_list[1].args[1], "Balls: 1")
        # Checks that the first frame showed one detected ball.

        self.assertEqual(put_text.call_args_list[2].args[1], "Balls: 0")
        # Checks that the empty frame's count returned to zero.

        self.capture.release.assert_called_once()
        # Verifies that q released the camera.

        cv2.destroyAllWindows.assert_called_once()
        # Verifies that q closed the OpenCV window.

    def test_demo_reports_camera_open_failure(self):
        # Checks the terminal error and cleanup when OpenCV cannot open the camera.

        self.capture.isOpened.return_value = False
        # Simulates an unavailable camera.

        with patch("sys.argv", ["ball_detection_demo.py", "--index", "3"]):
            # Selects the unavailable camera from the command line.

            with self.assertRaisesRegex(SystemExit, "Could not open camera index 3"):
                # Expects the script to exit with a clear message.

                runpy.run_path(self.demo.__file__, run_name="__main__")
                # Runs the demo entry point using the unavailable camera.

        self.capture.release.assert_called_once()
        # Checks that the failed capture device was released.

        cv2.imshow.assert_not_called()
        # Checks that the demo never attempted to show a frame.
