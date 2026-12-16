import importlib
# Imports the tools for checking the live demo's import behavior.

import runpy
# Imports the function that runs the live demo entry point inside a test.

import unittest
# Imports the standard library unit test tools.

from unittest.mock import DEFAULT, patch
# Imports the tools used to replace camera and window operations.

import cv2
# Imports OpenCV to draw synthetic balls and verify preview calls.

import numpy as np
# Imports NumPy to create test frames without a camera.

from src.ball import Ball
# Uses the existing Ball class for all manual test candidates.

from src.ball_detection import detect_balls
# Imports the real detector for the synthetic image integration test.

from src.decision_making import evaluate_target_ball, filter_balls_by_color, select_target_ball
# Imports the pure decision functions under test.


class TestDecisionMaking(unittest.TestCase):
    # Tests the selection rules with known objects and synthetic detections.

    def setUp(self):
        # Builds four independent candidates for each test.

        self.small_red = Ball("red", 15, None, 45, 80)
        # Creates the smaller red ball at a known center.

        self.large_red = Ball("red", 30, None, 160, 80)
        # Creates the larger red ball with a distinct center.

        self.green = Ball("green", 20, None, 110, 50)
        # Creates a green candidate for color selection.

        self.blue = Ball("blue", 45, None, 180, 95)
        # Makes blue larger than red to test that color takes priority over size.

    def test_selects_single_red_ball(self):
        # Checks a request that has exactly one red match.

        self.assertIs(select_target_ball([self.small_red], "red"), self.small_red)
        # Expects the only red object itself.

    def test_selects_single_green_ball(self):
        # Checks a request that has exactly one green match.

        self.assertIs(select_target_ball([self.green], "green"), self.green)
        # Expects the only green object itself.

    def test_selects_single_blue_ball(self):
        # Checks a request that has exactly one blue match.

        self.assertIs(select_target_ball([self.blue], "blue"), self.blue)
        # Expects the only blue object itself.

    def test_selects_requested_color_from_mixed_scene(self):
        # Checks that the requested color is chosen from a mixed list.

        perceived_balls = [self.small_red, self.green, self.blue]
        # Mixes three distinct colors in one scene.

        self.assertIs(select_target_ball(perceived_balls, "green"), self.green)
        # Expects the middle object because it has the requested color.

    def test_selects_largest_red_ball(self):
        # Checks that the larger radius wins among red matches.

        selected_ball = select_target_ball([self.small_red, self.large_red], "red", "largest")
        # Applies the largest rule to the two red candidates.

        self.assertIs(selected_ball, self.large_red)
        # Verifies that the candidate with the 30-pixel radius won.

    def test_selects_smallest_red_ball(self):
        # Checks that the smaller radius wins among red matches.

        selected_ball = select_target_ball([self.large_red, self.small_red], "red", "smallest")
        # Places the smaller candidate second to verify the loop updates its choice.

        self.assertIs(selected_ball, self.small_red)
        # Verifies that the candidate with the 15-pixel radius won.

    def test_color_limits_the_size_comparison(self):
        # Checks that a larger ball of another color cannot become the target.

        perceived_balls = [self.blue, self.small_red, self.large_red]
        # Includes a blue ball larger than either red match.

        self.assertIs(select_target_ball(perceived_balls, "red", "largest"), self.large_red)
        # Expects the largest red ball rather than the largest ball in the whole scene.

    def test_empty_list_has_no_target(self):
        # Checks the decision and explanation for a frame with no detections.

        self.assertEqual(evaluate_target_ball([], "red"), (None, 0, "Target not found."))
        # Expects no object, no matches, and the missing-target reason.

    def test_missing_color_has_no_target(self):
        # Checks a frame with detections but no object of the requested color.

        self.assertIsNone(select_target_ball([self.green, self.blue], "red"))
        # Expects no red target even though two other balls are present.

    def test_invalid_color_is_a_command_error(self):
        # Checks that invalid colors are reported separately from empty scenes.

        for color in ("yellow", "", None):
            # Tries an unsupported color, empty text, and a missing color.

            with self.subTest(color=color):
                # Identifies which invalid color is under test.

                with self.assertRaisesRegex(ValueError, "Target color must be"):
                    # Expects a clear command validation error.

                    select_target_ball([], color)
                    # Validates the request even when there are no detections.

    def test_invalid_size_is_a_command_error(self):
        # Checks that unsupported size preferences are rejected.

        for size in ("middle", "", 1):
            # Tries unsupported text, empty text, and a non-text value.

            with self.subTest(size=size):
                # Identifies which invalid rule is under test.

                with self.assertRaisesRegex(ValueError, "Size preference must be"):
                    # Expects an error that specifically describes the size input.

                    select_target_ball([], "red", size)
                    # Validates the size rule even when the frame has no balls.

    def test_color_and_size_are_case_insensitive(self):
        # Tests capitalization in both commands and Ball objects.

        mixed_case_ball = Ball(" ReD ", 30, None, 160, 80)
        # Creates a manual candidate with a differently capitalized color label.

        perceived_balls = [self.small_red, mixed_case_ball]
        # Gives the selection rule two objects of the same normalized color.

        self.assertIs(select_target_ball(perceived_balls, " RED ", " Largest "), mixed_case_ball)
        # Expects equivalent commands to lead to the same decision.

    def test_multiple_matches_need_a_size_rule(self):
        # Checks that multiple matches are not silently resolved by list order.

        selected_ball, count, reason = evaluate_target_ball([self.large_red, self.small_red], "red")
        # Requests red without specifying a size rule.

        self.assertIsNone(selected_ball)
        # Verifies that the ambiguous request produced no target.

        self.assertEqual(count, 2)
        # Verifies that the explanation can report both detected matches.

        self.assertIn("Choose smallest or largest", reason)
        # Verifies that the explanation tells the caller how to disambiguate.

    def test_equal_or_near_radii_have_no_target(self):
        # Checks exact ties and the inclusive boundary of the default tolerance.

        for radius in (30, 30.5, 31):
            # Covers an equal radius, a half-pixel gap, and a one-pixel gap.

            close_ball = Ball("red", radius, None, 110, 100)
            # Creates a second red ball close in size to the 30-pixel candidate.

            for size in ("smallest", "largest"):
                # Checks both directions of the size comparison.

                with self.subTest(radius=radius, size=size):
                    # Identifies which boundary and size rule are being checked.

                    selected_ball, _, reason = evaluate_target_ball([self.large_red, close_ball], "red", size)
                    # Evaluates the requested extreme for the two nearby measurements.

                    self.assertIsNone(selected_ball)
                    # Expects no target within the ambiguity tolerance.

                    self.assertIn("Ambiguous", reason)
                    # Verifies that the reason distinguishes the tie from a missing color.

    def test_adjusted_tolerance_resolves_a_small_gap(self):
        # Checks that callers can set the tolerance in pixels.

        close_ball = Ball("red", 30.5, None, 100, 100)
        # Creates a red ball just half a pixel larger than the other candidate.

        selected_ball = select_target_ball([self.large_red, close_ball], "red", "largest", radius_tolerance=0.25)
        # Uses a tolerance smaller than the difference between the two measurements.

        self.assertIs(selected_ball, close_ball)
        # Verifies that the configurable rule selects the measured larger ball.

    def test_tied_non_winners_do_not_block_clear_winner(self):
        # Checks that only competitors near the requested extreme affect the decision.

        near_small = Ball("red", 15.5, None, 100, 100)
        # Adds a ball close to the small candidate and far from the large candidate.

        perceived_balls = [self.small_red, near_small, self.large_red]
        # Puts the clear winner after the close pair.

        self.assertIs(select_target_ball(perceived_balls, "red", "largest"), self.large_red)
        # Expects the largest ball even though two smaller balls are close in size.

    def test_invalid_radius_values_do_not_produce_targets(self):
        # Checks that the comparison requires a positive and finite number.

        for radius in (None, "30", float("nan"), float("inf"), -1, 0, True):
            # Covers missing, textual, non-finite, zero, negative, and Boolean measurements.

            with self.subTest(radius=radius):
                # Identifies which invalid measurement is being checked.

                bad_ball = Ball("red", radius, None, 60, 60)
                # Builds a same-color candidate whose radius cannot be compared safely.

                selected_ball, _, reason = evaluate_target_ball([self.large_red, bad_ball], "red", "largest")
                # Checks the safe result when one competing measurement is unusable.

                self.assertIsNone(selected_ball)
                # Verifies that a valid extremum was not assumed from incomplete data.

                self.assertIn("invalid radius", reason)
                # Verifies that the result identifies the measurement problem.

    def test_ball_with_missing_radius_is_not_selected(self):
        # Checks that a single match still needs a usable measurement.

        del self.small_red.radius
        # Simulates a Ball object whose radius is missing.

        self.assertIsNone(select_target_ball([self.small_red], "red"))
        # Expects a safe result without a target or an attribute error.

    def test_filter_and_selection_preserve_original_list(self):
        # Checks that filtering and size comparison do not sort or edit the input.

        perceived_balls = [self.large_red, self.green, self.small_red]
        # Places the red candidates out of ascending size order.

        original_order = perceived_balls.copy()
        # Saves the input order for comparison after both operations.

        matching_balls = filter_balls_by_color(perceived_balls, "red")
        # Collects just the red objects in a new list.

        select_target_ball(perceived_balls, "red", "smallest")
        # Runs the comparison against the same source list.

        self.assertEqual(matching_balls, [self.large_red, self.small_red])
        # Verifies that the filter kept only red objects in their original order.

        self.assertIsNot(matching_balls, perceived_balls)
        # Verifies that the filter created an independent list.

        self.assertEqual(perceived_balls, original_order)
        # Verifies that the original list has the same objects in the same order.

    def test_returns_the_existing_ball_object(self):
        # Checks that downstream code receives the same Ball reference.

        perceived_balls = [self.large_red, self.small_red]
        # Keeps the two original candidates in an accessible list.

        selected_ball = select_target_ball(perceived_balls, "red", "smallest")
        # Selects one of the original objects by its measured radius.

        self.assertIs(selected_ball, perceived_balls[1])
        # Compares object identity rather than just matching field values.

    def test_selects_from_a_large_list(self):
        # Checks the scan on many objects without a fixed candidate limit.

        perceived_balls = []
        # Prepares the collection for 1,000 candidate objects.

        for index in range(1_000):
            # Gives each candidate a measurement distinct from its neighbors.

            ball = Ball("red", 3 * index + 10, None, index, 80)
            # Creates an example with a three-pixel gap between radii.

            perceived_balls.append(ball)
            # Adds this candidate to the synthetic scene.

        self.assertIs(select_target_ball(perceived_balls, "red", "largest"), perceived_balls[-1])
        # Verifies that the search reaches and selects the last candidate.

    def test_selects_target_from_real_detection_output(self):
        # Checks the handoff from Phase 4 detections to the Phase 5 decision.

        frame = np.zeros((160, 280, 3), dtype=np.uint8)
        # Creates a black BGR frame that can hold three separate objects.

        cv2.circle(frame, (40, 75), 15, (0, 0, 255), -1)
        # Draws a small red ball.

        cv2.circle(frame, (125, 75), 27, (0, 0, 255), -1)
        # Draws a larger red ball at a known center.

        cv2.circle(frame, (225, 75), 38, (255, 0, 0), -1)
        # Draws an even larger blue ball that must be excluded by color.

        perceived_balls = detect_balls(frame)
        # Produces Ball objects with the unmodified Phase 4 detector.

        selected_ball = select_target_ball(perceived_balls, "red", "largest")
        # Requests the larger of the two detected red objects.

        self.assertEqual(selected_ball.color, "red")
        # Checks that the larger blue object did not override the color rule.

        self.assertAlmostEqual(selected_ball.x, 125, delta=1)
        # Checks the horizontal center measured from the selected contour.

        self.assertAlmostEqual(selected_ball.radius, 27, delta=1)
        # Checks the measured radius within one pixel.


class TestDecisionMakingDemo(unittest.TestCase):
    # Checks the live demo with synthetic images and mocked camera resources.

    def setUp(self):
        # Sets up the hardware and window replacements before importing the demo.

        opencv_patch = patch.multiple(
            # Creates a mock for each OpenCV function that uses the camera or window.
            cv2,
            # Replaces the functions in the OpenCV module shared by the demo and camera loop.
            VideoCapture=DEFAULT,
            # Prevents any physical camera from opening in this test class.
            imshow=DEFAULT,
            # Records displayed frames without opening a graphical window.
            waitKey=DEFAULT,
            # Lets the test supply key presses directly.
            destroyAllWindows=DEFAULT,
            # Records OpenCV cleanup without accessing the display system.
        )
        self.addCleanup(opencv_patch.stop)
        # Restores the actual OpenCV functions after each test.

        opencv_patch.start()
        # Activates the mocks before any code from the live demo runs.

        self.demo = importlib.import_module("src.decision_making_demo")
        # Imports the live demo while its camera and window calls are intercepted.

        self.frame = np.zeros((140, 230, 3), dtype=np.uint8)
        # Creates a black frame for the live tests.

    def test_live_demo_import_starts_no_camera_or_window(self):
        # Checks that importing the module only defines its functions.

        importlib.reload(self.demo)
        # Runs the module body again under the OpenCV mocks.

        cv2.VideoCapture.assert_not_called()
        # Verifies that imports do not open a camera.

        cv2.imshow.assert_not_called()
        # Verifies that imports do not show a window.

    def test_missing_target_does_not_reuse_previous_live_selection(self):
        # Checks the command-line demo on a frame where a target appears and then disappears.

        cv2.circle(self.frame, (55, 74), 20, (0, 0, 255), -1)
        # Draws one valid red ball in the first synthetic camera frame.

        empty_frame = np.zeros_like(self.frame)
        # Makes the next camera frame empty to simulate the target leaving the image.

        capture = cv2.VideoCapture.return_value
        # Gets the fake capture device returned by OpenCV.

        capture.isOpened.return_value = True
        # Simulates a successful connection to the selected camera.

        capture.read.side_effect = [(True, self.frame), (True, empty_frame)]
        # Feeds the known frames into the actual camera preview loop.

        cv2.waitKey.side_effect = [-1, ord("q")]
        # Lets the preview show two frames and then exit on q.

        with patch("sys.argv", ["decision_making_demo.py", "--color", "Red", "--size", "Largest", "--index", "2"]):
            # Sends the desired color, size rule, and device index through argparse.

            with patch.object(cv2, "putText", wraps=cv2.putText) as put_text:
                # Records the preview text while still drawing on the synthetic frames.

                runpy.run_path(self.demo.__file__, run_name="__main__")
                # Runs the entire live demo entry point with the fake device.

        labels = []
        # Collects the text sent to OpenCV across the two displayed frames.

        for call in put_text.call_args_list:
            # Reads the arguments of every text drawing operation.

            labels.append(call.args[1])
            # Keeps the label text for assertions without requiring a window.

        self.assertIn("Requested: red | Size: largest", labels)
        # Verifies that the preview showed the parsed and normalized command.

        self.assertEqual(labels.count("TARGET"), 2)
        # Expects the outline and foreground label on just the first frame.

        self.assertEqual(labels[-1], "Target not found.")
        # Verifies that the second frame reports no target after the ball leaves.

        cv2.VideoCapture.assert_called_once_with(2)
        # Checks that the demo opened the camera selected on the command line.

        self.assertEqual(cv2.imshow.call_count, 2)
        # Checks that the loop displayed both processed frames.

        capture.release.assert_called_once()
        # Verifies that pressing q released the camera resource.

        cv2.destroyAllWindows.assert_called_once()
        # Verifies that the live preview performed window cleanup.

    def test_ambiguous_live_selection_has_no_target_marker(self):
        # Checks that visual feedback shows ambiguity without highlighting an arbitrary ball.

        cv2.circle(self.frame, (55, 74), 20, (0, 0, 255), -1)
        # Draws one valid red circle.

        cv2.circle(self.frame, (165, 74), 27, (0, 0, 255), -1)
        # Draws a second red circle separated from the first one.

        with patch.object(self.demo, "draw_text", wraps=self.demo.draw_text) as draw_text:
            # Records the labels added by the decision visualization.

            self.demo.annotate_frame(self.frame, "red")
            # Requests red without providing a size preference.

        self.assertEqual(draw_text.call_count, 2)
        # Expects the request and ambiguity reason without any TARGET label.

        self.assertIn("Choose smallest or largest", draw_text.call_args.args[1])
        # Verifies that the reason shown in the preview explains the ambiguity.

    def test_invalid_cli_choice_is_rejected_before_opening_camera(self):
        # Checks that a bad command exits without starting the live preview.

        with patch("sys.argv", ["decision_making_demo.py", "--color", "yellow"]):
            # Provides an unsupported color to the terminal entry point.

            with patch("sys.stderr"):
                # Captures argparse's expected error text so the test output stays readable.

                with self.assertRaises(SystemExit) as result:
                    # Expects argparse to exit before opening any hardware.

                    runpy.run_path(self.demo.__file__, run_name="__main__")
                    # Runs the demo using the invalid request.

        self.assertEqual(result.exception.code, 2)
        # Verifies the standard argparse status for invalid arguments.

        cv2.VideoCapture.assert_not_called()
        # Verifies that command validation finished before opening a camera.
