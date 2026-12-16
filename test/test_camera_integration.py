import importlib
# Imports reload so the tests can check what happens when the camera module is imported.

import runpy
# Imports run_path to exercise the camera script entry point inside a test.

import unittest
# Imports Python's standard unit testing tools.

from unittest.mock import DEFAULT, patch
# Imports the tools that replace OpenCV functions with mocks during tests.

import cv2
# Imports OpenCV so its capture and window functions can be patched.

import numpy as np
# Imports NumPy to create test images without a webcam.


class TestCameraIntegration(unittest.TestCase):
    # Groups the camera, frame, and preview tests.

    def setUp(self):
        # Builds a fresh fake capture device and fake window functions for each test.

        opencv_patch = patch.multiple(
            # Replaces each listed OpenCV function with a separate mock.
            cv2,
            # Applies the replacements to the OpenCV module used by the camera code.
            VideoCapture=DEFAULT,
            # Prevents the tests from opening a physical camera.
            imshow=DEFAULT,
            # Prevents the tests from creating a graphical window.
            waitKey=DEFAULT,
            # Lets the tests supply key presses without waiting for input.
            destroyAllWindows=DEFAULT,
            # Records window cleanup without using the display system.
        )
        self.addCleanup(opencv_patch.stop)
        # Restores the real OpenCV functions after each test, even if it fails.

        opencv_patch.start()
        # Activates the replacements before the test runs.

        self.camera_module = importlib.import_module("src.camera")
        # Imports the camera code while real camera and window calls are already replaced.

        self.capture = cv2.VideoCapture.return_value
        # Gets the fake device that the camera constructor will receive.

        self.capture.isOpened.return_value = True
        # Simulates a working camera unless the test changes the status.

        self.frame = np.zeros((24, 32, 3), dtype=np.uint8)
        # Creates a black image with distinct height and width and three channels.

        self.capture.read.return_value = True, self.frame
        # Makes the fake camera return the test image by default.

    def test_opens_default_camera(self):
        # Checks the default index and the public camera status.

        device = self.camera_module.Camera()
        # Opens the fake camera using the default index.

        cv2.VideoCapture.assert_called_once_with(0)
        # Verifies that OpenCV received the default camera index.

        self.assertTrue(device.is_open())
        # Verifies that the public status reflects an open device.

    def test_open_failure_releases_capture(self):
        # Checks the error message and cleanup for a camera that cannot open.

        self.capture.isOpened.return_value = False
        # Simulates an unavailable camera.

        with self.assertRaisesRegex(RuntimeError, "Could not open camera index 3"):
            # Expects a clear error that names the selected index.

            self.camera_module.Camera(3)
            # Tries to open the unavailable camera.

        cv2.VideoCapture.assert_called_once_with(3)
        # Verifies that the requested index reached OpenCV.

        self.capture.release.assert_called_once()
        # Verifies that the failed capture object was released.

    def test_reads_valid_frame(self):
        # Checks that the caller receives the original frame for further processing.

        device = self.camera_module.Camera()
        # Opens the fake camera with its default valid frame.

        self.assertIs(device.read_frame(), self.frame)
        # Checks that the result is the same image object returned by OpenCV.

    def test_failed_read_returns_none(self):
        # Checks how a failed read is reported to the caller.

        self.capture.read.return_value = False, None
        # Simulates OpenCV failing to read an image.

        device = self.camera_module.Camera()
        # Opens the fake device before attempting the failed read.

        self.assertIsNone(device.read_frame())
        # Verifies that the failed read is reported as None.

    def test_missing_frame_returns_none(self):
        # Checks that the read status alone cannot make a missing frame valid.

        self.capture.read.return_value = True, None
        # Simulates a successful status with no image.

        device = self.camera_module.Camera()
        # Opens the fake device to read the incomplete result.

        self.assertIsNone(device.read_frame())
        # Verifies that a missing frame is rejected.

    def test_empty_frame_returns_none(self):
        # Checks that a frame array needs pixels to be accepted.

        empty_frame = np.empty((0, 0, 3), dtype=np.uint8)
        # Creates a three-channel array with no image pixels.

        self.capture.read.return_value = True, empty_frame
        # Simulates OpenCV returning an empty array with a successful status.

        device = self.camera_module.Camera()
        # Opens the fake device to read the empty array.

        self.assertIsNone(device.read_frame())
        # Verifies that an empty frame is rejected.

    def test_reports_color_frame_dimensions(self):
        # Checks the width, height, and channel order in the returned tuple.

        self.assertEqual(self.camera_module.get_frame_info(self.frame), (32, 24, 3))
        # Verifies that the values match the dimensions of the color array.

    def test_reports_grayscale_frame_dimensions(self):
        # Checks the channel count for a two-dimensional grayscale image.

        gray_frame = np.zeros((12, 16), dtype=np.uint8)
        # Creates a grayscale image with no separate channel dimension.

        self.assertEqual(self.camera_module.get_frame_info(gray_frame), (16, 12, 1))
        # Verifies that width, height, and one channel are returned.

    def test_close_releases_camera(self):
        # Checks that callers can release the capture device directly.

        device = self.camera_module.Camera()
        # Opens the fake capture device.

        device.close()
        # Calls the public method for releasing the camera.

        self.capture.release.assert_called_once()
        # Verifies that the public method released the OpenCV capture.

    def test_preview_reads_until_q_and_cleans_up(self):
        # Checks the display loop and normal cleanup after an uppercase Q.

        cv2.waitKey.side_effect = [-1, ord("Q")]
        # Simulates no key for the first frame and Q for the next one.

        self.camera_module.show_live_camera()
        # Runs the preview with the fake device and window functions.

        self.assertEqual(self.capture.read.call_count, 2)
        # Verifies that the preview read a new frame on the second iteration.

        self.assertEqual(cv2.imshow.call_count, 2)
        # Verifies that both frames were displayed.

        cv2.imshow.assert_called_with("Live Camera", self.frame)
        # Verifies that the original frame was sent to the preview window.

        self.capture.release.assert_called_once()
        # Verifies that quitting released the device.

        cv2.destroyAllWindows.assert_called_once()
        # Verifies that quitting closed the preview window.

    def test_preview_stops_after_read_failure(self):
        # Checks that the preview stops and cleans up when a later frame fails.

        self.capture.read.side_effect = [(True, self.frame), (False, None)]
        # Simulates one valid frame followed by a failed read.

        cv2.waitKey.return_value = -1
        # Simulates a preview session where the user did not press a key.

        with self.assertRaisesRegex(RuntimeError, "Could not read a frame from camera index 0"):
            # Expects the preview to report the read failure.

            self.camera_module.show_live_camera()
            # Runs the preview until the fake device stops returning images.

        self.assertEqual(self.capture.read.call_count, 2)
        # Verifies that the loop stopped at the first failed read.

        cv2.imshow.assert_called_once_with("Live Camera", self.frame)
        # Verifies that the missing frame was never passed to the window.

        self.capture.release.assert_called_once()
        # Verifies that a read failure still released the device.

        cv2.destroyAllWindows.assert_called_once()
        # Verifies that a read failure still closed the window.

    def test_preview_cleans_up_after_opencv_error(self):
        # Checks cleanup when an OpenCV display call raises an exception.

        cv2.imshow.side_effect = cv2.error("Display failed")
        # Simulates a display failure without opening a window.

        with self.assertRaises(cv2.error):
            # Expects the preview to pass the display error to its caller.

            self.camera_module.show_live_camera()
            # Runs the preview until the mocked display call fails.

        self.capture.release.assert_called_once()
        # Verifies that the camera was released after the exception.

        cv2.destroyAllWindows.assert_called_once()
        # Verifies that the window cleanup was attempted after the exception.

    def test_import_does_not_open_camera(self):
        # Checks that importing the module has no camera or display side effects.

        importlib.reload(self.camera_module)
        # Runs the module body again while the OpenCV functions are mocked.

        cv2.VideoCapture.assert_not_called()
        # Verifies that the module body did not open a camera.

        cv2.imshow.assert_not_called()
        # Verifies that the module body did not show a window.

    def test_manual_entry_point_uses_requested_index(self):
        # Checks the script entry point, including index selection and lowercase q.

        cv2.waitKey.side_effect = [ord("q")]
        # Makes the fake preview exit after the first frame.

        with patch("sys.argv", ["camera.py", "--index", "2"]):
            # Supplies the arguments that would normally come from the terminal.

            runpy.run_path(self.camera_module.__file__, run_name="__main__")
            # Executes the file as a script while OpenCV remains mocked.

        cv2.VideoCapture.assert_called_once_with(2)
        # Verifies that the terminal flag selected the requested device.

        self.capture.release.assert_called_once()
        # Verifies that lowercase q also led to camera cleanup.

        cv2.destroyAllWindows.assert_called_once()
        # Verifies that the script closed the preview.
