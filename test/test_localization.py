import unittest
# Run these tests without an Isaac Sim installation.
import numpy as np
# Build small synthetic arrays and compare metric coordinates.
from src.ball import Ball
# Exercise the original Phase 1 object.
from src.localization import CameraIntrinsics, localize_ball, localize_target, pixel_to_camera, transform_point
# Test the independent geometry and decision pipeline.


class TestLocalization(unittest.TestCase):
    # Use explicitly synthetic calibration and optical Z samples.
    def setUp(self):
        # Create a fresh, small RGB-D fixture.
        self.camera = CameraIntrinsics(8, 4, 4, 3, 9, 7)
        # Use different focal lengths to expose swapped axes.
        self.rgb = np.zeros((7, 9, 3), np.uint8)
        # Represent the detector's color grid.
        self.depth = np.full((7, 9), 2.0)
        # Set a plane two meters forward.
        self.ball = Ball("red", 2, None, 6, 2)
        # Place the detection above and right of the optical axis.
        self.meta = dict(unit="m", kind="distance_to_image_plane", aligned=True)
        # Declare the synthetic depth contract.

    def measure(self):
        # Run the same valid call after each fixture change.
        return localize_ball(self.ball, self.rgb, self.depth, self.camera, **self.meta)
        # Use the production sampling function.

    def test_optical_axis(self):
        # The principal ray has no lateral offset.
        np.testing.assert_allclose(pixel_to_camera(4, 3, 2, self.camera), [0, 0, 2])
        # The optical center must point straight forward.

    def test_off_axis(self):
        # Use known coordinates to check signs and scale.
        point = self.measure().camera_position
        # Read the detected surface location.
        np.testing.assert_allclose(point, [0.5, -0.5, 2])
        # Positive X goes right and negative Y goes up.
        self.assertGreater(np.linalg.norm(point), 2)
        # Off-axis range must exceed optical Z.

    def test_corners(self):
        # Accept the first and last image pixels.
        np.testing.assert_allclose(pixel_to_camera(0, 0, 1, self.camera), [-0.5, -0.75, 1])
        # Check upper left.
        np.testing.assert_allclose(pixel_to_camera(8, 6, 4, self.camera), [2, 3, 4])
        # Check lower right and a farther point.

    def test_intrinsics(self):
        # Reject undefined or nonphysical calibration.
        for args in [(0, 4, 4, 3, 9, 7), (8, -1, 4, 3, 9, 7), (8, 4, np.nan, 3, 9, 7), (8, 4, 4, 3, 0, 7)]:
            # Cover both focal lengths, a principal point and a dimension.
            with self.assertRaises(ValueError):
                # Fail explicitly instead of creating a bogus ray.
                CameraIntrinsics(*args)
                # Build the malformed camera.

    def test_center_pixel(self):
        # Ensure depth and ray use the same rounded pixel.
        self.ball.x, self.ball.y = 5.8, 1.7
        # Place a subpixel detection near column six and row two.
        self.depth[2, 6] = 4
        # Give just that pixel a distinct value.
        result = self.measure()
        # Sample the registered grid.
        self.assertEqual(result.pixel, (6, 2))
        # Preserve the exact row and column used.
        np.testing.assert_allclose(result.camera_position, [1, -1, 4])
        # Use this ray and depth together.

    def test_invalid_depth(self):
        # Ensure invalid measurements never create points in any frame.
        self.meta["camera_to_world"] = np.eye(4)
        # Even known extrinsics cannot replace missing depth.
        for value in (0, -1, np.inf, -np.inf, np.nan):
            # Cover common invalid sensor values.
            self.depth[2, 6] = value
            # Invalidate only the selected pixel.
            result = self.measure()
            # Do not fill from neighboring valid pixels.
            self.assertFalse(result.depth_valid)
            # Reject each invalid sample.
            self.assertIsNone(result.camera_position)
            # Leave the source position empty.
            self.assertIsNone(result.world_position)
            # Leave the transformed position empty.

    def test_missing_and_wrong_grid(self):
        # Reject incompatible shapes even if the sample would be in bounds.
        for depth in (None, np.zeros((9, 7)), np.ones((7, 9, 1)), np.ones((7, 9), bool)):
            # Test missing, transposed, multichannel and flag maps.
            self.depth = depth
            # Substitute the invalid grid.
            self.assertFalse(self.measure().depth_valid)
            # A valid depth channel is mandatory.

    def test_wrong_rgb(self):
        # Reject a color frame from another resolution.
        self.rgb = np.zeros((8, 9, 3), np.uint8)
        # Use one additional row.
        self.assertFalse(self.measure().depth_valid)
        # The calibrated grids must match.

    def test_registration(self):
        # Equal array dimensions do not prove optical alignment.
        for flag in (False, None, "true", 1):
            # Require a genuine positive declaration.
            self.meta["aligned"] = flag
            # Simulate missing or incorrect registration metadata.
            self.assertFalse(self.measure().depth_valid)
            # Reject every unconfirmed pair.

    def test_units_and_kind(self):
        # Do not interpret radial distance or guessed units as Z.
        for key, value in (("unit", "cm"), ("unit", None), ("kind", "distance_to_camera"), ("kind", None)):
            # Check each field independently.
            meta = self.meta.copy()
            # Preserve the other valid fields.
            meta[key] = value
            # Inject a single contract error.
            result = localize_ball(self.ball, self.rgb, self.depth, self.camera, **meta)
            # Try the complete pipeline.
            self.assertFalse(result.depth_valid)
            # Reject unsupported units or depth definitions.

    def test_millimeters(self):
        # Check unit conversion with an unsigned integer depth map.
        meters = self.measure().camera_position
        # Save the two-meter reference.
        self.meta["unit"] = "mm"
        # Declare millimeter samples.
        self.depth = np.full((7, 9), 2000, np.uint16)
        # Represent the same plane in millimeters.
        np.testing.assert_allclose(self.measure().camera_position, meters)
        # Both measurements must match.

    def test_bounds(self):
        # Check bounds before and after rounding.
        for x, y in ((-0.1, 2), (9, 2), (2, -1), (2, 7), (8.9, 2), (np.nan, 1), (1, np.inf)):
            # Include fractional and undefined coordinates.
            self.ball.x, self.ball.y = x, y
            # Move the test detection.
            self.assertFalse(self.measure().depth_valid)
            # Prevent wraparound indexing.

    def test_identity(self):
        # Preserve positions when the two frames coincide explicitly.
        np.testing.assert_allclose(transform_point([1, 2, 3], np.eye(4)), [1, 2, 3])
        # An explicit identity is a valid calibration.

    def test_translation(self):
        # Check the homogeneous translation column.
        matrix = np.eye(4)
        # Start with aligned axes.
        matrix[:3, 3] = [2, 3, -1]
        # Move the origin in meters.
        np.testing.assert_allclose(transform_point([1, 2, 3], matrix), [3, 5, 2])
        # Add the source and translation once.

    def test_rotation(self):
        # Rotate by ninety degrees about the positive Z axis.
        matrix = [[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
        # Use column vectors.
        np.testing.assert_allclose(transform_point([1, 2, 3], matrix), [-2, 1, 3])
        # Verify rotation direction.

    def test_world_and_base(self):
        # Distinguish two independently calibrated destinations.
        pose = np.diag([1., -1., -1., 1.])
        # Convert optical axes to a downward USD camera.
        pose[:3, 3] = [1, 2, 3]
        # Move the camera above the synthetic scene.
        self.meta.update(camera_to_world=pose, camera_to_base=np.eye(4))
        # Supply distinct calibrations.
        result = self.measure()
        # Use a single depth sample.
        np.testing.assert_allclose(result.world_position, [1.5, 2.5, 1])
        # Check signs and translation together.
        np.testing.assert_allclose(result.base_position, result.camera_position)
        # Keep robot coordinates independent of world coordinates.

    def test_invalid_transforms(self):
        # Reject missing, malformed, scaled and reflected transforms.
        for matrix in (None, [], np.eye(3), np.zeros((4, 4)), np.eye(4)*np.nan, np.diag([-1, 1, 1, 1]), np.diag([2, 1, 1, 1])):
            # Try invalid extrinsics.
            self.meta["camera_to_world"] = matrix
            # Keep the camera calibration valid.
            result = self.measure()
            # Read a valid camera point despite bad external calibration.
            self.assertTrue(result.depth_valid)
            # Depth validity is separate from the world pose.
            self.assertIsNone(result.world_position)
            # Do not fabricate a world point.
            self.assertIsNone(result.base_position)
            # Do not infer a robot base.

    def test_ball_preserved(self):
        # Verify this module cannot turn a surface into a physical center.
        original = vars(self.ball).copy()
        # Save all existing fields.
        result = self.measure()
        # Create a separate localization record.
        self.assertIs(result.ball, self.ball)
        # Retain the original object.
        self.assertEqual(vars(self.ball), original)
        # Keep mass, color and pixel measurements unchanged.
        self.assertEqual(result.measurement_type, "visible_surface")
        # Identify what was measured.

    def test_selection(self):
        # Use two red balls at distinct depths.
        other = Ball("red", 5, None, 4, 3)
        # Make a larger apparent target.
        self.depth[3, 4] = 1.25
        # Give this detection its own sample.
        balls = [self.ball, other]
        # Preserve both same-color objects.
        result = localize_target(balls, "red", "largest", self.rgb, self.depth, self.camera, **self.meta)
        # Select before reading depth.
        self.assertIs(result.ball, other)
        # Pick the larger apparent disk.
        np.testing.assert_allclose(result.camera_position, [0, 0, 1.25])
        # Use the chosen center's depth.
        self.assertIsNone(localize_target(balls, "red", None, self.rgb, self.depth, self.camera, **self.meta))
        # Do not localize an ambiguous target.
        self.assertIsNone(localize_target(balls, "blue", None, self.rgb, self.depth, self.camera, **self.meta))
        # Do not localize a missing color.
