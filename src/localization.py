from numbers import Real
# Check numeric inputs without accepting arbitrary strings.
import numpy as np
# Use small vectors and matrices for camera geometry.
from src.decision_making import select_target_ball
# Keep the Phase 5 selection policy unchanged.


def finite_number(value):
    # Accept finite scalar measurements and reject boolean flags.
    return isinstance(value, Real) and not isinstance(value, bool) and np.isfinite(value)
    # Zero and negative values still need a separate physical check.


class CameraIntrinsics:
    # Describe one rectified pinhole image at its calibrated resolution.
    def __init__(self, fx, fy, cx, cy, width, height):
        # Require actual calibration or explicitly specified simulation values.
        for size in (width, height):
            # Check both image dimensions before using them as limits.
            if not isinstance(size, (int, np.integer)) or isinstance(size, bool) or size <= 0:
                # Require a positive integer number of pixels.
                raise ValueError("Invalid image dimensions.")
                # Avoid guessing the sensor resolution.
        for value in (fx, fy, cx, cy):
            # Validate the four calibrated pixel parameters.
            if not finite_number(value):
                # Reject missing or nonfinite calibration.
                raise ValueError("Invalid camera intrinsics.")
                # Stop before a division can create invalid points.
        if fx <= 0 or fy <= 0:
            # Focal lengths must be positive in this convention.
            raise ValueError("Focal lengths must be positive.")
            # Reject a degenerate camera.
        self.fx = float(fx)
        # Horizontal focal length in pixels converts a column offset into a ray slope.
        self.fy = float(fy)
        # Vertical focal length in pixels converts a row offset into a ray slope.
        self.cx = float(cx)
        # Column where the optical axis meets the image.
        self.cy = float(cy)
        # Row where the optical axis meets the image.
        self.width = width
        # Number of calibrated columns.
        self.height = height
        # Number of calibrated rows.


class Ball3D:
    # Store a measurement separately so the original Ball still uses pixels.
    def __init__(self, ball):
        # Start with an unmeasured detection.
        self.ball = ball
        # Keep the original object including its unknown mass.
        self.pixel = None
        # Record the actual depth sample after rounding.
        self.camera_position = None
        # The optical frame moves with the camera.
        self.world_position = None
        # The world frame stays fixed in the scene.
        self.base_position = None
        # The robot base has its own origin and requires a separate calibration.
        self.depth_valid = False
        # Missing depth must never turn into a zero position.
        self.measurement_type = None
        # A valid measurement describes a visible surface only.


def inside(u, v, camera):
    # The upper-left pixel is (0, 0), columns go right and rows go down.
    if not finite_number(u) or not finite_number(v):
        # Reject invalid detector coordinates before rounding.
        return False
        # No pixel can be sampled.
    return 0 <= u < camera.width and 0 <= v < camera.height
    # Use the calibrated image limits.


def pixel_to_camera(u, v, z_m, camera):
    # Back-project a rectified pixel with optical Z in meters.
    if not inside(u, v, camera) or not finite_number(z_m) or z_m <= 0:
        # A radial distance cannot be substituted for optical depth.
        return None
        # Reject absent, invalid or behind-camera points.
    z = float(z_m)
    # Positive Z points forward along the OpenCV optical axis.
    x = (float(u) - camera.cx) * z / camera.fx
    # Subtract the principal column and scale by Z over fx to obtain meters right.
    y = (float(v) - camera.cy) * z / camera.fy
    # Subtract the principal row and scale by Z over fy to obtain meters down.
    point = np.array([x, y, z])
    # Keep camera coordinates in X, Y, Z order.
    return point if np.isfinite(point).all() else None
    # Never return an overflowed vector.


def transform_point(point, matrix):
    # Map a camera point to a specified destination with a rigid 4 by 4 transform.
    if point is None or matrix is None:
        # A missing calibration does not imply identical origins.
        return None
        # Leave the destination unknown.
    try:
        # Allow plain numeric lists as well as arrays.
        transform = np.asarray(matrix)
        # Read the destination-from-camera matrix.
        xyz = np.asarray(point)
        # Read the metric source point.
    except (TypeError, ValueError):
        # Reject ragged rows.
        return None
        # Do not invent a transform.
    if transform.shape != (4, 4) or xyz.shape != (3,):
        # Require homogeneous matrix and three Cartesian values.
        return None
        # Reject wrong dimensions.
    for values in (transform, xyz):
        # Check both arrays before arithmetic.
        if values.dtype.kind not in "iuf" or not np.isfinite(values).all():
            # Reject strings, flags, complex and nonfinite numbers.
            return None
            # The destination cannot be trusted.
    transform = transform.astype(float)
    # Use floating point for the rotation checks.
    if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-7, rtol=0):
        # A rigid transform preserves the homogeneous coordinate.
        return None
        # Reject projective matrices.
    rotation = transform[:3, :3]
    # The first three columns define the rotated axes.
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5, rtol=0):
        # Check unit axes and perpendicularity.
        return None
        # Reject scaling and shear.
    if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5, rtol=0):
        # Require a proper rotation.
        return None
        # Reject a reflected frame.
    result = transform @ np.append(xyz, 1.0)
    # The final one adds the translation in meters to the rotated point.
    return result[:3] if np.isfinite(result).all() else None
    # Return three finite destination coordinates.


def localize_ball(ball, rgb, depth, camera, *, unit=None, kind=None, aligned=False, camera_to_world=None, camera_to_base=None):
    # Sample one selected ball only when the image pair has a known registration.
    result = Ball3D(ball)
    # Keep a detection even if its measurement fails.
    if ball is None or aligned is not True or kind != "distance_to_image_plane":
        # Require explicit registration and optical Z semantics.
        return result
        # Never infer registration from matching dimensions alone.
    if unit not in ("m", "mm") or not isinstance(camera, CameraIntrinsics):
        # Accept only declared metric units and a calibrated camera.
        return result
        # Unknown units are unsafe to convert.
    shape = (camera.height, camera.width)
    # NumPy indexes images by row and then column.
    if not isinstance(rgb, np.ndarray) or rgb.shape != shape + (3,) or rgb.dtype != np.uint8:
        # Check the color grid used by the detector.
        return result
        # Do not rescale mismatched coordinates silently.
    if not isinstance(depth, np.ndarray) or depth.shape != shape or depth.dtype.kind not in "iuf":
        # Require a single numeric depth channel on the same grid.
        return result
        # Stop before reading an invalid map.
    if not inside(ball.x, ball.y, camera):
        # Check the floating point center before rounding.
        return result
        # Negative fractions must not become valid zero coordinates.
    u, v = round(float(ball.x)), round(float(ball.y))
    # Use the nearest integer pixel for both the ray and its depth.
    if not inside(u, v, camera):
        # Rounding can cross the right or bottom edge.
        return result
        # Avoid sampling a different ray at the border.
    result.pixel = (u, v)
    # Retain the exact sample for independent validation.
    z_m = float(depth[v, u])
    # Read only this visible surface sample without filling holes.
    if unit == "mm":
        # Convert millimeters once at the input boundary.
        z_m /= 1000.0
        # All later coordinates and translations use meters.
    point = pixel_to_camera(u, v, z_m, camera)
    # Recover the sampled surface in the optical frame.
    if point is None:
        # Do not substitute a ball center or a nearby background point.
        return result
        # Keep all positions unknown.
    result.depth_valid = True
    # The measured optical depth is valid for this pixel.
    result.measurement_type = "visible_surface"
    # This sample is neither a sphere center nor a grasp pose.
    result.camera_position = point
    # Keep the measurement even if extrinsics are unavailable.
    result.world_position = transform_point(point, camera_to_world)
    # Map the point into the fixed scene only when calibrated.
    result.base_position = transform_point(point, camera_to_base)
    # Map independently into the robot base only when calibrated.
    return result
    # Return measurements without changing the original Ball.


def localize_target(balls, color, size, rgb, depth, camera, **metadata):
    # Connect either detector to Phase 5 and then depth lookup.
    target = select_target_ball(balls, color, size)
    # Choose by color and apparent pixel size before reading depth.
    if target is None:
        # An absent or ambiguous target must remain unselected.
        return None
        # Never guess an object to localize.
    return localize_ball(target, rgb, depth, camera, **metadata)
    # Expose a separate result for the chosen Ball.
