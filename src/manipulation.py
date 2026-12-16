import numpy as np
# Use the same geometry checks in both Python environments.

STAGES = ("HOME", "DETECT", "SELECT", "LOCALIZE", "APPROACH", "DESCEND", "GRASP", "LIFT", "TRANSFER", "PLACE", "RETREAT")
# Keep the successful control order explicit.
DROP = (0.46, -0.18)
# Define the center of the marked destination in base meters.

def check_stage(previous, current):
    # Reject skipped or repeated actions.
    expected = 0 if previous is None else STAGES.index(previous) + 1
    # Find the next legal step.
    if expected >= len(STAGES) or current != STAGES[expected]:
        # Stop on an invalid transition.
        raise ValueError("Unsafe control sequence")
        # Prevent motion after an incomplete step.

def check_target(center, radius):
    # Check a measured sphere before solving for the arm.
    point = np.asarray(center, dtype=float)
    # Read the center in base meters.
    if point.shape != (3,) or not np.isfinite(point).all():
        # Reject missing or nonfinite coordinates.
        raise ValueError("Invalid 3D center")
        # Never command a guessed position.
    if not 0.020 <= radius <= 0.035:
        # Reserve space inside the 80 mm opening.
        raise ValueError("Unsafe gripper opening")
        # Keep the fingers clear of the table and sphere.
    x, y, z = point
    # Separate horizontal reach and contact height.
    if not (0.30 <= x <= 0.60 and -0.06 <= y <= 0.25 and np.hypot(x, y) <= 0.63):
        # Restrict picking to the clear table area.
        raise ValueError("Outside picking area")
        # Exclude the base and destination rims.
    if abs(z - radius) > 0.002:
        # Require a sphere resting on the calibrated table.
        raise ValueError("Inconsistent table height")
        # Reject a surface point or an elevated object.
    return point
    # Use the measured center for the contact pads.

def check_joints(solution, limits, solved):
    # Validate each IK result before sending it.
    joints = np.asarray(solution, dtype=float)
    # Use only the seven arm joints.
    if not solved or joints.shape != (7,) or not np.isfinite(joints).all():
        # Detect invalid or failed solutions.
        raise ValueError("IK failed")
        # Keep the previous safe position.
    if np.any(joints < limits[:, 0]) or np.any(joints > limits[:, 1]):
        # Enforce the imported joint ranges.
        raise ValueError("Joint limit exceeded")
        # Stop before issuing a bad command.
    return joints
    # Return the verified joint positions.

def sphere_center(ball, depth, camera):
    # Fit a physical sphere to a patch of visible RGB-D surface.
    v, u = np.ogrid[:camera.height, :camera.width]
    # Address the registered depth pixels.
    inside = (u-ball.x)**2 + (v-ball.y)**2 < (0.68*ball.radius)**2
    # Avoid silhouette pixels that can see the table.
    rows, cols = np.nonzero(inside & np.isfinite(depth) & (depth > 0))
    # Keep usable optical depths.
    if len(rows) < 60 or len(rows) < 0.85 * inside.sum():
        # Require dense coverage.
        raise ValueError("Insufficient depth")
        # Stop when the patch is incomplete.
    z = depth[rows, cols].astype(float)
    # Measure optical distance in meters.
    x = (cols-camera.cx) * z / camera.fx
    # Back project horizontal offsets.
    y = (rows-camera.cy) * z / camera.fy
    # Back project vertical offsets.
    points = np.column_stack((x, y, z))
    # Collect the visible 3D surface.
    matrix = np.column_stack((2*points, np.ones(len(z))))
    # Expand the sphere equation into a linear system.
    values = np.sum(points**2, axis=1)
    # Compute squared distances to the camera.
    fit, errors, rank, singular = np.linalg.lstsq(matrix, values, rcond=None)
    # Find the common center using all samples.
    center = fit[:3]
    # Read the fitted optical center.
    distances = np.linalg.norm(points-center, axis=1)
    # Measure the physical radii independently of pixel size.
    if rank != 4 or distances.std() > 0.0007 or center[2] <= np.median(z):
        # Reject flat, mixed or reversed surface patches.
        raise ValueError("Invalid sphere fit")
        # Require a consistent sphere before grasping.
    return center, float(distances.mean())
    # Return metric center and radius separately.

def coordinates(optical, camera_to_world, base_to_world):
    # Check both paths into the robot frame.
    from src.localization import transform_point
    # Reuse Phase 7 rigid transform validation.
    world = transform_point(optical, camera_to_world)
    # Map the optical point into world meters.
    if world is None or transform_point([0, 0, 0], base_to_world) is None:
        # Check both calibrations before inversion.
        raise ValueError("Invalid calibration")
        # Stop when the frames cannot be related.
    base = transform_point(world, np.linalg.inv(base_to_world))
    # Move the point from world into the base frame.
    if base is None or not np.allclose(transform_point(base, base_to_world), world, atol=1e-6):
        # Check the round trip.
        raise ValueError("Base transform mismatch")
        # Prevent mixed frame commands.
    return world, base
    # Keep the two coordinate systems explicit.

def measure(folder, color, size):
    # Run perception only in the project virtual environment.
    from src.localization_demo import read_snapshot, detect_rgb
    # Reuse both Phase 7 detection paths.
    from src.localization import localize_target
    # Reuse the original decision and surface measurement.
    from src.ball_model import load_model
    # Load our trained Phase 6 network.
    rgb, depth, camera, meta = read_snapshot(folder / "snapshot.npz")
    # Open the current trial's calibrated frame.
    baseline = detect_rgb(rgb)
    # Keep OpenCV as an independent comparison.
    balls = detect_rgb(rgb[40:520, 240:720], load_model())
    # Keep small objects visible when the CNN downsamples the pick area.
    for ball in balls:
        # Restore the original camera coordinates for depth lookup.
        ball.x += 240
        # Undo the horizontal crop.
        ball.y += 40
        # Undo the vertical crop.
    print("P8 DETECT", len(baseline), "OpenCV", [(b.color, round(b.radius, 1)) for b in balls], flush=True)
    # Log the image measurements.
    if len(balls) != 4:
        # Require the full workbench before checking clearance.
        raise ValueError("Incomplete CNN detection")
        # Stop when nearby obstacles may be missing.
    meta["camera_to_base"] = meta["camera_to_world"]
    # The simulator checks the coincident base and world frames.
    target = localize_target(balls, color, size, rgb, depth, camera, **meta)
    # Choose the original Ball and sample its visible surface.
    if target is None or not target.depth_valid or target.base_position is None:
        # Require an unambiguous measured surface.
        raise ValueError("No unique localized target")
        # Do not plan from an unknown object.
    chosen = target.ball
    # Keep the original pixel measurement unchanged.
    print("P8 SELECT", chosen.color, size, target.pixel, flush=True)
    # Expose the decision before fitting.
    optical, radius = sphere_center(chosen, depth, camera)
    # Recover geometry behind the visible patch.
    world, base = coordinates(optical, meta["camera_to_world"], np.eye(4))
    # Resolve the verified base coordinates.
    check_target(base, radius)
    # Check table height, opening and reach.
    if abs(np.linalg.norm(base-target.base_position)-radius) > 0.002:
        # Compare the independent Phase 7 surface with the fit.
        raise ValueError("Surface mismatch")
        # Reject an inconsistent grasp point.
    for ball in balls:
        # Check nearby obstacles and physical size ordering.
        if ball is chosen:
            # Skip the selected sphere.
            continue
            # Only other balls affect clearance.
        other, other_radius = sphere_center(ball, depth, camera)
        # Recover the other object's physical dimensions.
        if np.linalg.norm(other[:2]-optical[:2]) < 0.065 + other_radius:
            # Reserve the open finger envelope.
            raise ValueError("Finger clearance")
            # Avoid hitting an adjacent object.
        if ball.color == chosen.color:
            # Confirm the apparent size ordering in meters.
            difference = radius-other_radius if size == "largest" else other_radius-radius
            # Measure the winning margin.
            if difference < 0.001:
                # Refuse a physical tie or conflicting perspective.
                raise ValueError("Physical size mismatch")
                # Prevent a misleading pixel decision.
    return dict(color=chosen.color, size=size, pixel=list(target.pixel), radius_px=float(chosen.radius), surface=target.base_position.tolist(), optical=optical.tolist(), center=base.tolist(), radius=radius, cnn=len(balls), opencv=len(baseline))
    # Send measurements only to the controller.

if __name__ == "__main__":
    # Start a separate Python 3.12 perception process.
    import json
    # Transfer plain values between interpreters.
    import sys
    # Read the trial directory and request.
    from pathlib import Path
    # Handle the project output path.
    folder = Path(sys.argv[1])
    # Use this simulation's storage.
    result = measure(folder, sys.argv[2], sys.argv[3])
    # Measure the current scene.
    (folder / "target.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    # Write the validated target only on success.
