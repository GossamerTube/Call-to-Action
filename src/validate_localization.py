import csv
# Save each independent surface comparison in a readable table.
import json
# Read the separate reference geometry only in this evaluation script.
import math
# Calculate the known scene rays and their sphere intersections.
import numpy as np
# Use vectors in world meters.
from src.ball_model import load_model
# Restore the Phase 6 network once.
from src.localization import localize_ball, localize_target
# Use the actual sensor pipeline for every sample.
from src.localization_demo import FOLDER, read_snapshot, detect_rgb
# Keep the sensor reader independent of ground truth.


def reference_hit(pixel, origin, degrees, reference):
    # Find the front surface on the same pixel ray with independent scene parameters.
    u, v = pixel
    # Use the exact sample taken by the localizer.
    right = (u - reference["width"] / 2) / reference["focal_px"]
    # Compute a horizontal ray slope from the designed lens ratio.
    up = (reference["height"] / 2 - v) / reference["focal_px"]
    # Flip image rows for the downward USD view.
    angle = math.radians(degrees)
    # Read the commanded camera yaw instead of the measured transform.
    c, s = math.cos(angle), math.sin(angle)
    # Rotate the ray about the stage Z axis.
    ray = np.array([c * right - s * up, s * right + c * up, -1.0])
    # Point downward in the world with the known yaw.
    ray /= np.linalg.norm(ray)
    # Use a unit ray so the intersection parameter is a distance.
    nearest = float("inf")
    # Search for the nearest visible sphere.
    hit = None
    # An unmatched detection has no reference surface.
    for name, color, center, radius in reference["objects"]:
        # Inspect only the known ideal spheres after detection.
        offset = np.array(center) - origin
        # Measure from the reference camera to the sphere center.
        along = np.dot(offset, ray)
        # Project the offset onto the ray.
        squared = radius ** 2 - (np.dot(offset, offset) - along ** 2)
        # Use the perpendicular distance to find the half-chord squared.
        if squared < 0:
            # No intersection exists outside the sphere.
            continue
            # Ignore this object.
        distance = along - math.sqrt(squared)
        # Use the front intersection rather than the center or back surface.
        if 0 < distance < nearest:
            # Choose the closest positive hit.
            nearest = distance
            # Prevent a hidden sphere from taking precedence.
            hit = (name, color, origin + distance * ray)
            # Return the true ideal surface at this ray.
    return hit
    # Keep the reference entirely outside localization.


def validate():
    # Evaluate every detected surface and list any missing objects.
    reference = json.loads((FOLDER / "reference.json").read_text(encoding="utf-8"))
    # Load known geometry for comparison only.
    cnn = load_model()
    # Use the saved network without further training.
    errors = {"opencv": [], "cnn": []}
    # Collect only matched errors while also reporting failures.
    rows = []
    # Keep an audit trail for each object and view.
    for view, origin, yaw in reference["poses"]:
        # Compare both camera positions.
        rgb, depth, camera, meta = read_snapshot(FOLDER / (view + ".npz"))
        # Load the independent rendered sensor data.
        for method, model in (("opencv", None), ("cnn", cnn)):
            # Run identical inputs through both detectors.
            balls = detect_rgb(rgb, model)
            # Detect from RGB alone.
            found = set()
            # Allow each sphere to be counted only once.
            for ball in balls:
                # Retain every detection in the report.
                result = localize_ball(ball, rgb, depth, camera, **meta)
                # Back-project without any ground truth input.
                row = dict(view=view, detector=method, object="", color=ball.color, pixel=result.pixel, world_m="", reference_m="", error_mm="", status="unmatched")
                # Start with an unscored row.
                rows.append(row)
                # Do not drop invalid samples from the output.
                if result.world_position is None:
                    # Detect invalid depth or missing calibration.
                    row["status"] = "invalid"
                    # Mark it separately from a missed object.
                    continue
                    # No error can be computed without a world point.
                row["world_m"] = result.world_position.tolist()
                # Record the estimated coordinates in meters.
                hit = reference_hit(result.pixel, np.array(origin), yaw, reference)
                # Only now query the reference surface.
                if hit is None:
                    # The selected pixel may hit the background.
                    continue
                    # Keep this detection as unmatched.
                name, color, surface = hit
                # Use the nearest ideal sphere surface.
                row.update(object=name, reference_m=surface.tolist())
                # Save the exact comparison point.
                if color != ball.color or name in found:
                    # Identify wrong colors and duplicates.
                    continue
                    # Do not give a duplicate a second score.
                found.add(name)
                # Record a unique match.
                error = float(np.linalg.norm(result.world_position - surface) * 1000)
                # Measure the world-space Euclidean discrepancy in millimeters.
                errors[method].append(error)
                # Include each matched point once.
                row.update(error_mm=error, status="matched")
                # Provide the unrounded measurement in the CSV.
            for name, color, center, radius in reference["objects"]:
                # Account for every sphere missing from the results.
                if name not in found:
                    # A failed detection cannot have zero localization error.
                    rows.append(dict(view=view, detector=method, object=name, color=color, status="missed"))
                    # Keep misses visible with blank measurements.
            target = localize_target(balls, "red", "largest", rgb, depth, camera, **meta)
            # Check Phase 5 selection on real simulated images.
            if target is not None and target.depth_valid:
                # Inject an invalid sample only into a separate copy.
                damaged = depth.copy()
                # Preserve the original sensor data.
                u, v = target.pixel
                # Find the exact selected pixel.
                damaged[v, u] = np.nan
                # Simulate a missing depth return.
                invalid = localize_target(balls, "red", "largest", rgb, damaged, camera, **meta)
                # Repeat the same selection with the damaged map.
                if invalid.depth_valid or invalid.camera_position is not None or invalid.world_position is not None:
                    # Require no fabricated points.
                    raise RuntimeError("Invalid depth produced coordinates.")
                    # Surface a regression immediately.
                print(view, method, "largest red", target.pixel, "injected NaN rejected")
                # Separate the artificial invalid sample from rendered data.
    with (FOLDER / "validation.csv").open("w", encoding="utf-8", newline="") as output:
        # Persist individual errors and failures.
        writer = csv.DictWriter(output, fieldnames=["view", "detector", "object", "color", "pixel", "world_m", "reference_m", "error_mm", "status"])
        # Keep explicit units.
        writer.writeheader()
        # Name each output column.
        writer.writerows(rows)
        # Include missed and unmatched objects.
    for method, values in errors.items():
        # Report the coverage together with the conditional error.
        print(method, len(values), "of", len(reference["poses"]) * len(reference["objects"]), "matched")
        # Expose the full denominator.
        if values:
            # Avoid reporting a mean with no valid samples.
            print("Mean and max mm", np.mean(values), max(values))
            # Summarize discrepancies without hiding the largest one.


if __name__ == "__main__":
    # Keep validation separate from importing the localization API.
    validate()
    # Run the independent evaluation.
