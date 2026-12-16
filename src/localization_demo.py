import argparse
# Choose a saved view and a detector without accessing hardware.
from pathlib import Path
# Keep snapshot files in one project folder.
import cv2
# Convert RGB to BGR and annotate the image.
import numpy as np
# Read numeric arrays without executing pickled objects.
from src.ball_detection import detect_balls
# Keep the original OpenCV detector independent of PyTorch.
from src.localization import CameraIntrinsics, localize_ball, localize_target
# Reuse calibrated geometry and the selection pipeline.

FOLDER = Path(__file__).resolve().parents[1] / "phase7"
# Read the export relative to this project.


def read_snapshot(path):
    # Load sensor information only, with no object coordinates.
    with np.load(path, allow_pickle=False) as data:
        # Close the archive once the arrays have been read.
        rgb = data["rgb"]
        # Keep the sensor's RGB channel order for the source frame.
        depth = data["depth"]
        # Read an aligned grid of optical depths.
        k = data["K"]
        # Read the actual four intrinsic values from the capture.
        if k.shape != (3, 3) or not np.allclose(k[2], [0, 0, 1]) or k[0, 1] != 0 or k[1, 0] != 0:
            # Only zero-skew rectified pinhole cameras are supported.
            raise ValueError("Invalid pinhole matrix.")
            # Avoid silently using the wrong projection.
        camera = CameraIntrinsics(k[0, 0], k[1, 1], k[0, 2], k[1, 2], data["width"].item(), data["height"].item())
        # Bind calibration to the exported image size.
        if rgb.shape != (camera.height, camera.width, 3) or rgb.dtype != np.uint8 or depth.shape != rgb.shape[:2]:
            # Compare both grids to the calibration.
            raise ValueError("RGB-D resolution or format mismatch.")
            # Do not resize an unregistered depth image.
        metadata = dict(unit=data["unit"].item(), kind=data["kind"].item(), aligned=data["aligned"].item())
        # Keep declarations explicit rather than assuming meters or alignment.
        if "camera_to_world" in data:
            # A camera-only snapshot can still be useful.
            metadata["camera_to_world"] = data["camera_to_world"]
            # Use the transform from this frame.
    return rgb, depth, camera, metadata
    # Pass only camera measurements to the detector and localizer.


def detect_rgb(rgb, model=None):
    # Offer the same snapshot to either Phase 4 or Phase 6.
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # Both existing detectors expect OpenCV BGR bytes.
    if model is None:
        # Use the classical detector without loading torch.
        return detect_balls(frame)
        # Return unmodified Ball objects.
    from src.ai_ball_detection import detect_balls_ai
    # Import the CNN path only when requested.
    return detect_balls_ai(frame, model)
    # Use the previously trained model without fine-tuning.


def coordinates(point):
    # Keep the units explicit when formatting a position.
    if point is None:
        # No valid depth or no destination transform.
        return "unavailable"
        # Never display zeros for missing measurements.
    return f"{point[0]:+.3f}   {point[1]:+.3f}   {point[2]:+.3f}"
    # Show signed X, Y and Z in meters.


def draw_snapshot(rgb, measurements, selected, title):
    # Add a readable measurement panel below the rendered frame.
    height, width = rgb.shape[:2]
    # Use the original pixel grid for every marker.
    panel = np.full((height + 128 + 36 * len(measurements), width, 3), (30, 23, 16), np.uint8)
    # Reserve one line per detection.
    panel[64:height+64] = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    # Leave the sensor frame unchanged in memory.
    white = (244, 241, 233)
    # Use bright text on the dark panel.
    accent = (191, 226, 82)
    # Use a turquoise highlight for the selected measurement.
    font = cv2.FONT_HERSHEY_SIMPLEX
    # Choose a built-in font for a dependency-free overlay.
    cv2.putText(panel, "RGB-D   /   " + title, (24, 40), font, 0.79, white, 2, cv2.LINE_AA)
    # Identify the detector and view.
    status = "NO UNIQUE TARGET"
    # Distinguish ambiguous selections from missing depth.
    if selected is not None:
        # Only a selected object can have a target measurement.
        status = "TARGET   /   " + selected.ball.color.upper()
        # Show the chosen class.
        if not selected.depth_valid:
            # Mark invalid readings without a substitute value.
            status += "   NO DEPTH"
            # Prevent a false impression of localization.
    cv2.putText(panel, status, (width-320, 40), font, 0.58, accent, 1, cv2.LINE_AA)
    # Display selection status independently of geometry.
    headers = [(24, "ID / COLOR"), (175, "PIXEL (u,v)"), (315, "CAMERA   X   Y   Z   / m"), (640, "WORLD   X   Y   Z   / m")]
    # Label both frames and units.
    for left, label in headers:
        # Align all table headers with their data.
        cv2.putText(panel, label, (left, height+98), font, 0.49, accent, 1, cv2.LINE_AA)
        # Keep numbers outside the scene.
    for index, result in enumerate(measurements, 1):
        # Match each visible identifier to a row.
        ball = result.ball
        # Use the unchanged pixel coordinates.
        x, y = round(ball.x), round(ball.y) + 64
        # Account for the header above the frame.
        chosen = selected is not None and ball is selected.ball
        # Match by object identity even for identical colors.
        ink = accent if chosen else white
        # Highlight only the selected object.
        cv2.circle(panel, (x, y), round(ball.radius)+5, ink, 3 if chosen else 1, cv2.LINE_AA)
        # Outline the detected disk.
        cv2.drawMarker(panel, (x, y), ink, cv2.MARKER_CROSS, 13, 2)
        # Mark the exact pixel used for depth.
        cv2.circle(panel, (x, y-round(ball.radius)-5), 14, (30, 23, 16), -1)
        # Give the number a contrasting background.
        cv2.putText(panel, str(index), (x-6, y-round(ball.radius)), font, 0.49, ink, 1, cv2.LINE_AA)
        # Connect the object to its measurement row.
        labels = [f"{index}   {ball.color.upper()}", str(result.pixel), coordinates(result.camera_position), coordinates(result.world_position)]
        # Keep unknown coordinates visible as text.
        for column, label in enumerate(labels):
            # Place every value in its own column.
            cv2.putText(panel, label, (headers[column][0], height+101+36*index), font, 0.56, ink, 1, cv2.LINE_AA)
            # Show pixel and metric positions together.
    return panel
    # Return a BGR image suitable for a local PNG.


def main():
    # Produce a visual report without opening a physical camera.
    parser = argparse.ArgumentParser(description="Localize visible surfaces from Isaac Sim NPZ snapshots.")
    # Expose manual selection options.
    parser.add_argument("--view", choices=["front", "moved"], default="front")
    # Pick a saved camera pose.
    parser.add_argument("--detector", choices=["opencv", "cnn"], default="opencv")
    # Choose which existing detector to run.
    parser.add_argument("--color", choices=["red", "green", "blue"], default="green")
    # Select the target color.
    parser.add_argument("--size", choices=["largest", "smallest"])
    # Compare apparent radii only when requested.
    args = parser.parse_args()
    # Parse terminal options.
    model = None
    # The OpenCV path needs no neural network.
    if args.detector == "cnn":
        # Load PyTorch only in the project environment.
        from src.ball_model import load_model
        # Import the Phase 6 loader.
        model = load_model()
        # Restore the trained weights once.
    rgb, depth, camera, metadata = read_snapshot(FOLDER / (args.view + ".npz"))
    # Load one registered pair.
    balls = detect_rgb(rgb, model)
    # Use only color pixels for object detection.
    target = localize_target(balls, args.color, args.size, rgb, depth, camera, **metadata)
    # Select the target before reading its depth.
    measurements = []
    # Collect other surface points for visualization only.
    for ball in balls:
        # Retain every detection, including invalid readings.
        measurements.append(localize_ball(ball, rgb, depth, camera, **metadata))
        # Read each separate surface for the display.
    title = args.detector.upper() + "   /   " + args.view.upper()
    # Identify the source of the overlay.
    panel = draw_snapshot(rgb, measurements, target, title)
    # Keep reference geometry out of the display.
    path = FOLDER / f"{args.view}_{args.detector}.png"
    # Separate views and detector reports.
    if not cv2.imwrite(str(path), panel):
        # Check that the output was saved.
        raise OSError(f"Cannot save {path}")
        # Report a missing or unwritable folder.
    print(path, len(balls), "detections")
    # Report the output even if selection was ambiguous.
    if target is not None:
        # Report the selected surface point explicitly.
        print(target.ball.color, target.pixel, "camera m", target.camera_position, "world m", target.world_position)
        # Do not label the result as a grasp pose.
    else:
        # A missing color or unresolved tie produces no position.
        print("No unique target.")
        # Explain why there is no target measurement.


if __name__ == "__main__":
    # Avoid loading a camera or a model on import.
    main()
    # Create the requested local demo image.
