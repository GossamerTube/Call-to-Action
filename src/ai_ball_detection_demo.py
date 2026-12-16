import argparse
# Read manual camera and target options.
from functools import partial
# Bind the model once to the existing frame callback.
import cv2
# Draw target markers and handle OpenCV errors.
from src.ai_ball_detection import balls_from_mask, predict_mask
# Separate learned labels from geometric measurements.
from src.ball_model import MODEL_PATH, load_model
# Load one trained checkpoint before opening a camera.
from src.ball_detection import draw_detections
# Reuse the center, color and pixel radius overlay.
from src.camera import show_live_camera
# Reuse the existing Q key and camera cleanup.
from src.decision_making import SIZE_PREFERENCES, SUPPORTED_COLORS, select_target_ball
# Keep Phase 5 rules unchanged.
from src.decision_making_demo import draw_text
# Use readable outlined labels.
from src.synthetic_dataset import CLASSES
# Check the predicted center class before reporting confidence.


def annotate_frame(frame, model, color, size, confidence, min_area):
    # Process exactly one camera frame.
    mask, scores = predict_mask(frame, model, confidence)
    # Predict fresh pixel labels and probabilities.
    perceived_balls = balls_from_mask(mask, min_area)
    # Measure connected regions in original pixels.
    selected = select_target_ball(perceived_balls, color, size)
    # Let Phase 5 decide without persisting an old target.
    output = draw_detections(frame, perceived_balls)
    # Draw every ball on a copy of the input.
    for ball in perceived_balls:
        # Add the center coordinates and optional center confidence.
        x, y = round(ball.x), round(ball.y)
        # Use integer pixel positions for drawing.
        label = f"({x},{y})"
        # Report image coordinates rather than robot coordinates.
        if CLASSES[mask[y, x]] == ball.color:
            # Only show the score when the center belongs to this class.
            label += f" center {scores[y, x]:.0%}"
            # This probability refers to a single pixel.
        draw_text(output, label, (max(0, x-45), min(output.shape[0]-3, y+round(ball.radius)+18)), (255, 255, 255))
        # Place the coordinates below the ball.
        if ball is selected:
            # Only an unambiguous selection receives the marker.
            cv2.circle(output, (x, y), round(ball.radius)+4, (0, 255, 255), 3)
            # Highlight the chosen object.
            draw_text(output, "TARGET", (max(0, x-30), y+5), (0, 255, 255))
            # Label the current target in yellow.
    return output
    # Return the annotated frame to the shared camera loop.


def main():
    # Start the live preview only on a manual request.
    parser = argparse.ArgumentParser(description="Live CNN ball detection. Press Q to quit.")
    # Provide camera instructions.
    parser.add_argument("--model", default=MODEL_PATH)
    # Allow a different trained checkpoint.
    parser.add_argument("--index", type=int, default=0)
    # Select the camera device.
    parser.add_argument("--color", choices=SUPPORTED_COLORS, required=True)
    # Validate the target color.
    parser.add_argument("--size", choices=SIZE_PREFERENCES)
    # Select the smallest or largest matching ball.
    parser.add_argument("--confidence", type=float, default=0.70)
    # Set the minimum pixel confidence.
    parser.add_argument("--min-area", type=float, default=80)
    # Set the minimum original contour area.
    args = parser.parse_args()
    # Read options before touching hardware.
    if not 0 < args.confidence <= 1 or not 0 < args.min_area < float("inf"):
        # Validate thresholds before opening the camera.
        parser.error("Use confidence in (0, 1] and a positive finite area.")
        # Describe valid inputs.
    try:
        # Handle missing files and camera failures clearly.
        model = load_model(args.model)
        # Load weights once outside the frame loop.
        process = partial(annotate_frame, model=model, color=args.color, size=args.size, confidence=args.confidence, min_area=args.min_area)
        # Bind the same trained model to every frame.
        show_live_camera(args.index, frame_processor=process)
        # Let the existing loop release resources on Q or failure.
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        # Catch file and device errors.
        raise SystemExit(str(error))
        # Show a short message instead of a traceback.


if __name__ == "__main__":
    # Do not open a camera on import.
    main()
    # Run the manual demo.
