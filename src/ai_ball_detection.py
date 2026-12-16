import cv2
# Resize camera frames and measure connected shapes.
import numpy as np
# Validate arrays and group class labels.
import torch
# Run the learned pixel classifier.
from src.ball import Ball
# Return the same objects as the classical detector.
from src.synthetic_dataset import CLASSES, image_tensor
# Reuse training colors and normalization.


def predict_mask(frame, model, confidence=0.70):
    # Predict a class and confidence map at the original image size.
    if not 0 < confidence <= 1:
        # Reject invalid probability thresholds.
        raise ValueError("Confidence must be in (0, 1].")
        # Explain the allowed range.
    if not isinstance(frame, np.ndarray) or frame.size == 0:
        # Reject missing or empty images.
        return None, None
        # No valid prediction is available.
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        # Require a three-channel byte image.
        return None, None
        # Reject grayscale, alpha and floating point inputs.
    height, width = frame.shape[:2]
    # Remember original pixel coordinates.
    scale = min(1.0, 192 / max(height, width))
    # Bound live inference cost while preserving aspect ratio.
    size = (round(width * scale), round(height * scale))
    # OpenCV expects width before height.
    if min(size) < 4:
        # Two pooling layers need at least four pixels per axis.
        return None, None
        # Avoid predicting on an unusably narrow frame.
    if scale < 1:
        # Leave small training-sized scenes unchanged.
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        # Reduce large images without stretching circles.
    device = next(model.parameters()).device
    # Use the device already selected at load time.
    with torch.inference_mode():
        # Disable gradient bookkeeping for predictions.
        inputs = image_tensor(frame).unsqueeze(0).to(device)
        # Add a batch dimension to one RGB tensor.
        logits = model(inputs)
        # The CNN alone produces the four learned pixel scores.
        if tuple(logits.shape) != (1, 4, size[1], size[0]):
            # Reject mismatched output grids.
            return None, None
            # Do not invent coordinates for an invalid prediction.
        scores, labels = logits.softmax(dim=1).max(dim=1)
        # Find the most probable class and its probability per pixel.
        mask = labels[0].byte().cpu().numpy()
        # Copy class indices to OpenCV memory.
        scores = scores[0].cpu().numpy()
        # Keep the winning probability for filtering and display.
    if not np.isfinite(scores).all():
        # Reject undefined model outputs.
        return None, None
        # Prevent nonfinite values from forming objects.
    mask[scores < confidence] = 0
    # Assign uncertain pixels to background.
    if scale < 1:
        # Restore camera coordinates before measuring any contour.
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        # Keep integer labels intact.
        scores = cv2.resize(scores, (width, height), interpolation=cv2.INTER_NEAREST)
        # Map confidence values to the same original pixels.
    return mask, scores
    # Pass the learned mask to geometric post-processing.


def balls_from_mask(mask, min_area=80):
    # Turn each separate round region into one Ball using classical geometry.
    perceived_balls = []
    # Start a new list for the current frame.
    if not isinstance(mask, np.ndarray) or mask.ndim != 2 or not mask.size or mask.dtype != np.uint8:
        # Require a valid class map.
        return perceived_balls
        # Skip missing or malformed predictions.
    if mask.max() >= len(CLASSES) or not np.isfinite(min_area) or min_area <= 0:
        # Reject unknown classes and invalid area thresholds.
        return perceived_balls
        # Avoid extracting unreliable measurements.
    for label in range(1, len(CLASSES)):
        # Process the three ball classes separately.
        binary = (mask == label).astype(np.uint8)
        # Isolate one class without using any image colors.
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # Separate disconnected objects of the same color.
        for contour in contours:
            # Measure each candidate on the original pixel grid.
            area = cv2.contourArea(contour)
            # Measure contour area in square pixels.
            if area < min_area:
                # Reject small noise components.
                continue
                # Move to the next candidate.
            (x, y), radius = cv2.minEnclosingCircle(contour)
            # Estimate center and pixel radius geometrically.
            if radius <= 0 or area < 0.76 * np.pi * radius ** 2:
                # Reject elongated regions that poorly fill their enclosing disk.
                continue
                # Do not report a non-round shape as a ball.
            perceived_balls.append(Ball(CLASSES[label], radius, None, x, y))
            # Preserve unknown mass and use image coordinates.
    return perceived_balls
    # Return a list accepted by Phase 5.


def detect_balls_ai(frame, model, confidence=0.70, min_area=80):
    # Offer the same Ball list interface as the OpenCV baseline.
    mask, _ = predict_mask(frame, model, confidence)
    # Learn the pixel labels before using geometry.
    return balls_from_mask(mask, min_area)
    # Convert the learned regions to objects.
