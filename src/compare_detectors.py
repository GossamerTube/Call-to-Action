import argparse
# Choose the size of the held-out experiment.
import csv
# Write an auditable summary table.
import json
# Read the exact training seed and split sizes.
from math import hypot
# Measure Euclidean center error.
from time import perf_counter
# Measure elapsed wall time.
import torch
# Synchronize GPU work before reading the clock.
from src.ai_ball_detection import detect_balls_ai
# Run the learned detector with its default thresholds.
from src.ball_detection import detect_balls
# Use the original Phase 4 baseline without changes.
from src.ball_model import load_model
# Evaluate the saved checkpoint in inference mode.
from src.synthetic_dataset import make_split
# Generate the same scenes for both methods.
from src.train_ball_model import LOG_PATH
# Read the saved experiment configuration without training.


def match_objects(truth, predicted):
    # Match by geometry before examining the predicted colors.
    candidates = []
    # Collect plausible pairs from one frame.
    for i, real in enumerate(truth):
        # Keep the identity of each true disk.
        for j, guess in enumerate(predicted):
            # Check every prediction against this disk.
            distance = hypot(real.x - guess.x, real.y - guess.y)
            # Measure center error in pixels.
            error = abs(real.radius - guess.radius)
            # Measure absolute radius error.
            if distance <= real.radius / 2 and error <= real.radius / 2:
                # Require both errors to be within half the true radius.
                candidates.append((distance, error, i, j))
                # Prefer the closest center and break ties by radius and index.
    used_truth = set()
    # Track which objects are already paired.
    used_predictions = set()
    # Prevent a detection from earning credit twice.
    matches = []
    # Store the final one-to-one pairs.
    for distance, error, i, j in sorted(candidates):
        # Apply the same deterministic order to both methods.
        if i not in used_truth and j not in used_predictions:
            # Only accept a pair with two unused members.
            used_truth.add(i)
            # Reserve this ground truth object.
            used_predictions.add(j)
            # Reserve this prediction.
            matches.append((distance, error, truth[i].color == predicted[j].color))
            # Record both errors and whether the color is correct.
    return matches
    # Unmatched items remain in the full detection counts.


def evaluate(scenes, model=None):
    # Score every test image including empty scenes.
    gpu = model is not None and next(model.parameters()).is_cuda
    # Only the CUDA detector needs synchronization.
    actual = predicted = paired = correct = 0
    # Track all real, reported, geometrically paired and correct objects.
    negatives = false_on_empty = 0
    # Count false alarms on scenes with no balls.
    center = radius = seconds = 0.0
    # Accumulate localization errors and end-to-end inference time.
    for image, mask, truth in scenes:
        # Pass the identical raw BGR inputs to both methods.
        if gpu:
            # Finish earlier GPU work before starting the timer.
            torch.cuda.synchronize()
            # Exclude unrelated queued operations.
        start = perf_counter()
        # Include preprocessing and conversion to Ball objects.
        if model is None:
            # Select the original detector.
            balls = detect_balls(image)
            # Use unchanged HSV and contour parameters.
        else:
            # Run the learned segmentation detector.
            balls = detect_balls_ai(image, model)
            # Use confidence 0.70 and area 80.
        if gpu:
            # Wait for this frame's GPU work to finish.
            torch.cuda.synchronize()
            # Avoid timing just the asynchronous launch.
        seconds += perf_counter() - start
        # Stop before evaluation and drawing.
        actual += len(truth)
        # Retain all ground truth including misses.
        predicted += len(balls)
        # Retain all predictions including duplicates.
        if not truth:
            # Measure false positives on negative images separately.
            negatives += 1
            # Count this negative image once.
            false_on_empty += len(balls)
            # Count every false object in this scene.
        for distance, error, right_color in match_objects(truth, balls):
            # Score geometry even when the matched color is wrong.
            paired += 1
            # Count geometrically matched objects.
            correct += int(right_color)
            # Only the right color earns a true positive.
            center += distance
            # Sum center errors for matched pairs.
            radius += error
            # Sum radius errors for matched pairs.
    name = "OpenCV" if model is None else "CNN"
    # Label each result row.
    row = dict(method=name, frames=len(scenes), negatives=negatives, objects=actual, predictions=predicted, pairs=paired)
    # Expose the raw denominators.
    row.update(tp=correct, fp=predicted-correct, fn=actual-correct, negative_fp=false_on_empty)
    # A wrong color counts as both a false detection and a missed target.
    row["precision"] = correct / max(1, predicted)
    # Divide correct detections by all predictions.
    row["recall"] = correct / max(1, actual)
    # Divide correct detections by all real objects.
    row["f1"] = 2 * correct / max(1, predicted + actual)
    # Combine precision and recall with zero for no detections.
    row["color_accuracy"] = correct / paired if paired else None
    # Color accuracy is conditional on a geometric match.
    row["center_mae_px"] = center / paired if paired else None
    # Leave undefined errors blank if no match exists.
    row["radius_mae_px"] = radius / paired if paired else None
    # Average absolute radius error over the same pairs.
    row["ms_per_frame"] = seconds * 1000 / len(scenes)
    # Include negative frames in the latency mean.
    return row
    # Return comparable raw counts and metrics.


def compare(count):
    # Use the saved split recipe and a new test stream.
    report = json.loads(LOG_PATH.read_text(encoding="utf-8"))
    # Load the training record.
    if "best_epoch" not in report:
        # Avoid using stale weights after an unsuccessful run.
        raise RuntimeError("No validation checkpoint recorded.")
        # Require a useful checkpoint.
    settings = report["settings"]
    # Read the actual seed and sample counts.
    seen = set()
    # Check exact duplicates across all three splits.
    for name in ("train", "validation"):
        # Rebuild the development splits only for overlap checks.
        make_split(name, settings[name], settings["seed"], seen)
        # Discard the arrays after recording their hashes.
    scenes = make_split("test", count, settings["seed"], seen)
    # Hold out the same untouched scenes for both methods.
    model = load_model()
    # Reload the validation-selected model once.
    print("Device:", next(model.parameters()).device, "Unique images:", len(seen))
    # Report execution hardware and split integrity.
    for step in range(5):
        # Warm both paths before timing.
        detect_balls(scenes[0][0])
        # Warm the OpenCV path without scoring.
        detect_balls_ai(scenes[0][0], model)
        # Warm CUDA kernels without updating weights.
    rows = [evaluate(scenes), evaluate(scenes, model)]
    # Use exactly the same ordered frames twice.
    with open("phase6_comparison.csv", "w", newline="", encoding="utf-8") as output:
        # Persist both summaries in one small CSV.
        writer = csv.DictWriter(output, fieldnames=rows[0].keys())
        # Use descriptive metric columns.
        writer.writeheader()
        # Write the column names once.
        for row in rows:
            # Save both methods even if the CNN performs worse.
            writer.writerow(row)
            # Write original values without rounding.
            print(row)
            # Show the result at the terminal.


if __name__ == "__main__":
    # Do not evaluate on import.
    parser = argparse.ArgumentParser(description="Compare both detectors on a shared test split.")
    # Describe the independent evaluation.
    parser.add_argument("--test", type=int, default=200)
    # Choose the number of held-out frames.
    compare(parser.parse_args().test)
    # Run only when explicitly requested.
