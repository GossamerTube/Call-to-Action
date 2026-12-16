import runpy
# Execute modules under a non-main name to check import behavior.
import tempfile
# Use a disposable folder for checkpoint tests.
import unittest
# Run the suite without third-party test tools.
from pathlib import Path
# Build temporary file paths.
from unittest.mock import patch
# Replace camera access and selected model outputs in tests.
import cv2
# Draw deterministic shapes in memory.
import numpy as np
# Check image and mask values.
import torch
# Run small CPU computations.
from src import ai_ball_detection_demo as demo
# Exercise the live callback with fake frames.
from src.ai_ball_detection import balls_from_mask, detect_balls_ai, predict_mask
# Test segmentation and geometry separately.
from src.ball import Ball
# Verify Phase 1 compatibility.
from src.ball_model import BallCNN, choose_device, load_model, save_model
# Check the model and its lifecycle.
from src.compare_detectors import evaluate, match_objects
# Verify scoring independently of the trained weights.
from src.decision_making import select_target_ball
# Use the real Phase 5 rules.
from src.synthetic_dataset import CLASSES, SIZE, image_tensor, make_loader, make_split
# Exercise data generation and batching.
from src.train_ball_model import run_epoch
# Test the actual training loop on a CPU.


class TestSyntheticData(unittest.TestCase):
    # Check labels and independence before using the model.
    def test_scenes(self):
        # Verify the image format and the deliberate negative cases.
        scenes = make_split("train", 6)
        # Include a rectangle-only image and an empty one.
        for image, mask, truth in scenes:
            # Inspect every generated example.
            self.assertEqual(image.shape, (SIZE, SIZE, 3))
            # Require a three-channel image.
            self.assertEqual(image.dtype, np.uint8)
            # Accept ordinary OpenCV bytes.
            self.assertEqual(mask.shape, (SIZE, SIZE))
            # Keep a single label at every image location.
        self.assertFalse(scenes[0][1].any())
        # A colored rectangle must remain background.
        self.assertEqual(scenes[5][2], [])
        # The empty scene must have no object labels.
        self.assertTrue(scenes[1][2])
        # The next positive scene must contain a ball.

    def test_exact_ground_truth(self):
        # Rebuild the ideal mask from the independent object list.
        for image, mask, truth in make_split("validation", 12):
            # Include multiple colors and negatives.
            expected = np.zeros_like(mask)
            # Start with background only.
            for ball in truth:
                # Use the drawing coordinates without calling a detector.
                cv2.circle(expected, (ball.x, ball.y), ball.radius, CLASSES.index(ball.color), -1)
                # Fill the original disk with its class.
            np.testing.assert_array_equal(mask, expected)
            # Check all foreground and background pixels.

    def test_seed(self):
        # Confirm repeatability with a fixed seed.
        first = make_split("train", 3, 42)
        # Create a small reference set.
        second = make_split("train", 3, 42)
        # Repeat the same random stream.
        for index in range(3):
            # Check every pair.
            np.testing.assert_array_equal(first[index][0], second[index][0])
            # Include random noise in the comparison.
            np.testing.assert_array_equal(first[index][1], second[index][1])
            # Require identical target masks.

    def test_splits(self):
        # Detect accidental reuse between purposes.
        seen = set()
        # Share one image registry.
        for name in ("train", "validation", "test"):
            # Use the same root seed across splits.
            make_split(name, 8, seen=seen)
            # Register the image hashes.
        self.assertEqual(len(seen), 24)
        # Every image must be distinct.
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            # Force a leak to verify rejection.
            make_split("train", 1, seen=seen)
            # Request an image already present.

    def test_rgb(self):
        # Verify RGB input order and normalization.
        red = np.array([[[0, 0, 255]]], dtype=np.uint8)
        # Encode a red BGR pixel.
        self.assertEqual(image_tensor(red).flatten().tolist(), [1., 0., 0.])
        # The first normalized channel must be red.

    def test_batches(self):
        # Check Dataset length and batch dimensions.
        loader = make_loader(make_split("train", 3), 2)
        # Include a final partial batch.
        self.assertEqual(len(loader.dataset), 3)
        # Retain all three examples.
        images, masks = next(iter(loader))
        # Read the first pair of batches.
        self.assertEqual(images.shape, (2, 3, SIZE, SIZE))
        # Keep channels before height and width.
        self.assertEqual(masks.shape, (2, SIZE, SIZE))
        # Keep one target index per pixel.
        self.assertEqual(masks.dtype, torch.long)
        # Use the integer type required by cross entropy.


class TestModel(unittest.TestCase):
    # Avoid relying on a GPU or a trained checkpoint.
    def test_cpu_fallback(self):
        # Simulate a computer with no GPU.
        with patch("torch.cuda.is_available", return_value=False):
            # Override only hardware detection.
            self.assertEqual(choose_device().type, "cpu")
            # Select the CPU fallback.

    def test_output_shape(self):
        # Exercise odd dimensions through pooling and upsampling.
        scores = BallCNN()(torch.zeros(2, 3, 25, 33))
        # Predict two small images on CPU.
        self.assertEqual(scores.shape, (2, 4, 25, 33))
        # Keep all pixels and produce four logits each.

    def test_training_and_validation(self):
        # Run an actual optimization step and a frozen validation pass.
        model = BallCNN()
        # Initialize a CPU model.
        loss_fn = torch.nn.CrossEntropyLoss(weight=torch.tensor([1., 4., 4., 4.]))
        # Match the full experiment's class weights.
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        # Use a simple update for this test.
        before = model.output.bias.detach().clone()
        # Copy initial weights for comparison.
        loader = make_loader(make_split("train", 2), 2)
        # Use exactly one training batch.
        loss, _ = run_epoch(model, loader, loss_fn, "cpu", float("inf"), optimizer)
        # Run forward, backward and a weight update.
        self.assertTrue(np.isfinite(loss))
        # Require a valid training loss.
        after = model.output.bias.detach().clone()
        # Save the updated values.
        self.assertFalse(torch.equal(before, after))
        # Prove that learning changed a parameter.
        val = make_loader(make_split("validation", 2), 2)
        # Use a separate validation batch.
        run_epoch(model, val, loss_fn, "cpu", float("inf"))
        # Compute validation without an optimizer.
        self.assertTrue(torch.equal(after, model.output.bias))
        # Confirm validation kept weights unchanged.

    def test_checkpoint_round_trip(self):
        # Verify saved weights reproduce the same predictions.
        model = BallCNN().eval()
        # Build an independent CPU model.
        batch = torch.rand(1, 3, 16, 16)
        # Use a small identical input for both passes.
        with tempfile.TemporaryDirectory() as folder:
            # Leave the trained project checkpoint untouched.
            path = Path(folder) / "test.pt"
            # Write only a temporary test checkpoint.
            save_model(model, path)
            # Save the parameter dictionary.
            restored = load_model(path, "cpu")
            # Read the checkpoint back without a GPU.
            self.assertFalse(restored.training)
            # Check evaluation mode.
            torch.testing.assert_close(model(batch), restored(batch))
            # Require identical output scores.

    def test_import_safety(self):
        # Re-execute module bodies without their main guards.
        with patch("cv2.VideoCapture") as camera, patch("torch.optim.Adam") as adam, patch("torch.save") as save:
            # Block real camera and training side effects.
            for name in ("train_ball_model", "ai_ball_detection_demo", "compare_detectors"):
                # Exercise all three entry points.
                runpy.run_path(str(Path(demo.__file__).with_name(name + ".py")))
                # Run as an imported script.
            camera.assert_not_called()
            # Opening the device requires manual invocation.
            adam.assert_not_called()
            # Importing must not start optimization.
            save.assert_not_called()
            # No new model may be written on import.

class TestInference(unittest.TestCase):
    # Use known mask geometry to isolate prediction errors.
    def setUp(self):
        # Create a fresh reference scene for each test.
        self.mask = np.zeros((96, 96), np.uint8)
        # Start with a blank label map.
        cv2.circle(self.mask, (20, 20), 8, 1, -1)
        # Draw the smaller red ball.
        cv2.circle(self.mask, (65, 20), 15, 1, -1)
        # Draw a separate larger red ball.
        cv2.circle(self.mask, (20, 70), 10, 2, -1)
        # Add a unique green ball.
        cv2.circle(self.mask, (68, 70), 12, 3, -1)
        # Add a unique blue ball.
        self.balls = balls_from_mask(self.mask)
        # Use actual geometric post-processing.

    def test_ball_measurements(self):
        # Check object identity, units and unknown mass.
        self.assertEqual(len(self.balls), 4)
        # Keep both separated red balls.
        for ball in self.balls:
            # Check all output objects.
            self.assertIsInstance(ball, Ball)
            # Preserve Phase 1 compatibility.
            self.assertIsNone(ball.mass)
            # Do not infer mass from an image.
        green = select_target_ball(self.balls, "green")
        # Check one known position.
        self.assertAlmostEqual(green.x, 20, delta=0.1)
        # Measure horizontal position in pixels.
        self.assertAlmostEqual(green.y, 70, delta=0.1)
        # Measure vertical position in pixels.
        self.assertAlmostEqual(green.radius, 10, delta=0.1)
        # Measure pixel radius only.

    def test_phase5_selection(self):
        # Verify color, size, missing targets and ambiguity.
        large = select_target_ball(self.balls, "red", "largest")
        # Choose among the two reds.
        small = select_target_ball(self.balls, "red", "smallest")
        # Reverse the size criterion.
        self.assertAlmostEqual(large.x, 65)
        # Select the larger red disk.
        self.assertAlmostEqual(small.x, 20)
        # Select the smaller red disk.
        self.assertIsNone(select_target_ball(self.balls, "red"))
        # Avoid choosing by contour order.
        self.assertIs(select_target_ball([small], "red"), small)
        # Return the only red object unchanged.
        self.assertIsNone(select_target_ball([small], "blue"))
        # Reject an absent color.
        for color in ("green", "blue"):
            # Verify unique color requests.
            self.assertEqual(select_target_ball(self.balls, color).color, color)
            # Choose the correct original object.

    def test_invalid_images(self):
        # Reject malformed input before calling a model.
        for image in (None, [], np.empty((0, 0, 3)), self.mask, np.zeros((10, 10, 3)), np.zeros((2, 3, 3), np.uint8)):
            # Include empty, grayscale, float and very small arrays.
            self.assertEqual(detect_balls_ai(image, None), [])
            # No valid image means no objects.
        self.assertEqual(balls_from_mask(np.full_like(self.mask, 7)), [])
        # Reject unknown label values.

    def test_filtering(self):
        # Reject noise and elongated objects.
        mask = np.zeros_like(self.mask)
        # Start with no true balls.
        self.assertEqual(balls_from_mask(mask), [])
        # An empty mask produces no detections.
        cv2.rectangle(mask, (4, 5), (53, 14), 2, -1)
        # Add a long non-ball shape.
        cv2.circle(mask, (30, 40), 5, 3, -1)
        # Use a disk with area 66 that passes the shape check but falls below 80.
        self.assertEqual(balls_from_mask(mask), [])
        # Filter both by shape and area.
        self.assertEqual(len(balls_from_mask(mask, min_area=10)), 1)
        # A lower cutoff accepts only the tiny disk.

    def test_uncertain_or_invalid_logits(self):
        # Prevent low confidence from becoming a false object.
        image = np.zeros((32, 32, 3), np.uint8)
        # Create a valid camera frame.
        model = BallCNN()
        # Use a real CPU model with controlled output.
        for value in (0.1, float("nan")):
            # Try uncertain and undefined foreground responses.
            logits = torch.zeros(1, 4, 32, 32)
            # Start with equal class scores.
            logits[0, 1] = torch.from_numpy((self.mask[:32, :32] == 1).astype(np.float32)) * value
            # Give red a weak or invalid signal.
            with patch.object(model, "forward", return_value=logits):
                # Control only the learned scores.
                self.assertEqual(detect_balls_ai(image, model), [])
                # No candidate should pass confidence checks.

    def test_original_coordinates(self):
        # Restore a downscaled frame to its original grid.
        image = np.zeros((192, 384, 3), np.uint8)
        # Force a twofold reduction.
        logits = torch.zeros(1, 4, 96, 192)
        # Simulate network resolution.
        cv2.circle(logits[0, 1].numpy(), (90, 40), 12, 10., -1)
        # Give one disk strong red evidence.
        model = BallCNN()
        # Use the real device selection path.
        with patch.object(model, "forward", return_value=logits):
            # Inject known scores after resizing.
            mask, scores = predict_mask(image, model)
            # Restore both outputs.
        self.assertEqual(scores.shape, image.shape[:2])
        # Align confidence to the source image.
        ball = balls_from_mask(mask)[0]
        # Measure the restored mask.
        self.assertAlmostEqual(ball.x, 180, delta=1)
        # Double the horizontal coordinate.
        self.assertAlmostEqual(ball.y, 80, delta=1)
        # Double the vertical coordinate.
        self.assertAlmostEqual(ball.radius, 24, delta=1)
        # Double the measured radius.

    def test_demo_once_and_quit(self):
        # Simulate two frames and Q without real hardware.
        frame = np.zeros((96, 96, 3), np.uint8)
        # Build a fake camera frame.
        with patch("cv2.VideoCapture") as camera, patch("cv2.waitKey", side_effect=[-1, ord("q")]), patch("cv2.imshow") as show, patch("cv2.destroyAllWindows") as close:
            # Replace all device and GUI calls.
            camera.return_value.read.return_value = (True, frame)
            # Supply the same image until Q.
            with patch.object(demo, "load_model") as load, patch.object(demo, "predict_mask", return_value=(self.mask, np.ones_like(self.mask))), patch("sys.argv", ["demo", "--color", "blue"]):
                # Use known masks and a manual target request.
                with patch.object(demo, "draw_text", wraps=demo.draw_text) as draw:
                    # Observe the actual target marker.
                    demo.main()
                    # Exercise the real Phase 3 camera loop.
                    labels = [call.args[1] for call in draw.call_args_list]
                    # Collect every overlay string.
                    self.assertEqual(labels.count("TARGET"), 2)
                    # Mark the selected blue ball on both frames.
                load.assert_called_once()
                # Never reload the model per frame.
            self.assertEqual(show.call_count, 2)
            # Display both fake frames.
            camera.return_value.release.assert_called_once()
            # Release the device on Q.
            close.assert_called_once()
            # Close the preview window.

    def test_missing_model(self):
        # Report missing weights before camera access.
        with patch("cv2.VideoCapture") as camera, patch("sys.argv", ["demo", "--color", "red", "--model", ""]):
            # Pass an invalid file path.
            with self.assertRaisesRegex(SystemExit, "Missing model"):
                # Expect an actionable message.
                demo.main()
                # Try the manual entry point.
            camera.assert_not_called()
            # Avoid accessing physical hardware.

    def test_camera_failure(self):
        # Report an unavailable camera.
        with patch("cv2.VideoCapture") as camera, patch.object(demo, "load_model"), patch("sys.argv", ["demo", "--color", "red"]):
            # Avoid loading real weights or hardware.
            camera.return_value.isOpened.return_value = False
            # Simulate a failed device.
            with self.assertRaisesRegex(SystemExit, "Could not open camera"):
                # Check the shared camera error message.
                demo.main()
                # Run the camera failure path.

    def test_matching_and_penalties(self):
        # Ensure duplicate predictions and misses stay in the metrics.
        real = Ball("red", 10, None, 25, 25)
        # Define one valid target.
        wrong = Ball("green", 10, None, 25, 25)
        # Keep geometry but change color.
        self.assertEqual(len(match_objects([real], [real, real])), 1)
        # A duplicate cannot collect two matches.
        self.assertEqual(len(match_objects([real, real], [real])), 1)
        # A predicted object cannot match two targets.
        scenes = [(None, None, [real]), (None, None, [real]), (None, None, [])]
        # Include a wrong color, a miss and an empty frame.
        with patch("src.compare_detectors.detect_balls", side_effect=[[wrong], [], [real]]):
            # Provide deterministic errors.
            row = evaluate(scenes)
            # Exercise the scoring code without any training.
        self.assertEqual((row["tp"], row["fp"], row["fn"]), (0, 2, 2))
        # Count wrong colors in both error totals.
        self.assertEqual(row["negative_fp"], 1)
        # Keep negative-frame failures visible.
        self.assertEqual(row["color_accuracy"], 0)
        # Do not match by color first.
        self.assertEqual(row["f1"], 0)
        # A complete failure cannot earn a positive score.
