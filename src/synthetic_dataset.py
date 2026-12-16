import hashlib
# Identify duplicate images by their exact bytes.
import cv2
# Draw shapes and their pixel labels at the same coordinates.
import numpy as np
# Create images and independent random number streams.
import torch
# Represent numerical arrays as tensors for the network.
from torch.utils.data import DataLoader, TensorDataset
# A Dataset stores examples and a DataLoader groups them into batches.
from src.ball import Ball
# Keep exact object measurements for scoring independently of the masks.

CLASSES = ("background", "red", "green", "blue")
# Each index is the integer stored in a target mask.
SIZE = 96
# Small square images keep training fast.
SEED = 606
# Use a repeatable starting point for the experiment.
SPLITS = ("train", "validation", "test")
# Give each purpose a separate random stream.


def make_scene(rng, index):
    # Draw a scene and label it from the drawing instructions alone.
    level = rng.integers(30, 196)
    # Choose a base brightness for the background.
    background = level + rng.integers(-20, 21, size=3)
    # Tint its blue, green and red channels independently.
    image = np.full((SIZE, SIZE, 3), background, dtype=np.uint8)
    # OpenCV stores an image as height, width and BGR channels.
    mask = np.zeros((SIZE, SIZE), dtype=np.uint8)
    # The target mask starts with every pixel labeled as background.
    truth = []
    # Keep the exact center and radius of every drawn ball.
    occupied = []
    # Reserve space so objects do not hide one another.
    count = int(rng.integers(1, 5))
    # Choose one to four requested balls.
    if index % 5 == 0:
        # Reserve every fifth image for false positive checks.
        count = 0
        # Allow both empty scenes and scenes with only a distractor.
    distractor = index % 2 == 0
    # Put a colored rectangle in half the scenes.
    first = int(rng.integers(1, 4))
    # Choose a shared color for the first ball and possible distractor.
    for number in range(count + int(distractor)):
        # Draw the balls before the optional rectangle.
        label = first
        # Reuse this color for the first ball and rectangle.
        if 0 < number < count:
            # Other balls may have the same or different colors.
            label = int(rng.integers(1, 4))
            # Pick one of the three foreground labels.
        radius = int(rng.integers(7, 16))
        # Vary the pixel size independently of color.
        for attempt in range(60):
            # Bound the search for an unused location.
            x, y = rng.integers(radius + 2, SIZE - radius - 2, size=2).tolist()
            # Leave a margin around the entire shape.
            free = True
            # Assume the candidate position is usable.
            for cx, cy, old_radius in occupied:
                # Compare it with all earlier positions.
                if (x - cx) ** 2 + (y - cy) ** 2 < (radius + old_radius + 5) ** 2:
                    # Check squared distance with a gap between shapes.
                    free = False
                    # Reject a placement that would crowd another object.
                    break
                    # Stop checking this position.
            if free:
                # Accept the first separated location.
                break
                # Finish the position search.
        if not free:
            # A crowded scene can run out of space.
            continue
            # Skip this object instead of altering existing labels.
        occupied.append((x, y, radius))
        # Protect this region for subsequent objects.
        color = rng.integers(0, 40, size=3).tolist()
        # Add slight color variations to the weaker channels.
        color[3 - label] = int(rng.integers(155, 256))
        # Map red to BGR index 2, green to 1 and blue to 0.
        if number == count:
            # Only the extra shape is a distractor.
            cv2.rectangle(image, (x-radius, y-4), (x+radius, y+4), color, -1)
            # Leave this non-ball shape labeled as background.
        else:
            # A true disk receives a matching target label.
            cv2.circle(image, (x, y), radius, color, -1)
            # Paint the visible disk in BGR.
            cv2.circle(mask, (x, y), radius, label, -1)
            # Paint its exact class directly from the geometry.
            truth.append(Ball(CLASSES[label], radius, None, x, y))
            # Store the original geometry without estimating mass.
    lighting = np.linspace(0.8, 1.15, SIZE)[None, :, None] * rng.uniform(0.38, 1.13)
    # Vary illumination across each scene and between scenes.
    noise = rng.normal(0, 3, image.shape)
    # Simulate small sensor fluctuations independently for each channel.
    image = np.clip(image * lighting + noise, 0, 255).astype(np.uint8)
    # Keep valid camera values without changing the target mask.
    return image, mask, truth
    # Separate inputs, training labels and evaluation objects.


def make_split(name, count, seed=SEED, seen=None):
    # Generate one split in memory without reading any image files.
    if count < 1:
        # Reject empty splits before batching.
        raise ValueError("The split must contain at least one scene.")
        # Explain the dataset requirement.
    rng = np.random.default_rng([seed, SPLITS.index(name)])
    # A split keeps its own sequence even if another split changes size.
    if seen is None:
        # Allow independent generation as well as a shared duplicate check.
        seen = set()
        # Track the images already generated.
    scenes = []
    # Collect small arrays in memory.
    for index in range(count):
        # Build the requested number of examples.
        scene = make_scene(rng, index)
        # Generate one labeled image.
        digest = hashlib.sha256(scene[0].tobytes()).hexdigest()
        # Check image content rather than just random seeds.
        if digest in seen:
            # Detect duplicates within or across splits.
            raise ValueError("Duplicate synthetic image.")
            # Stop instead of leaking an image between datasets.
        seen.add(digest)
        # Make this image unavailable for reuse.
        scenes.append(scene)
        # Retain the complete example for the caller.
    return scenes
    # Return images with their independent ground truth.


def image_tensor(image):
    # Use exactly the same input conversion in training and prediction.
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Convert OpenCV BGR to the model's RGB channel order.
    return torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    # Normalize bytes to 0..1 and move channels first without resizing.


def make_loader(scenes, batch_size, shuffle=False):
    # Pair each image tensor with its target mask.
    images = []
    # Store normalized inputs.
    masks = []
    # Store one integer class per pixel.
    for image, mask, truth in scenes:
        # Object geometry is reserved for evaluation.
        images.append(image_tensor(image))
        # Each input has shape 3 by height by width.
        masks.append(torch.from_numpy(mask).long())
        # Cross entropy expects integer targets without a color dimension.
    dataset = TensorDataset(torch.stack(images), torch.stack(masks))
    # A Dataset returns an image and mask at the same index.
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
    # A batch stacks N examples into N by 3 by H by W inputs and N by H by W targets.
