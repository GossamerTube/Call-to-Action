import argparse
# Expose a small set of experiment controls.
import json
# Save settings and losses in a readable file.
import time
# Measure elapsed time with a monotonic clock.
import torch
# Run the forward and backward passes on the selected device.
from src.ball_model import BallCNN, MODEL_PATH, choose_device, save_model
# Use one architecture for training and inference.
from src.synthetic_dataset import SEED, SIZE, CLASSES, make_loader, make_split
# Build independent training and validation batches.

LOG_PATH = MODEL_PATH.with_suffix(".json")
# Keep the history next to the checkpoint.


def run_epoch(model, loader, loss_fn, device, deadline, optimizer=None):
    # One epoch visits each example in the split once.
    training = optimizer is not None
    # Only training batches update the weights.
    model.train(training)
    # Use evaluation mode during validation.
    total = 0.0
    # Accumulate weighted loss over all pixels.
    weight = 0.0
    # Track the sum of target weights including the last partial batch.
    found = 0
    # Count foreground pixels with the correct color.
    foreground = 0
    # Count all foreground targets including missed pixels.
    with torch.set_grad_enabled(training):
        # Skip gradient storage during validation.
        for images, masks in loader:
            # Read one paired batch from the DataLoader.
            if time.perf_counter() >= deadline:
                # Check the budget before starting each batch.
                raise TimeoutError("Training budget reached. Stopped before the next batch.")
                # Do not extend the experiment automatically.
            images = images.to(device)
            # Move the input batch to the model's device.
            masks = masks.to(device)
            # Keep target indices on that same device.
            logits = model(images)
            # Forward pass estimates four scores for each pixel.
            loss = loss_fn(logits, masks)
            # Weighted cross entropy penalizes incorrect class scores.
            if training:
                # Validation must never update the model.
                optimizer.zero_grad()
                # Clear gradients left by the preceding batch.
                loss.backward()
                # Backpropagation measures how weights affect the loss.
                optimizer.step()
                # Adam adjusts the weights using these gradients.
            positive = masks != 0
            # Exclude background from the foreground check.
            count = positive.sum().item()
            # Count labeled ball pixels in this batch.
            batch_weight = masks.numel() + 3 * count
            # Each foreground pixel weighs four and each background pixel weighs one.
            total += loss.item() * batch_weight
            # Undo the per-batch weighted mean for a correct epoch average.
            weight += batch_weight
            # Collect the full denominator.
            if not training:
                # Check whether a low loss hides an all-background prediction.
                foreground += count
                # Include every real ball pixel.
                found += ((logits.argmax(1) == masks) & positive).sum().item()
                # Count correct foreground pixels only.
    return total / weight, found / max(1, foreground)
    # Return loss and the validation foreground recall.


def train(args):
    # Fit a small model without evaluating the held-out test set.
    if min(args.epochs, args.batch, args.minutes) < 1 or min(args.train, args.validation) < 2:
        # Require meaningful splits and a positive time budget.
        raise ValueError("Use positive settings and at least two images per split.")
        # Prevent invalid training runs.
    start = time.perf_counter()
    # Include data generation and initialization in elapsed time.
    deadline = start + 60 * args.minutes
    # Convert the requested time limit to seconds.
    torch.manual_seed(args.seed)
    # Repeat the initial weights and shuffle sequence.
    device = choose_device()
    # Train on CUDA if available.
    seen = set()
    # Check exact image uniqueness across the two splits.
    training = make_loader(make_split("train", args.train, args.seed, seen), args.batch, True)
    # Shuffle examples each epoch.
    validation = make_loader(make_split("validation", args.validation, args.seed, seen), args.batch)
    # Keep validation order fixed.
    model = BallCNN().to(device)
    # Start with a small randomly initialized model.
    weights = torch.tensor([1., 4., 4., 4.], device=device)
    # Give rare ball pixels a larger contribution than background.
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    # Compare raw logits with integer class labels.
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    # Use one fixed learning rate for all training batches.
    parameters = sum(p.numel() for p in model.parameters())
    # Count learned scalar weights and biases.
    history = []
    # Keep the learning curve for every complete epoch.
    report = dict(settings=vars(args), size=SIZE, classes=CLASSES, parameters=parameters, device=str(device), history=history)
    # Record the experiment recipe.
    report.update(torch=str(torch.__version__), optimizer="Adam", lr=0.003, weights=weights.tolist())
    # Save the numerical learning settings.
    if device.type == "cuda":
        # Record the actual GPU used.
        report["gpu"] = torch.cuda.get_device_name()
        # Identify the device for later comparisons.
    print(report, flush=True)
    # Show the configuration before training.
    best = float("inf")
    # Select the lowest validation loss with nonzero foreground recall.
    for epoch in range(1, args.epochs + 1):
        # Limit the number of passes over the training data.
        train_loss, _ = run_epoch(model, training, loss_fn, device, deadline, optimizer)
        # Learn only from the training split.
        val_loss, recall = run_epoch(model, validation, loss_fn, device, deadline)
        # Measure performance with frozen weights.
        row = dict(epoch=epoch, train_loss=train_loss, validation_loss=val_loss, foreground_recall=recall)
        # Keep both losses and the foreground check.
        history.append(row)
        # Add one completed epoch.
        if recall > 0 and val_loss < best:
            # Exclude background-only models from checkpoint selection.
            save_model(model)
            # Keep the best validation checkpoint without using test images.
            best = val_loss
            # Remember the new minimum.
            report["best_epoch"] = epoch
            # Link the checkpoint to its learning curve.
        report["seconds"] = round(time.perf_counter() - start, 3)
        # Record elapsed seconds after each completed epoch.
        if device.type == "cuda":
            # Measure peak tensor memory on the training GPU.
            report["peak_bytes"] = torch.cuda.max_memory_allocated()
            # Record allocated memory rather than total VRAM.
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        # Allow a log even before any foreground prediction.
        LOG_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        # Keep the history available after training.
        print(row, report["seconds"], flush=True)
        # Show progress while the command is running.
    if "best_epoch" not in report:
        # Avoid presenting an all-background run as successful.
        raise RuntimeError("No useful foreground prediction on validation.")
        # Report the failed experiment.


if __name__ == "__main__":
    # Importing this module never starts training.
    parser = argparse.ArgumentParser(description="Train a small synthetic ball CNN.")
    # Document the command line.
    parser.add_argument("--train", type=int, default=640)
    # Choose the number of training scenes.
    parser.add_argument("--validation", type=int, default=128)
    # Reserve independent validation scenes.
    parser.add_argument("--batch", type=int, default=32)
    # Control GPU memory per training step.
    parser.add_argument("--epochs", type=int, default=12)
    # Set a short default experiment.
    parser.add_argument("--minutes", type=int, default=10)
    # Limit elapsed time by default.
    parser.add_argument("--seed", type=int, default=SEED)
    # Allow a reproducible alternative trial.
    train(parser.parse_args())
    # Start only when invoked explicitly.
