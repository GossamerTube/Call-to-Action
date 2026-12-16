from pathlib import Path
# Keep model files together in the project.
import torch
# Save weights and choose a computing device.
from torch import nn
# Use PyTorch's trainable layers.
from torch.nn.functional import interpolate
# Restore features to the exact input size.
from src.synthetic_dataset import CLASSES
# Use the same class order for training and loading.

MODEL_PATH = Path("models/ball_cnn.pt")
# The project ignores local .pt files.
ARCH = "ball_cnn_v1"
# Identify the layer layout and preprocessing contract.


def choose_device():
    # Select the GPU when available with a CPU fallback.
    if torch.cuda.is_available():
        # Ask PyTorch whether it can access CUDA.
        return torch.device("cuda")
        # Use the default GPU.
    return torch.device("cpu")
    # Allow training and prediction on a CPU.


class BallCNN(nn.Module):
    # A model combines operations with weights that learn from labeled examples.
    def __init__(self):
        # Define the layers once so training can update their weights.
        super().__init__()
        # Let PyTorch register parameters for saving and optimization.
        self.local = nn.Conv2d(3, 12, 3, padding=1)
        # Learn 12 local color and edge features from 3 RGB channels at full size.
        self.context = nn.Sequential(
        # Read a wider neighborhood to distinguish disks from rectangles.
            nn.MaxPool2d(2),
            # Keep 12 channels and halve both spatial dimensions.
            nn.Conv2d(12, 24, 3, padding=1),
            # Combine local patterns into 24 features at half size.
            nn.ReLU(),
            # Keep positive responses and allow nonlinear decisions.
            nn.MaxPool2d(2),
            # Reduce 24 channels to quarter resolution for more context.
            nn.Conv2d(24, 32, 3, padding=1),
            # Produce 32 shape features from the 24 pooled channels.
            nn.ReLU(),
            # Keep the activated shape responses.
            nn.Conv2d(32, 24, 3, padding=1),
            # Combine neighboring patterns into 24 context features.
            nn.ReLU(),
            # Keep positive context features at quarter size.
        )
        # Finish the context branch.
        self.combine = nn.Conv2d(36, 16, 3, padding=1)
        # Blend 12 local and 24 context features into 16 detailed maps.
        self.output = nn.Conv2d(16, 4, 1)
        # Map the 16 features to four raw class scores per pixel.

    def forward(self, images):
        # The forward pass turns a batch of RGB images into class scores.
        local = torch.relu(self.local(images))
        # Preserve sharp edges before pooling.
        context = self.context(local)
        # Use a wider view to learn which pixels belong to balls.
        large = interpolate(context, size=local.shape[-2:], mode="bilinear", align_corners=False)
        # Upsample to the original height and width including odd sizes.
        features = torch.cat((local, large), dim=1)
        # Join the two views along the channel dimension.
        mixed = torch.relu(self.combine(features))
        # Refine object boundaries using both views.
        return self.output(mixed)
        # Return N by 4 by H by W logits for cross entropy.


def save_model(model, path=MODEL_PATH):
    # Store learned weights separately from the training loop.
    path = Path(path)
    # Support a user-supplied path.
    path.parent.mkdir(parents=True, exist_ok=True)
    # Create the local model folder if needed.
    torch.save({"architecture": ARCH, "classes": CLASSES, "state_dict": model.state_dict()}, path)
    # Save named weights and the class order without serializing a Python model.


def load_model(path=MODEL_PATH, device=None):
    # Rebuild the network without any training.
    if not Path(path).is_file():
        # Check the checkpoint before accessing a camera.
        raise FileNotFoundError(f"Missing model: {path}. Run python -m src.train_ball_model first.")
        # Give a clear recovery command.
    if device is None:
        # Allow CPU tests to override automatic device selection.
        device = choose_device()
        # Use the local hardware.
    data = torch.load(path, map_location="cpu", weights_only=True)
    # Read tensors safely even when the original GPU is unavailable.
    if data["architecture"] != ARCH or data["classes"] != CLASSES:
        # Check the expected pixel label mapping.
        raise ValueError("Incompatible model architecture or classes.")
        # Prevent predictions with swapped colors.
    model = BallCNN()
    # Create the matching network.
    model.load_state_dict(data["state_dict"])
    # Replace the initial weights with the trained values.
    return model.to(device).eval()
    # Move the model once and select prediction mode.
