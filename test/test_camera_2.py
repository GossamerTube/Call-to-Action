from pathlib import Path
import cv2
ball = cv2.imread("images/ball.jpg")

if ball is None or ball.size == 0:
    raise ValueError("Image could not be loaded or is empty.")
path = Path("images/test_code/ball.jpg")

path.parent.mkdir(parents=True, exist_ok=True)
if not cv2.imwrite(str(path), ball):
    raise RuntimeError(f"Could not encode image: {path}")