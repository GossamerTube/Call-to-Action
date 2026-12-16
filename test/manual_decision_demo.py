from src.ball import Ball
# Uses the same Ball class as the detector and manual ball prototype.

from src.decision_making import evaluate_target_ball
# Reuses the decision rules without importing the camera or OpenCV.


def print_decision(perceived_balls, target_color, size_preference=None):
    # Evaluates a request and prints a readable summary of the result.

    selected_ball, matching_count, reason = evaluate_target_ball(perceived_balls, target_color, size_preference)
    # Gets the selected object, the number of matches, and the decision explanation.

    print(f"Requested color: {target_color}")
    # Shows the color requested in this example.

    print(f"Size preference: {size_preference}")
    # Shows the size rule or None if the user did not supply it.

    print(f"Matching balls: {matching_count}")
    # Reports the number of balls with the requested color.

    if selected_ball is None:
        # Handles examples where no unambiguous target is available.

        print("No ball selected.")
        # Reports that the example produced no target.

    else:
        # Only reads properties when a real Ball was selected.

        print(f"Selected ball: {selected_ball.color}")
        # Shows the original color from the selected object.

        print(f"Radius: {selected_ball.radius:g} pixels")
        # Prints the measured pixel radius.

        print(f"Center: ({selected_ball.x:g}, {selected_ball.y:g})")
        # Prints the image coordinates from the selected Ball.

    print(f"Reason: {reason}")
    # Explains why the rule selected a ball or left the target unset.

    print()
    # Adds a blank line between examples.


def run_demo():
    # Demonstrates typical requests with four Ball objects created by hand.

    small_red = Ball("red", 15, None, 70, 90)
    # Creates the smaller red candidate with example pixel coordinates.

    large_red = Ball("red", 30, None, 220, 150)
    # Creates the larger red candidate for the size comparison.

    green_ball = Ball("green", 20, None, 125, 110)
    # Creates one green candidate that can be selected by color alone.

    blue_ball = Ball("blue", 24, None, 310, 170)
    # Creates one blue candidate that can be selected by color alone.

    perceived_balls = [small_red, large_red, green_ball, blue_ball]
    # Collects the four objects in one simulated frame.

    print_decision(perceived_balls, "red", "largest")
    # Shows how to select the largest red ball by pixel radius.

    print_decision(perceived_balls, "red", "smallest")
    # Shows how to select the smallest red ball by pixel radius.

    print_decision(perceived_balls, "green")
    # Shows that a unique green ball needs no size preference.

    print_decision(perceived_balls, "blue")
    # Shows the same unique-color rule for the blue ball.

    print_decision([small_red, large_red, blue_ball], "green")
    # Simulates a new frame where the requested green ball has disappeared.

    print_decision(perceived_balls, "red")
    # Shows how the decision reports that two red balls need a size rule.


if __name__ == "__main__":
    # Runs the examples only when the manual demo is started explicitly.

    run_demo()
    # Prints the six example decisions.
