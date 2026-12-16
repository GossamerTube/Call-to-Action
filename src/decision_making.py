from math import inf
# Imports infinity so invalid measurements can be rejected without rounding valid radii.

from numbers import Real
# Imports the numeric type used to recognize real-valued pixel measurements.


SUPPORTED_COLORS = ("red", "green", "blue")
# Uses the color names returned by the existing ball detector.

SIZE_PREFERENCES = ("smallest", "largest")
# Lists the two supported comparisons of measured pixel radii.

RADIUS_TOLERANCE = 1.0
# Treats radii at most one pixel apart as ambiguous by default.


def filter_balls_by_color(perceived_balls, target_color):
    # Builds a new list with every ball that matches the requested color.

    if not isinstance(target_color, str) or target_color.strip().lower() not in SUPPORTED_COLORS:
        # Rejects invalid commands even when the incoming list is empty.

        raise ValueError("Target color must be red, green, or blue.")
        # Distinguishes an unsupported color from a supported color that is absent.

    target_color = target_color.strip().lower()
    # Normalizes the request so capitalization and surrounding spaces do not affect it.

    matching_balls = []
    # Collects matching references without changing the source list.

    for ball in perceived_balls:
        # Visits the original objects in their input order.

        if isinstance(ball.color, str) and ball.color.strip().lower() == target_color:
            # Compares the normalized color of this ball with the request.

            matching_balls.append(ball)
            # Keeps the original Ball object in the result.

    return matching_balls
    # Returns all color matches, including an empty list when there are none.


def evaluate_target_ball(
    # Evaluates one request and returns the selected ball, match count, and reason.
    perceived_balls,
    # Receives the Ball objects available in the current scene or frame.
    target_color,
    # Receives the requested color.
    size_preference=None,
    # Receives an optional smallest or largest rule.
    radius_tolerance=RADIUS_TOLERANCE,
    # Receives the maximum pixel difference that still counts as a tie.
):
    # Applies the rule to the given list without opening a camera or printing.

    matching_balls = filter_balls_by_color(perceived_balls, target_color)
    # Validates the requested color and filters before comparing any measurements.

    target_color = target_color.strip().lower()
    # Uses the canonical color name in the reason text.

    if isinstance(size_preference, str):
        # Normalizes text choices while preserving None as the absence of a rule.

        size_preference = size_preference.strip().lower()
        # Accepts equivalent commands such as Largest and largest.

    if size_preference is not None and (
        # Validates only commands that supplied a size rule.
        not isinstance(size_preference, str) or size_preference not in SIZE_PREFERENCES
        # Requires a supported text choice before comparing any radii.
    ):
        # Checks that the requested comparison is one of the supported rules.

        raise ValueError("Size preference must be smallest, largest, or None.")
        # Reports invalid size commands separately from missing targets.

    if not isinstance(radius_tolerance, Real) or isinstance(radius_tolerance, bool) or not 0 <= radius_tolerance < inf:
        # Checks that the tolerance is a finite, non-negative number of pixels.

        raise ValueError("Radius tolerance must be a finite, non-negative number.")
        # Makes an incorrectly configured tolerance visible to the caller.

    matching_count = len(matching_balls)
    # Counts color matches before deciding whether their measurements can be used.

    if matching_count == 0:
        # Handles a valid color request that has no match in the current frame.

        return None, matching_count, "Target not found."
        # Reports the missing target without producing a Ball.

    if matching_count > 1 and size_preference is None:
        # Detects when several color matches are present without a way to choose.

        reason = f"Multiple {target_color} balls. Choose smallest or largest."
        # Tells the caller which rule is needed to continue.

        return None, matching_count, reason
        # Avoids choosing a target based on the detector's arbitrary contour order.

    selected_index = 0
    # Tracks the candidate with the best measured radius found so far.

    for index, ball in enumerate(matching_balls):
        # Validates every matching radius and searches for the requested extreme.

        radius = getattr(ball, "radius", None)
        # Treats a missing radius as an unavailable measurement.

        if not isinstance(radius, Real) or isinstance(radius, bool) or not 0 < radius < inf:
            # Checks that this ball has a finite, positive pixel radius.

            return None, matching_count, "A matching ball has an invalid radius."
            # Avoids selecting when an unreadable radius may belong to the requested target.

        selected_radius = matching_balls[selected_index].radius
        # Reads the current best measurement after validating that candidate.

        if size_preference == "smallest" and radius < selected_radius:
            # Checks whether this ball improves the minimum radius.

            selected_index = index
            # Saves the position of the new smallest candidate.

        elif size_preference == "largest" and radius > selected_radius:
            # Checks whether this ball improves the maximum radius.

            selected_index = index
            # Saves the position of the new largest candidate.

    selected_ball = matching_balls[selected_index]
    # Retrieves the original object for the best candidate.

    if matching_count == 1:
        # Handles a color with only one valid candidate.

        return selected_ball, matching_count, f"Only detected {target_color} ball."
        # Explains that the color alone identified the target.

    for index, ball in enumerate(matching_balls):
        # Compares the best candidate with every other match after finding the extreme.

        if index == selected_index:
            # Recognizes the candidate we would otherwise compare with itself.

            continue
            # Moves on to an actual competitor.

        larger_radius = max(ball.radius, selected_ball.radius)
        # Finds the larger measurement so the gap has a non-negative value.

        smaller_radius = min(ball.radius, selected_ball.radius)
        # Finds the smaller measurement for the same pair.

        if larger_radius - smaller_radius <= radius_tolerance:
            # Treats a competitor within the pixel tolerance as too close to distinguish.

            reason = f"Ambiguous {target_color} radii (within {radius_tolerance} px)."
            # Reports the tolerance that prevented the target selection.

            return None, matching_count, reason
            # Leaves the target unset when the measured sizes cannot resolve the request.

    reason = f"{size_preference.capitalize()} detected {target_color} ball."
    # Explains the rule that selected the winning candidate.

    return selected_ball, matching_count, reason
    # Gives the caller the original Ball and the information needed for feedback.


def select_target_ball(perceived_balls, target_color, size_preference=None, radius_tolerance=RADIUS_TOLERANCE):
    # Provides a short interface for callers that only need the selected Ball or None.

    selected_ball, _, _ = evaluate_target_ball(perceived_balls, target_color, size_preference, radius_tolerance)
    # Reuses the same rules as the demos without printing any information.

    return selected_ball
    # Returns the original Ball on a successful decision.
