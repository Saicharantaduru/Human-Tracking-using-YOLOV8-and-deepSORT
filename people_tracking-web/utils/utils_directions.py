import math
from collections import deque

def direction_from_vector(dx: float, dy: float, dead_zone: float = 2.0) -> str:
    """
    Map a motion vector to a human-readable 8-way direction.
    Screen Y grows downward, so we invert dy for compass-like directions.
    """
    if abs(dx) < dead_zone and abs(dy) < dead_zone:
        return "stationary"

    angle = math.degrees(math.atan2(-dy, dx))  # invert dy for human-readable
    if -22.5 <= angle < 22.5:
        return "right"
    elif 22.5 <= angle < 67.5:
        return "up-right"
    elif 67.5 <= angle < 112.5:
        return "up"
    elif 112.5 <= angle < 157.5:
        return "up-left"
    elif angle >= 157.5 or angle < -157.5:
        return "left"
    elif -157.5 <= angle < -112.5:
        return "down-left"
    elif -112.5 <= angle < -67.5:
        return "down"
    else:
        return "down-right"

def compute_direction(traj: deque, window: int = 8):
    """
    Given a deque of (cx, cy), compute overall direction using the first and last
    points in the last 'window' positions.
    Returns (label, (dx, dy)).
    """
    if len(traj) < 2:
        return "stationary", (0.0, 0.0)

    pts = list(traj)[-window:]
    (x0, y0), (x1, y1) = pts[0], pts[-1]
    dx, dy = x1 - x0, y1 - y0
    return direction_from_vector(dx, dy), (dx, dy)

def pixel_speed(prev_xy, curr_xy) -> float:
    """Euclidean distance in pixels between two (x,y) points."""
    (x0, y0), (x1, y1) = prev_xy, curr_xy
    return ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5

def classify_action(speed_px: float,
                    walk_thresh: float = 2.0,
                    run_thresh: float = 15.0) -> str:
    """
    Classify motion by pixel displacement between frames.
    Tune thresholds per camera/FPS.
    """
    if speed_px >= run_thresh:
        return "Running"
    if speed_px >= walk_thresh:
        return "Walking"
    return "Stationary"
