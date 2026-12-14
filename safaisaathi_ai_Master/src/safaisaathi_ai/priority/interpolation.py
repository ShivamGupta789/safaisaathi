"""Piecewise-linear interpolation, clamped at both ends."""
from typing import Sequence


def interpolate(points: Sequence[Sequence[float]], x: float) -> float:
    """Return y for x on the polyline `points` ([x, y] pairs sorted by x).

    Values left of the first point / right of the last point take the end y values.
    """
    if not points:
        raise ValueError("curve has no points")
    if x <= points[0][0]:
        return float(points[0][1])
    if x >= points[-1][0]:
        return float(points[-1][1])
    for (x0, y0), (x1, y1) in zip(points, points[1:]):
        if x0 <= x <= x1:
            return float(y0 + (y1 - y0) * (x - x0) / (x1 - x0))
    raise AssertionError("unreachable: x is inside the curve range")  # pragma: no cover
