"""
2D Joint Angle Mathematics for CricLens Biomechanics.
All calculations operate in the image plane (2D projection).
"""

from __future__ import annotations

import math
from typing import NamedTuple


class Point2D(NamedTuple):
    x: float
    y: float


def vector_from_points(origin: Point2D, target: Point2D) -> tuple[float, float]:
    """Return the 2D vector from origin to target."""
    return (target.x - origin.x, target.y - origin.y)


def dot_product(u: tuple[float, float], v: tuple[float, float]) -> float:
    return u[0] * v[0] + u[1] * v[1]


def magnitude(v: tuple[float, float]) -> float:
    return math.sqrt(v[0] ** 2 + v[1] ** 2)


def angle_at_joint_degrees(
    proximal: Point2D,
    joint: Point2D,
    distal: Point2D,
) -> float | None:
    """
    Calculate the 2D angle (in degrees) at `joint` formed by the vectors
    joint->proximal and joint->distal.

    Returns None if any two points are coincident (degenerate case).

    This is the standard three-point joint angle formula:
        theta = arccos( (u . v) / (|u| * |v|) )
    where u = proximal - joint, v = distal - joint.
    """
    u = vector_from_points(joint, proximal)
    v = vector_from_points(joint, distal)

    mag_u = magnitude(u)
    mag_v = magnitude(v)

    if mag_u < 1e-9 or mag_v < 1e-9:
        return None  # Degenerate: coincident points

    cos_theta = dot_product(u, v) / (mag_u * mag_v)
    # Clamp to [-1, 1] to guard against floating-point drift
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def normalize_distance(
    pixel_distance: float,
    normalization_reference_px: float,
) -> float | None:
    """
    Normalize a pixel distance by a reference anatomical length.
    Returns None if the reference length is zero or negative.
    """
    if normalization_reference_px <= 0:
        return None
    return pixel_distance / normalization_reference_px


def torso_height_px(
    left_shoulder: Point2D,
    right_shoulder: Point2D,
    left_hip: Point2D,
    right_hip: Point2D,
    frame_height: float,
) -> float | None:
    """
    Estimate torso height (in pixels) as the distance between
    the midpoint of shoulders and the midpoint of hips.

    Uses the actual frame height to convert normalized coordinates
    back to pixel space.
    """
    shoulder_mid = Point2D(
        (left_shoulder.x + right_shoulder.x) / 2 * frame_height,
        (left_shoulder.y + right_shoulder.y) / 2 * frame_height,
    )
    hip_mid = Point2D(
        (left_hip.x + right_hip.x) / 2 * frame_height,
        (left_hip.y + right_hip.y) / 2 * frame_height,
    )
    u = vector_from_points(shoulder_mid, hip_mid)
    dist = magnitude(u)
    return dist if dist > 1e-9 else None
