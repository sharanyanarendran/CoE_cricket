"""
Unit tests for ai/biomechanics/angles.py
Tests cover: angle calculation, degenerate cases, normalization, torso height.
"""

from __future__ import annotations

import math
import pytest

from ai.biomechanics.angles import (
    Point2D,
    angle_at_joint_degrees,
    dot_product,
    magnitude,
    normalize_distance,
    torso_height_px,
    vector_from_points,
)


class TestPoint2D:
    def test_namedtuple_access(self):
        p = Point2D(0.5, 0.3)
        assert p.x == 0.5
        assert p.y == 0.3

    def test_unpacking(self):
        x, y = Point2D(1.0, 2.0)
        assert x == 1.0 and y == 2.0


class TestVectorFromPoints:
    def test_basic_vector(self):
        origin = Point2D(0.0, 0.0)
        target = Point2D(1.0, 0.0)
        assert vector_from_points(origin, target) == (1.0, 0.0)

    def test_negative_direction(self):
        origin = Point2D(1.0, 1.0)
        target = Point2D(0.0, 0.0)
        assert vector_from_points(origin, target) == (-1.0, -1.0)


class TestMagnitude:
    def test_unit_vector(self):
        assert magnitude((1.0, 0.0)) == pytest.approx(1.0)

    def test_diagonal_vector(self):
        assert magnitude((3.0, 4.0)) == pytest.approx(5.0)

    def test_zero_vector(self):
        assert magnitude((0.0, 0.0)) == pytest.approx(0.0)


class TestDotProduct:
    def test_perpendicular_vectors(self):
        assert dot_product((1.0, 0.0), (0.0, 1.0)) == pytest.approx(0.0)

    def test_parallel_vectors(self):
        assert dot_product((2.0, 0.0), (3.0, 0.0)) == pytest.approx(6.0)

    def test_anti_parallel_vectors(self):
        assert dot_product((1.0, 0.0), (-1.0, 0.0)) == pytest.approx(-1.0)


class TestAngleAtJointDegrees:
    def test_right_angle(self):
        """L-shaped arm: shoulder at top, elbow at corner, wrist to the right."""
        proximal = Point2D(0.0, 0.0)   # shoulder
        joint = Point2D(0.0, 1.0)     # elbow
        distal = Point2D(1.0, 1.0)    # wrist
        angle = angle_at_joint_degrees(proximal, joint, distal)
        assert angle == pytest.approx(90.0, abs=0.01)

    def test_straight_arm(self):
        """Perfectly straight arm: 180 degrees."""
        proximal = Point2D(0.0, 0.0)
        joint = Point2D(1.0, 0.0)
        distal = Point2D(2.0, 0.0)
        angle = angle_at_joint_degrees(proximal, joint, distal)
        assert angle == pytest.approx(180.0, abs=0.01)

    def test_acute_angle(self):
        """60-degree angle."""
        import math
        proximal = Point2D(1.0, 0.0)
        joint = Point2D(0.0, 0.0)
        distal = Point2D(math.cos(math.radians(60)), math.sin(math.radians(60)))
        angle = angle_at_joint_degrees(proximal, joint, distal)
        assert angle == pytest.approx(60.0, abs=0.1)

    def test_coincident_proximal_joint_returns_none(self):
        """Degenerate: proximal == joint."""
        proximal = Point2D(1.0, 1.0)
        joint = Point2D(1.0, 1.0)
        distal = Point2D(2.0, 1.0)
        assert angle_at_joint_degrees(proximal, joint, distal) is None

    def test_coincident_distal_joint_returns_none(self):
        """Degenerate: distal == joint."""
        proximal = Point2D(0.0, 1.0)
        joint = Point2D(1.0, 1.0)
        distal = Point2D(1.0, 1.0)
        assert angle_at_joint_degrees(proximal, joint, distal) is None

    def test_floating_point_stability(self):
        """Floating-point values near 1.0 or -1.0 don't raise domain error."""
        proximal = Point2D(0.0, 0.0)
        joint = Point2D(0.5000000001, 0.0)
        distal = Point2D(1.0000000002, 0.0)
        angle = angle_at_joint_degrees(proximal, joint, distal)
        assert angle == pytest.approx(180.0, abs=0.01)

    def test_known_elbow_angle_cover_drive(self):
        """
        Simulate a plausible front-elbow position for a cover drive.
        Expected: approximately 100-120 degrees (unvalidated coaching estimate).
        """
        shoulder = Point2D(0.58, 0.20)
        elbow = Point2D(0.65, 0.33)
        wrist = Point2D(0.68, 0.46)
        angle = angle_at_joint_degrees(shoulder, elbow, wrist)
        assert angle is not None
        assert 80.0 <= angle <= 180.0  # Broad sanity range


class TestNormalizeDistance:
    def test_basic_normalization(self):
        result = normalize_distance(100.0, 200.0)
        assert result == pytest.approx(0.5)

    def test_zero_reference_returns_none(self):
        assert normalize_distance(50.0, 0.0) is None

    def test_negative_reference_returns_none(self):
        assert normalize_distance(50.0, -10.0) is None

    def test_unity_when_equal(self):
        assert normalize_distance(150.0, 150.0) == pytest.approx(1.0)


class TestTorsoHeightPx:
    def test_basic_torso_height(self):
        """Shoulders at y=0.2, hips at y=0.5 in a 480px-tall frame."""
        ls = Point2D(0.42, 0.20)
        rs = Point2D(0.58, 0.20)
        lh = Point2D(0.45, 0.50)
        rh = Point2D(0.55, 0.50)
        frame_height = 480.0
        result = torso_height_px(ls, rs, lh, rh, frame_height)
        # Shoulder mid = (0.50, 0.20) -> (240, 96) px
        # Hip mid      = (0.50, 0.50) -> (240, 240) px
        # Distance = 240 - 96 = 144 px
        assert result == pytest.approx(144.0, rel=0.01)

    def test_coincident_returns_none(self):
        """If shoulder mid == hip mid, returns None."""
        ls = Point2D(0.5, 0.5)
        rs = Point2D(0.5, 0.5)
        lh = Point2D(0.5, 0.5)
        rh = Point2D(0.5, 0.5)
        result = torso_height_px(ls, rs, lh, rh, 480.0)
        assert result is None
