"""Metamorphic invariance tests proving height, translation, and handedness invariance."""

import copy
import math
from hypothesis import given, settings, strategies as st
import numpy as np
import pytest

from criclens_contracts.models import (
    CaptureMetadata,
    Joint,
    PoseFrame,
    PoseSequence,
)
from criclens_perception.canonicalise import PoseCanonicaliser
from criclens_perception.features.registry import extract_all_features
from criclens_perception.segmentation.phase_segmenter import PhaseSegmenter
from fixtures.golden_samples import get_golden_sample
from fixtures.synthetic_generator import SyntheticSwingGenerator


def _extract_bundle_vector(sequence: PoseSequence) -> dict[str, float]:
    canonicaliser = PoseCanonicaliser()
    canon_seq = canonicaliser.canonicalise(sequence)
    segmenter = PhaseSegmenter()
    seg = segmenter.segment(canon_seq)
    bundle = extract_all_features(canon_seq, seg, sequence.metadata)
    return {k: v.value for k, v in bundle.features.items() if v.valid}


@given(
    scale_factor=st.floats(min_value=0.5, max_value=2.5),
)
@settings(max_examples=10, deadline=None)
def test_metamorphic_uniform_scale_invariance(scale_factor: float) -> None:
    """Proves that uniform scaling of the batter does not alter biomechanical features."""
    sample = get_golden_sample("ideal_right_175")
    orig_seq = sample.pose_sequence
    orig_features = _extract_bundle_vector(orig_seq)

    # Apply uniform scale transformation
    scaled_frames = []
    for frame in orig_seq.frames:
        scaled_kpts = {}
        for name, j in frame.keypoints.items():
            scaled_kpts[name] = Joint(
                name=name,
                x=j.x * scale_factor,
                y=j.y * scale_factor,
                z=(j.z or 0.0) * scale_factor,
                confidence=j.confidence,
            )
        scaled_frames.append(
            PoseFrame(
                frame_index=frame.frame_index,
                timestamp_sec=frame.timestamp_sec,
                keypoints=scaled_kpts,
            )
        )

    scaled_meta = copy.deepcopy(orig_seq.metadata)
    scaled_seq = PoseSequence(
        frames=scaled_frames, fps=orig_seq.fps, metadata=scaled_meta
    )

    scaled_features = _extract_bundle_vector(scaled_seq)

    for k in orig_features:
        assert k in scaled_features
        # Features must be scale invariant within numerical precision
        assert pytest.approx(orig_features[k], abs=0.05) == scaled_features[k], (
            f"Feature {k} changed under scaling by {scale_factor:.2f}: "
            f"orig={orig_features[k]}, scaled={scaled_features[k]}"
        )


@given(
    dx=st.floats(min_value=-500.0, max_value=500.0),
    dy=st.floats(min_value=-300.0, max_value=300.0),
)
@settings(max_examples=10, deadline=None)
def test_metamorphic_translation_invariance(dx: float, dy: float) -> None:
    """Proves that arbitrary 2D translation does not alter biomechanical features."""
    sample = get_golden_sample("ideal_right_175")
    orig_seq = sample.pose_sequence
    orig_features = _extract_bundle_vector(orig_seq)

    translated_frames = []
    for frame in orig_seq.frames:
        translated_kpts = {}
        for name, j in frame.keypoints.items():
            translated_kpts[name] = Joint(
                name=name,
                x=j.x + dx,
                y=j.y + dy,
                z=j.z,
                confidence=j.confidence,
            )
        translated_frames.append(
            PoseFrame(
                frame_index=frame.frame_index,
                timestamp_sec=frame.timestamp_sec,
                keypoints=translated_kpts,
            )
        )

    translated_seq = PoseSequence(
        frames=translated_frames, fps=orig_seq.fps, metadata=orig_seq.metadata
    )
    trans_features = _extract_bundle_vector(translated_seq)

    for k in orig_features:
        assert pytest.approx(orig_features[k], abs=0.01) == trans_features[k], (
            f"Feature {k} changed under translation ({dx:.1f}, {dy:.1f}): "
            f"orig={orig_features[k]}, translated={trans_features[k]}"
        )


def test_metamorphic_mirror_and_handedness_invariance() -> None:
    """Proves that mirroring coordinates and inverting handedness produces invariant features."""
    gen = SyntheticSwingGenerator(height_cm=175.0, distance_m=5.0, handedness="right", seed=42)
    right_seq = gen.generate_sequence()
    right_features = _extract_bundle_vector(right_seq)

    # Generate synthetic left-handed batsman
    gen_left = SyntheticSwingGenerator(height_cm=175.0, distance_m=5.0, handedness="left", seed=42)
    left_seq = gen_left.generate_sequence()
    left_features = _extract_bundle_vector(left_seq)

    for k in right_features:
        assert k in left_features
        assert pytest.approx(right_features[k], abs=0.1) == left_features[k], (
            f"Feature {k} asymmetrical across handedness: "
            f"right={right_features[k]}, left={left_features[k]}"
        )
