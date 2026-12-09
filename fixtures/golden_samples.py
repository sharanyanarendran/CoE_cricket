"""Three deterministic golden test samples with expected biomechanical features for Team B."""

from dataclasses import dataclass
from typing import Dict, List, Tuple

from criclens_contracts.models import CaptureMetadata, PoseSequence
from fixtures.synthetic_generator import SyntheticSwingGenerator


@dataclass
class GoldenSample:
    name: str
    description: str
    metadata: CaptureMetadata
    pose_sequence: PoseSequence
    expected_phases: Dict[str, Tuple[int, int]]
    expected_features: Dict[str, float]
    expected_errors: List[str]


def _build_samples() -> Dict[str, GoldenSample]:
    # 1. Ideal right-handed batsman (175cm, 5.0m distance)
    gen_ideal = SyntheticSwingGenerator(
        height_cm=175.0,
        distance_m=5.0,
        handedness="right",
        fps=30.0,
        total_frames=60,
        seed=101,
    )
    ideal_seq = gen_ideal.generate_sequence()
    sample_ideal = GoldenSample(
        name="ideal_right_175",
        description="Clean, balanced front foot cover drive from a right-handed batsman (175cm)",
        metadata=ideal_seq.metadata,
        pose_sequence=ideal_seq,
        expected_phases={
            "stance": (0, 15),
            "backlift": (16, 25),
            "stride": (26, 36),
            "impact": (37, 42),
            "follow_through": (43, 59),
        },
        expected_features={
            "front_knee_flexion": 120.0,
            "head_over_front_knee_offset_norm": 0.02,
            "front_foot_alignment_angle": 55.0,
            "lead_elbow_angle": 85.0,
            "trunk_lean": 5.0,
            "stride_length_over_leg_length": 0.85,
        },
        expected_errors=[],  # Clean, no faults
    )

    # 2. Left-handed batsman (165cm, 4.8m distance)
    gen_left = SyntheticSwingGenerator(
        height_cm=165.0,
        distance_m=4.8,
        handedness="left",
        fps=30.0,
        total_frames=60,
        seed=202,
    )
    left_seq = gen_left.generate_sequence()
    sample_left = GoldenSample(
        name="left_hander_165",
        description="Left-handed batsman (165cm) with clean drive mechanics, testing mirroring invariance",
        metadata=left_seq.metadata,
        pose_sequence=left_seq,
        expected_phases={
            "stance": (0, 15),
            "backlift": (16, 25),
            "stride": (26, 36),
            "impact": (37, 42),
            "follow_through": (43, 59),
        },
        expected_features={
            "front_knee_flexion": 120.0,
            "head_over_front_knee_offset_norm": 0.02,
            "front_foot_alignment_angle": 55.0,
            "lead_elbow_angle": 85.0,
            "trunk_lean": 5.0,
            "stride_length_over_leg_length": 0.85,
        },
        expected_errors=[],
    )

    # 3. Tall batsman (195cm, 5.5m distance) with head lagging behind knee and stiff front knee
    gen_tall_faulty = SyntheticSwingGenerator(
        height_cm=195.0,
        distance_m=5.5,
        handedness="right",
        fps=30.0,
        total_frames=60,
        seed=303,
    )
    tall_seq = gen_tall_faulty.generate_sequence(
        fault_head_behind_knee=True,
        fault_stiff_front_knee=True,
        fault_front_foot_misaligned=True,
        fault_poor_balance=True,
    )
    sample_tall_faulty = GoldenSample(
        name="tall_faulty_195",
        description="Tall batsman (195cm) with multiple classical faults (head behind knee, straight knee, bad follow-through)",
        metadata=tall_seq.metadata,
        pose_sequence=tall_seq,
        expected_phases={
            "stance": (0, 15),
            "backlift": (16, 25),
            "stride": (26, 36),
            "impact": (37, 42),
            "follow_through": (43, 59),
        },
        expected_features={
            "front_knee_flexion": 158.0,
            "head_over_front_knee_offset_norm": 0.28,
            "front_foot_alignment_angle": 20.0,
            "lead_elbow_angle": 85.0,
            "trunk_lean": 28.0,
            "stride_length_over_leg_length": 0.85,
        },
        expected_errors=[
            "head_not_over_front_knee",
            "insufficient_front_knee_flexion",
            "front_foot_misaligned",
            "poor_balance_follow_through",
        ],
    )

    return {
        "ideal_right_175": sample_ideal,
        "left_hander_165": sample_left,
        "tall_faulty_195": sample_tall_faulty,
    }


GOLDEN_SAMPLES = _build_samples()


def get_golden_sample(name: str) -> GoldenSample:
    """Retrieve a golden sample by identifier."""
    if name not in GOLDEN_SAMPLES:
        raise KeyError(f"Golden sample '{name}' not found. Available: {list(GOLDEN_SAMPLES.keys())}")
    return GOLDEN_SAMPLES[name]


def list_golden_samples() -> List[str]:
    """List all available golden sample IDs."""
    return list(GOLDEN_SAMPLES.keys())
