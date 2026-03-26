"""Tests for the role classifier."""

from judo_pose.analysis.role_classifier import RoleClassifier
from judo_pose.utils.keypoints import NUM_KEYPOINTS, KeypointData


def _make_judoka(
    hip_y: float = 300.0,
    shoulder_y: float = 150.0,
    bbox_bottom: float = 450.0,
) -> KeypointData:
    """Create a judoka with specific hip/shoulder positions."""
    kps = [[100.0, 200.0, 0.9] for _ in range(NUM_KEYPOINTS)]
    # Set shoulders
    kps[5] = [140.0, shoulder_y, 0.9]  # left_shoulder
    kps[6] = [180.0, shoulder_y, 0.9]  # right_shoulder
    # Set hips
    kps[11] = [140.0, hip_y, 0.9]  # left_hip
    kps[12] = [180.0, hip_y, 0.9]  # right_hip

    return KeypointData(
        keypoints=kps,
        bbox=[80.0, 50.0, 240.0, bbox_bottom],
        person_confidence=0.95,
    )


def test_classify_two_judokas():
    """Should assign tori and uke roles to exactly 2 judokas."""
    classifier = RoleClassifier()
    # Tori: lower stance (higher hip y = lower in image)
    tori = _make_judoka(hip_y=350.0, shoulder_y=200.0, bbox_bottom=500.0)
    # Uke: higher stance
    uke = _make_judoka(hip_y=250.0, shoulder_y=100.0, bbox_bottom=400.0)

    result = classifier.classify([tori, uke])
    assert len(result) == 2
    roles = {d.role for d in result}
    assert roles == {"tori", "uke"}


def test_classify_single_judoka():
    """With only one detection, role should be 'unknown'."""
    classifier = RoleClassifier()
    judoka = _make_judoka()
    result = classifier.classify([judoka])
    assert result[0].role == "unknown"


def test_classify_empty():
    """Empty list should return empty list."""
    classifier = RoleClassifier()
    result = classifier.classify([])
    assert result == []


def test_classify_three_judokas():
    """With 3 detections, all should be 'unknown'."""
    classifier = RoleClassifier()
    judokas = [_make_judoka() for _ in range(3)]
    result = classifier.classify(judokas)
    assert all(d.role == "unknown" for d in result)
