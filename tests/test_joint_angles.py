"""Tests for joint angle calculations."""


from judo_pose.analysis.joint_angles import JointAngleCalculator
from judo_pose.utils.keypoints import NUM_KEYPOINTS, KeypointData


def _make_keypoints() -> list[list[float]]:
    """Create dummy keypoints with all visible."""
    return [[100.0 + i * 10, 200.0 + i * 5, 0.9] for i in range(NUM_KEYPOINTS)]


def test_compute_angle_straight():
    """Three collinear points should give 180 degrees."""
    calc = JointAngleCalculator()
    a = [0.0, 0.0, 0.9]
    b = [1.0, 0.0, 0.9]
    c = [2.0, 0.0, 0.9]
    angle = calc.compute_angle(a, b, c)
    assert angle is not None
    assert abs(angle - 180.0) < 0.1


def test_compute_angle_right():
    """Right angle should give 90 degrees."""
    calc = JointAngleCalculator()
    a = [0.0, 1.0, 0.9]
    b = [0.0, 0.0, 0.9]
    c = [1.0, 0.0, 0.9]
    angle = calc.compute_angle(a, b, c)
    assert angle is not None
    assert abs(angle - 90.0) < 0.1


def test_compute_angle_invisible():
    """Angle should be None when keypoints are not visible."""
    calc = JointAngleCalculator()
    a = [0.0, 0.0, 0.1]  # Low confidence
    b = [1.0, 0.0, 0.9]
    c = [2.0, 0.0, 0.9]
    assert calc.compute_angle(a, b, c) is None


def test_compute_all_angles():
    """Compute all angles for a detection with visible keypoints."""
    calc = JointAngleCalculator()
    kps = _make_keypoints()
    det = KeypointData(keypoints=kps, bbox=[0, 0, 300, 400], person_confidence=0.9)

    angles = calc.compute_all_angles(det)
    assert isinstance(angles, dict)
    assert "left_elbow" in angles
    assert "right_knee" in angles


def test_get_technique_metrics():
    """Technique metrics should include expected keys."""
    calc = JointAngleCalculator()
    kps = _make_keypoints()
    det = KeypointData(keypoints=kps, bbox=[0, 0, 300, 400], person_confidence=0.9)

    metrics = calc.get_technique_metrics(det)
    assert "avg_knee_bend" in metrics
    assert "avg_hip_flexion" in metrics
    assert "torso_angle" in metrics
    assert "stance_width_ratio" in metrics


def test_compute_relative_angles():
    """Test relative angle computation between two judokas."""
    calc = JointAngleCalculator()
    kps1 = _make_keypoints()
    kps2 = _make_keypoints()

    tori = KeypointData(keypoints=kps1, bbox=[0, 0, 200, 400], person_confidence=0.9, role="tori")
    uke = KeypointData(keypoints=kps2, bbox=[150, 0, 350, 400], person_confidence=0.9, role="uke")

    relative = calc.compute_relative_angles(tori, uke)
    assert "com_distance" in relative
    assert "com_height_diff" in relative
    assert relative["com_distance"] is not None
    assert isinstance(relative["com_distance"], float)
