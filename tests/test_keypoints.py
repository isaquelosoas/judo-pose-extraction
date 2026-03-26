"""Tests for keypoint utilities."""

from judo_pose.utils.keypoints import (
    COCO_KEYPOINTS,
    NUM_KEYPOINTS,
    SKELETON_CONNECTIONS,
    KeypointData,
)


def test_coco_keypoints_count():
    """Verify we have the standard 17 COCO keypoints."""
    assert len(COCO_KEYPOINTS) == 17
    assert NUM_KEYPOINTS == 17


def test_skeleton_connections_valid():
    """All skeleton connections should reference valid keypoint indices."""
    for i, j in SKELETON_CONNECTIONS:
        assert 0 <= i < NUM_KEYPOINTS, f"Invalid index {i}"
        assert 0 <= j < NUM_KEYPOINTS, f"Invalid index {j}"


def _make_keypoints(visible: bool = True) -> list[list[float]]:
    """Create dummy keypoints for testing."""
    conf = 0.9 if visible else 0.0
    return [[100.0 + i * 10, 200.0 + i * 5, conf] for i in range(NUM_KEYPOINTS)]


def test_keypoint_data_num_visible():
    """Test visible keypoint counting."""
    kps = _make_keypoints(visible=True)
    det = KeypointData(keypoints=kps, bbox=[50, 50, 300, 400], person_confidence=0.95)
    assert det.num_visible == NUM_KEYPOINTS


def test_keypoint_data_num_visible_partial():
    """Test with some invisible keypoints."""
    kps = _make_keypoints(visible=True)
    # Make first 5 invisible
    for i in range(5):
        kps[i][2] = 0.1
    det = KeypointData(keypoints=kps, bbox=[50, 50, 300, 400], person_confidence=0.95)
    assert det.num_visible == NUM_KEYPOINTS - 5


def test_visibility_ratio():
    """Test visibility ratio calculation."""
    kps = _make_keypoints(visible=True)
    det = KeypointData(keypoints=kps, bbox=[50, 50, 300, 400], person_confidence=0.95)
    assert det.visibility_ratio == 1.0


def test_get_keypoint_by_name():
    """Test retrieving a keypoint by its name."""
    kps = _make_keypoints(visible=True)
    kps[0] = [150.0, 250.0, 0.99]  # nose
    det = KeypointData(keypoints=kps, bbox=[50, 50, 300, 400], person_confidence=0.95)

    nose = det.get_keypoint("nose")
    assert nose[0] == 150.0
    assert nose[1] == 250.0
    assert nose[2] == 0.99


def test_get_center_of_mass():
    """Test center of mass from hips."""
    kps = _make_keypoints(visible=True)
    # Set left_hip (11) and right_hip (12)
    kps[11] = [200.0, 300.0, 0.9]
    kps[12] = [220.0, 310.0, 0.9]
    det = KeypointData(keypoints=kps, bbox=[50, 50, 300, 400], person_confidence=0.95)

    com = det.get_center_of_mass()
    assert com[0] == 210.0  # midpoint x
    assert com[1] == 305.0  # midpoint y


def test_get_center_of_mass_fallback():
    """When hips are not visible, fall back to bbox center."""
    kps = _make_keypoints(visible=False)
    det = KeypointData(keypoints=kps, bbox=[100, 100, 300, 400], person_confidence=0.95)

    com = det.get_center_of_mass()
    assert com[0] == 200.0  # (100+300)/2
    assert com[1] == 250.0  # (100+400)/2


def test_get_torso_angle_upright():
    """Test torso angle for an upright pose."""
    kps = _make_keypoints(visible=True)
    # Shoulders at y=100, hips at y=250 (upright)
    kps[5] = [150.0, 100.0, 0.9]  # left_shoulder
    kps[6] = [200.0, 100.0, 0.9]  # right_shoulder
    kps[11] = [150.0, 250.0, 0.9]  # left_hip
    kps[12] = [200.0, 250.0, 0.9]  # right_hip
    det = KeypointData(keypoints=kps, bbox=[50, 50, 300, 400], person_confidence=0.95)

    angle = det.get_torso_angle()
    assert angle is not None
    assert abs(angle) < 5.0  # Should be near 0 for upright


def test_get_torso_angle_invisible():
    """Torso angle should be None when keypoints are not visible."""
    kps = _make_keypoints(visible=False)
    det = KeypointData(keypoints=kps, bbox=[50, 50, 300, 400], person_confidence=0.95)
    assert det.get_torso_angle() is None


def test_keypoint_data_default_role():
    """Default role should be 'unknown'."""
    kps = _make_keypoints()
    det = KeypointData(keypoints=kps, bbox=[50, 50, 300, 400], person_confidence=0.95)
    assert det.role == "unknown"
