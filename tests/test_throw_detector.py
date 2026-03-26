"""Tests for throw phase detection."""

from judo_pose.analysis.throw_detector import ThrowPhase, ThrowPhaseDetector
from judo_pose.utils.keypoints import NUM_KEYPOINTS, KeypointData


def _make_judoka(
    hip_y: float = 300.0,
    shoulder_y: float = 150.0,
    knee_y: float = 380.0,
    ankle_y: float = 450.0,
    x_offset: float = 0.0,
) -> KeypointData:
    """Create a judoka with configurable key positions."""
    kps = [[100.0 + x_offset, 200.0, 0.9] for _ in range(NUM_KEYPOINTS)]
    kps[5] = [140.0 + x_offset, shoulder_y, 0.9]  # left_shoulder
    kps[6] = [180.0 + x_offset, shoulder_y, 0.9]  # right_shoulder
    kps[7] = [120.0 + x_offset, (shoulder_y + hip_y) / 2, 0.9]  # left_elbow
    kps[8] = [200.0 + x_offset, (shoulder_y + hip_y) / 2, 0.9]  # right_elbow
    kps[9] = [110.0 + x_offset, hip_y - 20, 0.9]  # left_wrist
    kps[10] = [210.0 + x_offset, hip_y - 20, 0.9]  # right_wrist
    kps[11] = [145.0 + x_offset, hip_y, 0.9]  # left_hip
    kps[12] = [175.0 + x_offset, hip_y, 0.9]  # right_hip
    kps[13] = [140.0 + x_offset, knee_y, 0.9]  # left_knee
    kps[14] = [180.0 + x_offset, knee_y, 0.9]  # right_knee
    kps[15] = [135.0 + x_offset, ankle_y, 0.9]  # left_ankle
    kps[16] = [185.0 + x_offset, ankle_y, 0.9]  # right_ankle

    return KeypointData(
        keypoints=kps,
        bbox=[80.0 + x_offset, 50.0, 240.0 + x_offset, ankle_y + 10],
        person_confidence=0.95,
    )


def test_detect_neutral_phase():
    """Two standing judokas far apart should be neutral."""
    detector = ThrowPhaseDetector()
    # Two upright judokas, far apart
    j1 = _make_judoka(x_offset=0.0)
    j2 = _make_judoka(x_offset=300.0)  # Far apart

    phase = detector.detect_phase([j1, j2])
    assert phase == ThrowPhase.NEUTRAL


def test_detect_phase_single_person():
    """Single person should return neutral."""
    detector = ThrowPhaseDetector()
    j1 = _make_judoka()
    phase = detector.detect_phase([j1])
    assert phase == ThrowPhase.NEUTRAL


def test_detect_throws_empty_sequence():
    """Empty sequence should return no throws."""
    detector = ThrowPhaseDetector()
    throws = detector.detect_throws_in_sequence([])
    assert throws == []


def test_get_phase_summary():
    """Phase summary should contain all phase types."""
    detector = ThrowPhaseDetector()
    j1 = _make_judoka(x_offset=0.0)
    j2 = _make_judoka(x_offset=300.0)
    detections = [[j1, j2]] * 10

    summary = detector.get_phase_summary(detections)
    assert "neutral" in summary
    assert "kuzushi" in summary
    assert "tsukuri" in summary
    assert "kake" in summary
    assert "landing" in summary


def test_throw_event_duration():
    """Test ThrowEvent duration calculation."""
    from judo_pose.analysis.throw_detector import ThrowEvent

    event = ThrowEvent(start_frame=10, end_frame=25)
    assert event.duration_frames == 15

    event_no_end = ThrowEvent(start_frame=10)
    assert event_no_end.duration_frames is None
