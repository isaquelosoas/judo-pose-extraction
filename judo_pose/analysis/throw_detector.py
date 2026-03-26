"""Detect judo throw phases from pose sequences.

A judo throw has three phases:
1. Kuzushi (balance breaking) — disrupting uke's balance
2. Tsukuri (fitting in / entry) — positioning for the throw
3. Kake (execution) — completing the throw
"""

from dataclasses import dataclass, field
from enum import Enum

from judo_pose.analysis.joint_angles import JointAngleCalculator
from judo_pose.analysis.role_classifier import RoleClassifier
from judo_pose.utils.keypoints import KeypointData


class ThrowPhase(Enum):
    """Phases of a judo throw."""

    NEUTRAL = "neutral"  # Standing, gripping, no throw in progress
    KUZUSHI = "kuzushi"  # Balance breaking
    TSUKURI = "tsukuri"  # Entry / fitting in
    KAKE = "kake"  # Execution / completion
    LANDING = "landing"  # Post-throw landing


@dataclass
class ThrowEvent:
    """Represents a detected throw event across frames."""

    start_frame: int
    end_frame: int | None = None
    phases: list[tuple[int, ThrowPhase]] = field(default_factory=list)
    throw_type: str = "unknown"
    confidence: float = 0.0

    @property
    def duration_frames(self) -> int | None:
        """Duration of the throw in frames."""
        if self.end_frame is not None:
            return self.end_frame - self.start_frame
        return None


class ThrowPhaseDetector:
    """Detect throw phases from a sequence of pose detections.

    Uses pose dynamics (changes in joint angles, relative positions,
    and center of mass) to identify when a throw is happening and
    what phase it's in.
    """

    def __init__(
        self,
        com_velocity_threshold: float = 15.0,
        angle_change_threshold: float = 20.0,
        height_diff_threshold: float = 50.0,
        min_throw_frames: int = 3,
    ):
        """Initialize the throw phase detector.

        Args:
            com_velocity_threshold: Min center-of-mass velocity to detect motion.
            angle_change_threshold: Min angle change (degrees) to detect phase transition.
            height_diff_threshold: Min height difference (pixels) for throw detection.
            min_throw_frames: Minimum frames to consider as a throw.
        """
        self.com_velocity_threshold = com_velocity_threshold
        self.angle_change_threshold = angle_change_threshold
        self.height_diff_threshold = height_diff_threshold
        self.min_throw_frames = min_throw_frames
        self.angle_calculator = JointAngleCalculator()
        self.role_classifier = RoleClassifier()

    def detect_phase(
        self,
        current_detections: list[KeypointData],
        previous_detections: list[KeypointData] | None = None,
    ) -> ThrowPhase:
        """Detect the current throw phase from a single frame pair.

        Args:
            current_detections: Current frame detections (2 judokas).
            previous_detections: Previous frame detections.

        Returns:
            Detected throw phase.
        """
        if len(current_detections) != 2:
            return ThrowPhase.NEUTRAL

        # Classify roles
        self.role_classifier.classify(current_detections)
        tori = next((d for d in current_detections if d.role == "tori"), None)
        uke = next((d for d in current_detections if d.role == "uke"), None)

        if tori is None or uke is None:
            return ThrowPhase.NEUTRAL

        # Compute relative metrics
        relative = self.angle_calculator.compute_relative_angles(tori, uke)
        tori_metrics = self.angle_calculator.get_technique_metrics(tori)

        # Phase detection heuristics
        com_diff = relative.get("com_height_diff", 0) or 0
        com_distance = relative.get("com_distance", 0) or 0
        torso_diff = relative.get("torso_angle_diff") or 0
        knee_bend = tori_metrics.get("avg_knee_bend") or 180

        # Kake: uke is significantly higher than tori (being thrown)
        if com_diff > self.height_diff_threshold and torso_diff > 30:
            return ThrowPhase.KAKE

        # Tsukuri: tori has deep knee bend and is close to uke
        if knee_bend < 130 and com_distance < 200:
            return ThrowPhase.TSUKURI

        # Kuzushi: significant torso angle difference (balance disruption)
        if torso_diff > self.angle_change_threshold and com_distance < 250:
            return ThrowPhase.KUZUSHI

        # Check for landing (uke's hips above shoulders = on the ground)
        uke_torso = uke.get_torso_angle()
        if uke_torso is not None and abs(uke_torso) > 70:
            return ThrowPhase.LANDING

        return ThrowPhase.NEUTRAL

    def detect_throws_in_sequence(
        self,
        frame_detections: list[list[KeypointData]],
    ) -> list[ThrowEvent]:
        """Detect throw events in a sequence of frames.

        Args:
            frame_detections: List of per-frame detection lists.

        Returns:
            List of detected ThrowEvent objects.
        """
        throws: list[ThrowEvent] = []
        current_throw: ThrowEvent | None = None

        for frame_idx, detections in enumerate(frame_detections):
            prev_detections = frame_detections[frame_idx - 1] if frame_idx > 0 else None
            phase = self.detect_phase(detections, prev_detections)

            # State machine for throw detection
            if phase != ThrowPhase.NEUTRAL and current_throw is None:
                # Start of a new throw
                current_throw = ThrowEvent(
                    start_frame=frame_idx,
                    phases=[(frame_idx, phase)],
                )
            elif phase != ThrowPhase.NEUTRAL and current_throw is not None:
                # Continuing a throw
                current_throw.phases.append((frame_idx, phase))
            elif phase == ThrowPhase.NEUTRAL and current_throw is not None:
                # End of a throw
                current_throw.end_frame = frame_idx
                if len(current_throw.phases) >= self.min_throw_frames:
                    current_throw.confidence = self._compute_throw_confidence(
                        current_throw
                    )
                    current_throw.throw_type = self._classify_throw_type(current_throw)
                    throws.append(current_throw)
                current_throw = None

        # Handle throw that extends to end of sequence
        if current_throw is not None:
            current_throw.end_frame = len(frame_detections)
            if len(current_throw.phases) >= self.min_throw_frames:
                current_throw.confidence = self._compute_throw_confidence(current_throw)
                current_throw.throw_type = self._classify_throw_type(current_throw)
                throws.append(current_throw)

        return throws

    def _compute_throw_confidence(self, throw: ThrowEvent) -> float:
        """Compute confidence score for a detected throw.

        A proper throw should have kuzushi -> tsukuri -> kake progression.
        """
        phases = [p for _, p in throw.phases]
        score = 0.0

        # Has kake phase (essential for a real throw)
        if ThrowPhase.KAKE in phases:
            score += 0.4

        # Has tsukuri phase
        if ThrowPhase.TSUKURI in phases:
            score += 0.3

        # Has kuzushi phase
        if ThrowPhase.KUZUSHI in phases:
            score += 0.2

        # Phase progression is in correct order
        phase_order = [ThrowPhase.KUZUSHI, ThrowPhase.TSUKURI, ThrowPhase.KAKE]
        seen: list[ThrowPhase] = []
        for p in phases:
            last_idx = phase_order.index(seen[-1]) if seen else -1
            if p in phase_order and (not seen or phase_order.index(p) >= last_idx):
                seen.append(p)
        if len(seen) >= 2:
            score += 0.1

        return min(1.0, score)

    def _classify_throw_type(self, throw: ThrowEvent) -> str:
        """Attempt to classify the type of throw based on phase characteristics.

        This is a simplified classifier. For accurate throw classification,
        a trained model using pose sequence features would be needed.
        """
        # For now, return generic classification
        # Future: use sequence of joint angles to distinguish throws
        phases = [p for _, p in throw.phases]

        if ThrowPhase.KAKE in phases and ThrowPhase.TSUKURI in phases:
            return "nage-waza"  # Standing throw technique
        elif ThrowPhase.LANDING in phases:
            return "nage-waza (completed)"
        else:
            return "attempted-throw"

    def get_phase_summary(
        self,
        frame_detections: list[list[KeypointData]],
    ) -> dict[str, int]:
        """Get a summary of throw phases across all frames.

        Args:
            frame_detections: List of per-frame detection lists.

        Returns:
            Dictionary mapping phase names to frame counts.
        """
        phase_counts: dict[str, int] = {phase.value: 0 for phase in ThrowPhase}

        for frame_idx, detections in enumerate(frame_detections):
            prev = frame_detections[frame_idx - 1] if frame_idx > 0 else None
            phase = self.detect_phase(detections, prev)
            phase_counts[phase.value] += 1

        return phase_counts
