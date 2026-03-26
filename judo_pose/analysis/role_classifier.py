"""Classify judoka roles: tori (attacker) vs uke (defender) based on pose."""

import math

from judo_pose.utils.keypoints import KeypointData


class RoleClassifier:
    """Classify which judoka is tori (executing throw) and which is uke (receiving).

    Uses heuristics based on relative body positions and poses:
    - Tori is typically lower (bent knees, loading uke)
    - Uke is typically higher/airborne during a throw
    - Tori's center of mass is usually lower than uke's
    - Tori's torso is more upright or forward-leaning

    For more accurate classification, this can be replaced with a trained
    classifier using pose features as input.
    """

    def __init__(
        self,
        height_weight: float = 0.4,
        torso_angle_weight: float = 0.3,
        hip_height_weight: float = 0.3,
    ):
        """Initialize the role classifier.

        Args:
            height_weight: Weight for relative vertical position heuristic.
            torso_angle_weight: Weight for torso angle heuristic.
            hip_height_weight: Weight for hip height comparison.
        """
        self.height_weight = height_weight
        self.torso_angle_weight = torso_angle_weight
        self.hip_height_weight = hip_height_weight

    def classify(self, detections: list[KeypointData]) -> list[KeypointData]:
        """Classify roles for detected judokas.

        Modifies the `role` field of each detection in-place and returns them.

        Args:
            detections: List of exactly 2 KeypointData detections.

        Returns:
            Same detections with `role` field set to 'tori' or 'uke'.
        """
        if len(detections) != 2:
            # Can't classify roles without exactly 2 judokas
            for det in detections:
                det.role = "unknown"
            return detections

        scores = [self._compute_tori_score(det) for det in detections]

        # Higher score = more likely to be tori
        if scores[0] > scores[1]:
            detections[0].role = "tori"
            detections[1].role = "uke"
        else:
            detections[0].role = "uke"
            detections[1].role = "tori"

        return detections

    def _compute_tori_score(self, detection: KeypointData) -> float:
        """Compute a score indicating how likely this person is the tori.

        Higher score = more likely tori. Combines multiple heuristics.
        """
        score = 0.0
        weight_sum = 0.0

        # 1. Vertical position: tori tends to be lower in the image (higher y)
        com = detection.get_center_of_mass()
        # Normalize: higher y (lower in image) = higher tori score
        bbox_h = detection.bbox[3] - detection.bbox[1]
        if bbox_h > 0:
            relative_y = com[1] / (detection.bbox[3] + 1e-7)
            score += self.height_weight * relative_y
            weight_sum += self.height_weight

        # 2. Torso angle: tori is typically more upright or leaning forward
        torso_angle = detection.get_torso_angle()
        if torso_angle is not None:
            # Upright = 0 degrees, horizontal = 90 degrees
            # Tori is more likely upright (low angle)
            uprightness = max(0, 1.0 - abs(torso_angle) / 90.0)
            score += self.torso_angle_weight * uprightness
            weight_sum += self.torso_angle_weight

        # 3. Hip height relative to bbox: tori's hips are lower
        left_hip = detection.keypoints[11]
        right_hip = detection.keypoints[12]
        if left_hip[2] > 0.3 and right_hip[2] > 0.3:
            hip_y = (left_hip[1] + right_hip[1]) / 2
            # Hips closer to bottom of bbox = more grounded = more tori-like
            if bbox_h > 0:
                hip_ratio = (hip_y - detection.bbox[1]) / bbox_h
                score += self.hip_height_weight * hip_ratio
                weight_sum += self.hip_height_weight

        if weight_sum > 0:
            return score / weight_sum
        return 0.5  # Uncertain

    def classify_with_context(
        self,
        current: list[KeypointData],
        previous: list[KeypointData] | None = None,
    ) -> list[KeypointData]:
        """Classify roles using current and previous frame context.

        Uses temporal consistency to maintain role assignments across frames.

        Args:
            current: Current frame detections.
            previous: Previous frame detections (with roles assigned).

        Returns:
            Detections with roles assigned.
        """
        self.classify(current)

        if previous is not None and len(previous) == 2 and len(current) == 2:
            # Check if roles should be swapped for temporal consistency
            # Compare positions to match identities across frames
            prev_tori = next((d for d in previous if d.role == "tori"), None)
            prev_uke = next((d for d in previous if d.role == "uke"), None)

            if prev_tori is not None and prev_uke is not None:
                curr_0_com = current[0].get_center_of_mass()
                curr_1_com = current[1].get_center_of_mass()
                prev_tori_com = prev_tori.get_center_of_mass()

                dist_0_to_tori = math.dist(curr_0_com, prev_tori_com)
                dist_1_to_tori = math.dist(curr_1_com, prev_tori_com)

                # If detection 0 is closer to previous tori position, it's likely tori
                if dist_0_to_tori < dist_1_to_tori:
                    current[0].role = "tori"
                    current[1].role = "uke"
                else:
                    current[0].role = "uke"
                    current[1].role = "tori"

        return current
