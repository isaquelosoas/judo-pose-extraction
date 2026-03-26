"""Compute joint angles from keypoint data for judo technique analysis."""

import math

import numpy as np

from judo_pose.utils.keypoints import COCO_KEYPOINTS, KeypointData


class JointAngleCalculator:
    """Calculate anatomical joint angles from pose keypoints.

    Useful for analyzing judo technique quality:
    - Knee bend depth during throws
    - Hip rotation during entry (tsukuri)
    - Arm extension for grip (kumi-kata)
    - Back angle for loading phase
    """

    # Joint definitions: (parent, joint, child) keypoint names
    JOINT_DEFINITIONS = {
        "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
        "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
        "left_shoulder": ("left_hip", "left_shoulder", "left_elbow"),
        "right_shoulder": ("right_hip", "right_shoulder", "right_elbow"),
        "left_hip": ("left_shoulder", "left_hip", "left_knee"),
        "right_hip": ("right_shoulder", "right_hip", "right_knee"),
        "left_knee": ("left_hip", "left_knee", "left_ankle"),
        "right_knee": ("right_hip", "right_knee", "right_ankle"),
    }

    def __init__(self, min_confidence: float = 0.3):
        """Initialize the angle calculator.

        Args:
            min_confidence: Minimum keypoint confidence to compute angle.
        """
        self.min_confidence = min_confidence

    def compute_angle(
        self,
        point_a: list[float],
        point_b: list[float],
        point_c: list[float],
    ) -> float | None:
        """Compute the angle at point_b formed by points A-B-C.

        Args:
            point_a: First point [x, y, confidence].
            point_b: Vertex point [x, y, confidence].
            point_c: Third point [x, y, confidence].

        Returns:
            Angle in degrees (0-180), or None if points are not visible.
        """
        if any(p[2] < self.min_confidence for p in [point_a, point_b, point_c]):
            return None

        ba = np.array([point_a[0] - point_b[0], point_a[1] - point_b[1]])
        bc = np.array([point_c[0] - point_b[0], point_c[1] - point_b[1]])

        dot = float(np.dot(ba, bc))
        mag_ba = float(np.linalg.norm(ba))
        mag_bc = float(np.linalg.norm(bc))

        if mag_ba < 1e-6 or mag_bc < 1e-6:
            return None

        cos_angle = np.clip(dot / (mag_ba * mag_bc), -1.0, 1.0)
        angle = math.degrees(math.acos(cos_angle))
        return angle

    def compute_all_angles(self, detection: KeypointData) -> dict[str, float | None]:
        """Compute all defined joint angles for a detection.

        Args:
            detection: KeypointData with keypoints.

        Returns:
            Dictionary of joint name -> angle in degrees.
        """
        angles: dict[str, float | None] = {}

        for joint_name, (parent, joint, child) in self.JOINT_DEFINITIONS.items():
            parent_idx = COCO_KEYPOINTS.index(parent)
            joint_idx = COCO_KEYPOINTS.index(joint)
            child_idx = COCO_KEYPOINTS.index(child)

            angles[joint_name] = self.compute_angle(
                detection.keypoints[parent_idx],
                detection.keypoints[joint_idx],
                detection.keypoints[child_idx],
            )

        return angles

    def compute_relative_angles(
        self,
        tori: KeypointData,
        uke: KeypointData,
    ) -> dict[str, float | None]:
        """Compute angles between tori and uke for interaction analysis.

        Args:
            tori: Tori (attacker) keypoints.
            uke: Uke (defender) keypoints.

        Returns:
            Dictionary of relative angle measurements.
        """
        results: dict[str, float | None] = {}

        # Angle between torso orientations
        tori_torso = tori.get_torso_angle()
        uke_torso = uke.get_torso_angle()
        if tori_torso is not None and uke_torso is not None:
            results["torso_angle_diff"] = abs(tori_torso - uke_torso)
        else:
            results["torso_angle_diff"] = None

        # Height difference (center of mass)
        tori_com = tori.get_center_of_mass()
        uke_com = uke.get_center_of_mass()
        results["com_height_diff"] = uke_com[1] - tori_com[1]  # Positive = tori lower

        # Distance between centers of mass
        results["com_distance"] = math.dist(tori_com, uke_com)

        # Grip angle: angle from tori's wrist to uke's shoulder
        tori_right_wrist = tori.keypoints[10]
        uke_left_shoulder = uke.keypoints[5]
        if tori_right_wrist[2] > self.min_confidence and uke_left_shoulder[2] > self.min_confidence:
            dx = uke_left_shoulder[0] - tori_right_wrist[0]
            dy = uke_left_shoulder[1] - tori_right_wrist[1]
            results["sleeve_grip_angle"] = math.degrees(math.atan2(dy, dx))
        else:
            results["sleeve_grip_angle"] = None

        return results

    def get_technique_metrics(self, detection: KeypointData) -> dict[str, float | None]:
        """Extract technique-relevant metrics from a single judoka's pose.

        These metrics are useful for evaluating judo technique quality.

        Args:
            detection: KeypointData for one judoka.

        Returns:
            Dictionary of technique metrics.
        """
        angles = self.compute_all_angles(detection)

        metrics: dict[str, float | None] = {}

        # Knee bend depth (lower = deeper squat for throws)
        left_knee = angles.get("left_knee")
        right_knee = angles.get("right_knee")
        if left_knee is not None and right_knee is not None:
            metrics["avg_knee_bend"] = (left_knee + right_knee) / 2
        elif left_knee is not None:
            metrics["avg_knee_bend"] = left_knee
        elif right_knee is not None:
            metrics["avg_knee_bend"] = right_knee
        else:
            metrics["avg_knee_bend"] = None

        # Hip flexion (forward bend)
        left_hip = angles.get("left_hip")
        right_hip = angles.get("right_hip")
        if left_hip is not None and right_hip is not None:
            metrics["avg_hip_flexion"] = (left_hip + right_hip) / 2
        elif left_hip is not None:
            metrics["avg_hip_flexion"] = left_hip
        elif right_hip is not None:
            metrics["avg_hip_flexion"] = right_hip
        else:
            metrics["avg_hip_flexion"] = None

        # Torso angle
        metrics["torso_angle"] = detection.get_torso_angle()

        # Stance width (distance between ankles relative to hip width)
        left_ankle = detection.keypoints[15]
        right_ankle = detection.keypoints[16]
        left_hip_kp = detection.keypoints[11]
        right_hip_kp = detection.keypoints[12]

        if all(
            kp[2] > self.min_confidence
            for kp in [left_ankle, right_ankle, left_hip_kp, right_hip_kp]
        ):
            ankle_dist = math.dist(
                (left_ankle[0], left_ankle[1]),
                (right_ankle[0], right_ankle[1]),
            )
            hip_dist = math.dist(
                (left_hip_kp[0], left_hip_kp[1]),
                (right_hip_kp[0], right_hip_kp[1]),
            )
            metrics["stance_width_ratio"] = ankle_dist / (hip_dist + 1e-7)
        else:
            metrics["stance_width_ratio"] = None

        return metrics
