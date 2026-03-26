"""Judo-specific keypoint definitions and skeleton configuration."""

from dataclasses import dataclass

# Standard COCO 17 keypoints used as the base skeleton
COCO_KEYPOINTS = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]

NUM_KEYPOINTS = len(COCO_KEYPOINTS)

# Skeleton connections for visualization (pairs of keypoint indices)
SKELETON_CONNECTIONS = [
    # Head
    (0, 1),  # nose -> left_eye
    (0, 2),  # nose -> right_eye
    (1, 3),  # left_eye -> left_ear
    (2, 4),  # right_eye -> right_ear
    # Torso
    (5, 6),  # left_shoulder -> right_shoulder
    (5, 11),  # left_shoulder -> left_hip
    (6, 12),  # right_shoulder -> right_hip
    (11, 12),  # left_hip -> right_hip
    # Left arm
    (5, 7),  # left_shoulder -> left_elbow
    (7, 9),  # left_elbow -> left_wrist
    # Right arm
    (6, 8),  # right_shoulder -> right_elbow
    (8, 10),  # right_elbow -> right_wrist
    # Left leg
    (11, 13),  # left_hip -> left_knee
    (13, 15),  # left_knee -> left_ankle
    # Right leg
    (12, 14),  # right_hip -> right_knee
    (14, 16),  # right_knee -> right_ankle
]

# Keypoint groups for judo-specific analysis
UPPER_BODY_INDICES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
LOWER_BODY_INDICES = [11, 12, 13, 14, 15, 16]
ARM_INDICES = [5, 6, 7, 8, 9, 10]  # shoulders + arms
LEG_INDICES = [11, 12, 13, 14, 15, 16]
TORSO_INDICES = [5, 6, 11, 12]

# Colors for visualization (BGR format for OpenCV)
JUDOKA_COLORS = {
    "tori": (0, 0, 255),  # Red — the one executing the throw
    "uke": (255, 0, 0),  # Blue — the one receiving the throw
    "unknown": (0, 255, 0),  # Green — unclassified
}

# Per-limb colors for skeleton visualization (BGR)
LIMB_COLORS = [
    (255, 128, 0),  # head connections - orange
    (255, 128, 0),
    (255, 128, 0),
    (255, 128, 0),
    (0, 255, 255),  # torso - yellow
    (0, 255, 255),
    (0, 255, 255),
    (0, 255, 255),
    (0, 255, 0),  # left arm - green
    (0, 255, 0),
    (0, 128, 255),  # right arm - orange
    (0, 128, 255),
    (255, 0, 255),  # left leg - magenta
    (255, 0, 255),
    (255, 255, 0),  # right leg - cyan
    (255, 255, 0),
]


@dataclass
class KeypointData:
    """Represents keypoints for a single detected person."""

    keypoints: list[list[float]]  # [[x, y, confidence], ...] for each keypoint
    bbox: list[float]  # [x1, y1, x2, y2]
    person_confidence: float
    role: str = "unknown"  # 'tori', 'uke', or 'unknown'

    @property
    def num_visible(self) -> int:
        """Number of keypoints with confidence > 0.5."""
        return sum(1 for kp in self.keypoints if kp[2] > 0.5)

    @property
    def visibility_ratio(self) -> float:
        """Fraction of keypoints that are visible."""
        return self.num_visible / NUM_KEYPOINTS

    def get_keypoint(self, name: str) -> list[float]:
        """Get a keypoint by name. Returns [x, y, confidence]."""
        idx = COCO_KEYPOINTS.index(name)
        return self.keypoints[idx]

    def get_center_of_mass(self) -> tuple[float, float]:
        """Estimate center of mass from hip midpoint."""
        left_hip = self.keypoints[11]
        right_hip = self.keypoints[12]
        if left_hip[2] > 0.3 and right_hip[2] > 0.3:
            return ((left_hip[0] + right_hip[0]) / 2, (left_hip[1] + right_hip[1]) / 2)
        # Fallback to bbox center
        return ((self.bbox[0] + self.bbox[2]) / 2, (self.bbox[1] + self.bbox[3]) / 2)

    def get_torso_angle(self) -> float | None:
        """Get the angle of the torso relative to vertical (degrees).

        Returns None if key torso points are not visible.
        """
        import math

        left_shoulder = self.keypoints[5]
        right_shoulder = self.keypoints[6]
        left_hip = self.keypoints[11]
        right_hip = self.keypoints[12]

        visible = all(
            kp[2] > 0.3 for kp in [left_shoulder, right_shoulder, left_hip, right_hip]
        )
        if not visible:
            return None

        shoulder_mid = (
            (left_shoulder[0] + right_shoulder[0]) / 2,
            (left_shoulder[1] + right_shoulder[1]) / 2,
        )
        hip_mid = (
            (left_hip[0] + right_hip[0]) / 2,
            (left_hip[1] + right_hip[1]) / 2,
        )

        dx = shoulder_mid[0] - hip_mid[0]
        dy = shoulder_mid[1] - hip_mid[1]  # Note: y-axis is inverted in images

        angle = math.degrees(math.atan2(dx, -dy))  # 0 = upright, 90 = leaning right
        return angle
