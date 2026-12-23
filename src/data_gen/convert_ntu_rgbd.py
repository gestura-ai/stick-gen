import glob
import os
from typing import Any

import numpy as np
import torch

from .convert_amass import compute_basic_physics
from .joint_utils import (
    CanonicalJoints2D,
    clean_canonical_joints,
    joints_to_v3_segments_2d,
    validate_v3_connectivity,
)
from .action_classifier import classify_action
from .metadata_extractors import build_enhanced_metadata
from .schema import ACTION_TO_IDX, ActionType
from .validator import DataValidator

# Import centralized paths config
try:
    from ..config.paths import get_path

    DEFAULT_OUTPUT_PATH = str(get_path("ntu_rgbd_canonical"))
except ImportError:
    DEFAULT_OUTPUT_PATH = "data/motions_processed/ntu_rgbd/canonical.pt"

NTU_ACTION_LABELS: dict[int, str] = {
    # Official NTU RGB+D 60 action names (1-indexed). We only use them
    # to build simple textual descriptions and coarse ActionType mapping.
    1: "drink water",
    2: "eat meal",
    3: "brushing teeth",
    4: "brushing hair",
    5: "drop object",
    6: "pickup object",
    7: "throw object",
    8: "sitting down",
    9: "standing up",
    10: "clapping",
    11: "reading",
    12: "writing",
    13: "tear paper",
    14: "wear jacket",
    15: "take off jacket",
    16: "wear shoe",
    17: "take off shoe",
    18: "wear on glasses",
    19: "take off glasses",
    20: "put on hat",
    21: "take off hat",
    22: "cheer up",
    23: "hand waving",
    24: "kicking",
    25: "reach into pocket",
    26: "hopping",
    27: "jump up",
    28: "make phone call",
    29: "play with phone",
    30: "type on keyboard",
    31: "point to something",
    32: "taking selfie",
    33: "check time",
    34: "rub hands",
    35: "nod head",
    36: "shake head",
    37: "wipe face",
    38: "salute",
    39: "put palms together",
    40: "cross hands in front",
    41: "sneeze or cough",
    42: "stagger",
    43: "falling",
    44: "touch head",
    45: "touch chest",
    46: "touch back",
    47: "touch neck",
    48: "nausea or vomiting",
    49: "use fan",
    50: "punching",
    51: "kicking other person",
    52: "pushing other person",
    53: "pat on back",
    54: "point finger at other",
    55: "hugging other person",
    56: "giving object",
    57: "touching pocket",
    58: "shaking hands",
    59: "walking towards",
    60: "walking apart",
}


def _parse_filename(path: str) -> tuple[int, int, int, int, int, int]:
    """Parse NTU file name `SssCcccPpppRrrrAaaa.skeleton`.

    Returns (setup_id, camera_id, performer_id, replication_id, action_id, ignored_idx).
    """
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    # Example: S001C001P001R001A001
    setup = int(name[1:4])
    camera = int(name[5:8])
    performer = int(name[9:12])
    replication = int(name[13:16])
    action = int(name[17:20])
    return setup, camera, performer, replication, action, 0


def _read_skeleton_file(path: str) -> np.ndarray:
    """Read a single NTU `.skeleton` file into an array [T, 25, 3].

    Follows the official NTU format (see `read_skeleton_file.m`). We keep only
    the 3D joint positions and ignore orientations and other metadata.
    For frames with multiple bodies we keep the first body only.
    """
    with open(path) as f:
        num_frames = int(f.readline())
        frames: list[np.ndarray] = []
        for _ in range(num_frames):
            num_bodies = int(f.readline())
            body_joints = None
            for _b in range(num_bodies):
                # Body info line (10 numbers), we ignore content.
                _ = f.readline()
                num_joints = int(f.readline())
                joints = []
                for _ in range(num_joints):
                    parts = f.readline().strip().split()
                    # x, y, z are first 3 floats
                    x, y, z = map(float, parts[:3])
                    joints.append((x, y, z))
                joints_arr = np.asarray(joints, dtype=np.float32)
                if body_joints is None:
                    body_joints = joints_arr
            if body_joints is None:
                # No body this frame: pad with zeros
                body_joints = np.zeros((25, 3), dtype=np.float32)
            frames.append(body_joints)
    return np.stack(frames, axis=0)  # [T, 25, 3]


# Mapping from NTU joints (0-24) to a coarse stick figure.
# We approximate torso/head and limb endpoints.
NTU_TO_STICK = {
    "head": 3,  # Head
    "neck": 2,  # Neck (SpineShoulder)
    "torso": 1,  # SpineBase (pelvis/hip)
    "left_shoulder": 4,  # ShoulderLeft
    "right_shoulder": 8,  # ShoulderRight
    "left_hip": 12,  # HipLeft
    "right_hip": 16,  # HipRight
    "left_hand": 7,  # HandLeft
    "right_hand": 11,  # HandRight
    "left_foot": 19,  # FootLeft
    "right_foot": 23,  # FootRight
}


def joints_to_stick(joints: np.ndarray) -> np.ndarray:
    """Convert [T, 25, 3] joints to [T, 20] stick lines (5 segments).

    Canonical segment format (matches src/inference/exporter.py):
        Segment 0: Torso - neck → hip (SpineShoulder → SpineBase)
        Segment 1: Left Leg - hip_center → left_foot
        Segment 2: Right Leg - hip_center → right_foot
        Segment 3: Left Arm - neck → left_hand
        Segment 4: Right Arm - neck → right_hand

    Each segment: 4 values (x1, y1, x2, y2) = 20 total per frame.
    """
    T = joints.shape[0]
    out = np.zeros((T, 5, 4), dtype=np.float32)

    # Extract joint positions (2D projection, ignoring z depth)
    neck = joints[:, NTU_TO_STICK["neck"], :2]
    torso = joints[:, NTU_TO_STICK["torso"], :2]  # SpineBase/pelvis
    l_hip = joints[:, NTU_TO_STICK["left_hip"], :2]
    r_hip = joints[:, NTU_TO_STICK["right_hip"], :2]
    lh = joints[:, NTU_TO_STICK["left_hand"], :2]
    rh = joints[:, NTU_TO_STICK["right_hand"], :2]
    lf = joints[:, NTU_TO_STICK["left_foot"], :2]
    rf = joints[:, NTU_TO_STICK["right_foot"], :2]

    # Compute hip center for leg attachment
    hip_center = (l_hip + r_hip) / 2

    # Canonical segment ordering:
    # Seg 0: Torso (neck → hip)
    out[:, 0] = np.concatenate([neck, torso], axis=-1)
    # Seg 1: Left Leg (hip → left foot)
    out[:, 1] = np.concatenate([hip_center, lf], axis=-1)
    # Seg 2: Right Leg (hip → right foot)
    out[:, 2] = np.concatenate([hip_center, rf], axis=-1)
    # Seg 3: Left Arm (neck → left hand)
    out[:, 3] = np.concatenate([neck, lh], axis=-1)
    # Seg 4: Right Arm (neck → right hand)
    out[:, 4] = np.concatenate([neck, rh], axis=-1)

    return out.reshape(T, 20)


def joints_to_v3_segments(joints: np.ndarray) -> np.ndarray:
    """Convert [T, 25, 3] joints to v3 12-segment [T, 48] representation.

    This uses the canonical v3 joint set and enforces strict connectivity via
    :func:`validate_v3_connectivity`.
    """

    if joints.ndim != 3 or joints.shape[1] < 21 or joints.shape[2] < 2:
        raise ValueError(
            "Expected joints shape [T, 25, 3] with at least 21 joints; "
            f"got {joints.shape}"
        )

    joints_2d = joints[:, :, :2].astype(np.float32)

    # Use hips to define pelvis_center so it is exactly the midpoint of the
    # pelvis_width segment, matching :func:`validate_v3_connectivity`.
    l_hip = joints_2d[:, 12]
    r_hip = joints_2d[:, 16]
    pelvis_center = 0.5 * (l_hip + r_hip)

    chest = joints_2d[:, 20]
    neck = joints_2d[:, 2]
    head_center = joints_2d[:, 3]

    l_shoulder = joints_2d[:, 4]
    l_elbow = joints_2d[:, 5]
    l_wrist = joints_2d[:, 6]
    r_shoulder = joints_2d[:, 8]
    r_elbow = joints_2d[:, 9]
    r_wrist = joints_2d[:, 10]

    l_knee = joints_2d[:, 13]
    l_ankle = joints_2d[:, 14]
    r_knee = joints_2d[:, 17]
    r_ankle = joints_2d[:, 18]

    canonical_joints: CanonicalJoints2D = {
        "pelvis_center": pelvis_center,
        "chest": chest,
        "neck": neck,
        "head_center": head_center,
        "l_shoulder": l_shoulder,
        "r_shoulder": r_shoulder,
        "l_elbow": l_elbow,
        "r_elbow": r_elbow,
        "l_wrist": l_wrist,
        "r_wrist": r_wrist,
        "l_hip": l_hip,
        "r_hip": r_hip,
        "l_knee": l_knee,
        "r_knee": r_knee,
        "l_ankle": l_ankle,
        "r_ankle": r_ankle,
    }

    # Cleaning Step: Upright Alignment, Clamping, Head Rectification
    canonical_joints = clean_canonical_joints(canonical_joints)

    segments = joints_to_v3_segments_2d(canonical_joints, flatten=True)
    validate_v3_connectivity(segments)
    return segments.astype(np.float32)


def _action_to_enum(action_id: int) -> ActionType:
    """Map NTU RGB+D action ID to ActionType.

    Uses keyword matching first, then embedding-based classification
    as fallback for semantic matching.
    """
    name = NTU_ACTION_LABELS.get(action_id, "unknown")
    s = name.lower()

    # Keyword-based matching for common actions
    if any(k in s for k in ["walk", "hopping", "jump"]):
        return ActionType.WALK
    if any(k in s for k in ["run", "stagger", "fall"]):
        return ActionType.RUN
    if any(k in s for k in ["punch", "kicking other", "push", "hug"]):
        return ActionType.FIGHT
    if any(k in s for k in ["clap", "cheer", "dance"]):
        return ActionType.DANCE

    # Fallback: Use embedding-based classifier for semantic matching
    if name != "unknown":
        try:
            return classify_action(f"A person {name}")
        except Exception:
            pass

    return ActionType.IDLE


def _build_canonical_sample(
    joints: np.ndarray, meta: dict[str, Any], fps: int = 30
) -> dict[str, Any]:
    motion_np = joints_to_v3_segments(joints)  # [T, 48]
    motion = torch.from_numpy(motion_np)
    physics = compute_basic_physics(motion, fps=fps)

    action_id = meta["action_id"]
    action_enum = _action_to_enum(action_id)
    action_idx = ACTION_TO_IDX[action_enum]
    T = motion.shape[0]
    actions = torch.full((T,), action_idx, dtype=torch.long)

    label = NTU_ACTION_LABELS.get(action_id, f"action {action_id}")
    description = f"A person performing the NTU RGB+D action: {label}."

    # Build enhanced metadata
    enhanced_meta = build_enhanced_metadata(
        motion=motion,
        fps=fps,
        description=description,
        original_fps=fps,  # NTU RGB+D is at native fps
        original_num_frames=T,
    )

    sample = {
        "description": description,
        "motion": motion,
        "physics": physics,
        "actions": actions,
        "action_label": action_enum.value,  # String label for action classification
        "camera": None,
        "source": "ntu_rgbd",
        "meta": meta,
        "enhanced_meta": enhanced_meta.model_dump(),
    }
    return sample


def convert_ntu_rgbd(
    root_dir: str, output_path: str, fps: int = 30, max_files: int = -1
) -> list[dict[str, Any]]:
    """Convert NTU RGB+D dataset to canonical format.

    Handles various directory structures:
    - root_dir/nturgb+d_skeletons/S*.skeleton
    - root_dir/ntu-rgbd/nturgb+d_skeletons/S*.skeleton
    - root_dir/ntu-rgbd-v2/nturgb+d_skeletons/S*.skeleton

    Returns:
        List of converted samples
    """
    # Try multiple possible paths for the skeleton files
    possible_patterns = [
        os.path.join(root_dir, "nturgb+d_skeletons", "S*.skeleton"),
        os.path.join(root_dir, "ntu-rgbd", "nturgb+d_skeletons", "S*.skeleton"),
        os.path.join(root_dir, "ntu-rgbd-v2", "nturgb+d_skeletons", "S*.skeleton"),
    ]

    paths = []
    for pattern in possible_patterns:
        found = sorted(glob.glob(pattern))
        if found:
            paths.extend(found)
            print(
                f"[NTU-RGB+D] Found {len(found)} skeleton files at: {os.path.dirname(pattern)}"
            )

    if not paths:
        print(f"[NTU-RGB+D] No skeleton files found in {root_dir}")
        print(f"[NTU-RGB+D] Tried patterns: {possible_patterns}")
        return []

    # Remove duplicates while preserving order
    paths = list(dict.fromkeys(paths))
    print(f"[NTU-RGB+D] Total unique skeleton files: {len(paths)}")

    if max_files > 0:
        paths = paths[:max_files]

    validator = DataValidator(fps=fps)
    samples: list[dict[str, Any]] = []

    for path in paths:
        setup, camera, performer, replication, action, _ = _parse_filename(path)
        joints = _read_skeleton_file(path)
        meta = {
            "path": os.path.relpath(path, root_dir),
            "setup_id": setup,
            "camera_id": camera,
            "performer_id": performer,
            "replication_id": replication,
            "action_id": action,
            "fps": fps,
        }
        sample = _build_canonical_sample(joints, meta, fps=fps)
        # For dataset ingestion we only require physics sanity checks; skeleton
        # consistency in 2D projection can legitimately vary across views.
        ok, score, reason = validator.check_physics_consistency(sample["physics"])
        if not ok:
            continue
        samples.append(sample)

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    torch.save(samples, output_path)
    print(f"[NTU-RGB+D] Saved {len(samples)} samples to {output_path}")

    return samples


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert NTU RGB+D to canonical schema"
    )
    parser.add_argument(
        "--ntu-root",
        type=str,
        required=True,
        help="Root of NTU_RGB_D (directory containing ntu-rgbd/ or nturgb+d_skeletons)",
    )
    parser.add_argument(
        "--output", type=str, required=True, help="Output .pt file path"
    )
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-files", type=int, default=-1)
    args = parser.parse_args()

    root = args.ntu_root
    if os.path.isdir(os.path.join(root, "nturgb+d_skeletons")):
        ntu_root = root
    else:
        ntu_root = os.path.join(root, "ntu-rgbd")

    convert_ntu_rgbd(ntu_root, args.output, fps=args.fps, max_files=args.max_files)


if __name__ == "__main__":
    main()
