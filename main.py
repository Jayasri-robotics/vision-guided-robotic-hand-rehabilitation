
import math
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ==================================================
# SETTINGS
# ==================================================

MODEL_PATH = Path("models/hand_landmarker.task")
FACE_MODEL_PATH = Path("models/haarcascade_frontalface_default.xml")

WINDOW_NAME = "Vision Guided Robotic Rehabilitation"

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720

CONFIDENCE_THRESHOLD = 0.70
SMOOTHING_FACTOR = 0.45
ANGLE_DEADBAND_DEG = 2.0
ROM_NOISE_THRESHOLD = 4.0
FACE_DETECTION_INTERVAL = 8

STATE_CONFIRM_FRAMES = 4
HAND_CONFIRM_FRAMES = 5
HAND_MISSING_FRAMES = 3

# Pinch detection
PINCH_CLOSE_RATIO = 0.45
PINCH_OPEN_RATIO = 0.60
PINCH_CONFIRM_FRAMES = 3
PINCH_COOLDOWN_SEC = 0.50

PINCH_MIN_EXTENDED_FINGERS = 2
PINCH_FINGER_ANGLE_THRESHOLD = 145

FINGER_EXTENDED_ANGLE_DEG = 150.0

MIN_MOVEMENT_SEC = 0.15
MAX_MOVEMENT_SEC = 6.00


ABDUCTION_OPEN_RATIO = 0.60
ADDUCTION_CLOSE_RATIO = 0.45
SPREAD_CONFIRM_FRAMES = 3

# ==================================================
# HAND CONNECTIONS & FINGER DEFINITIONS
# ==================================================

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17),
    (17, 18), (18, 19), (19, 20)
]

FINGER_JOINTS = {
    "INDEX": [
        ("MCP", (0, 5, 6)),
        ("PIP", (5, 6, 7)),
        ("DIP", (6, 7, 8))
    ],
    "MIDDLE": [
        ("MCP", (0, 9, 10)),
        ("PIP", (9, 10, 11)),
        ("DIP", (10, 11, 12))
    ],
    "RING": [
        ("MCP", (0, 13, 14)),
        ("PIP", (13, 14, 15)),
        ("DIP", (14, 15, 16))
    ],
    "LITTLE": [
        ("MCP", (0, 17, 18)),
        ("PIP", (17, 18, 19)),
        ("DIP", (18, 19, 20))
    ],
    "THUMB": [
        ("MCP", (1, 2, 3)),
        ("IP", (2, 3, 4))
    ]
}

FINGER_NAMES = ["Index", "Middle", "Ring", "Little", "Thumb"]

PINCH_FINGERS = ("INDEX", "MIDDLE", "RING", "LITTLE")
PINCH_TIP_IDS = {"INDEX": 8, "MIDDLE": 12, "RING": 16, "LITTLE": 20}

EXERCISE_NAMES = [
    "FINGER EXTENSION",
    "FIST FLEXION",
    "THUMB-INDEX PINCH",
    "THUMB-MIDDLE PINCH",
    "THUMB-RING PINCH",
    "THUMB-LITTLE PINCH",
    "FINGER ABDUCTION",
    "FINGER ADDUCTION"
]

# ==================================================
# STATE TRACKING
# ==================================================

def create_hand_state():

    return {
        "detected": False,
        "confirm_count": 0,
        "missing_count": 0,
        "landmarks": None,

        "state": "UNKNOWN",
        "pending_state": "UNKNOWN",
        "state_frames": 0,

        "rep_count": 0,
        "movement_start_time": None,
        "last_state_change": None,
        "opening_time": None,
        "closing_time": None,
        "cycle_times": deque(maxlen=15),

        "joint_angles": {},
        "joint_angle_history": {},
        "min_angles": {},
        "max_angles": {},
        "consistency_history": deque(maxlen=20),

        "exercise_name": "WAITING",

        "exercise_reps": {
            name: 0 for name in EXERCISE_NAMES
        },

        "exercise_rom": {
            name: None for name in EXERCISE_NAMES
        },

        "exercise_start_times": {
            name: None for name in EXERCISE_NAMES
        },

        "exercise_duration": {
            name: 0.0 for name in EXERCISE_NAMES
        },

        "exercise_start_angles": None,

        # Each thumb-to-finger pinch has independent cycle tracking.
        "pinch_states": {
            finger: {
                "active": False,
                "ready": True,
                "frames": 0,
                "last_time": 0.0,
                "open_ratio": None
            }
            for finger in PINCH_FINGERS
        },
        "pinch_target": None,
        "pinch_ratio": 1.0,
        "pinch_other_extended": 0,


        # Abduction / Adduction tracking
        "finger_spread_ratio": 0.0,
        "spread_phase": "UNKNOWN",
        "spread_candidate": "UNKNOWN",
        "spread_frames": 0,
        "spread_history": deque(maxlen=5)
    }


HAND_STATES = {
    "Left": create_hand_state(),
    "Right": create_hand_state()
}


# ==================================================
# MATH HELPERS
# ==================================================

def calculate_angle(a, b, c):

    ba = (
        a[0] - b[0],
        a[1] - b[1],
        a[2] - b[2]
    )

    bc = (
        c[0] - b[0],
        c[1] - b[1],
        c[2] - b[2]
    )

    dot_product = sum(
        ba[i] * bc[i] for i in range(3)
    )

    mag_ba = math.sqrt(sum(v * v for v in ba))
    mag_bc = math.sqrt(sum(v * v for v in bc))

    if mag_ba * mag_bc == 0:
        return 0.0

    cos_angle = max(
        -1.0,
        min(1.0, dot_product / (mag_ba * mag_bc))
    )

    return math.degrees(math.acos(cos_angle))


def landmark_distance(a, b):

    return math.sqrt(
        (a[0] - b[0]) ** 2 +
        (a[1] - b[1]) ** 2
    )


# ==================================================
# LANDMARK SMOOTHING
# ==================================================

def smooth_landmarks(prev_lms, new_lms, alpha=SMOOTHING_FACTOR):
    """Fast adaptive smoothing that reduces skeleton lag while limiting jitter."""
    if prev_lms is None or len(prev_lms) != len(new_lms):
        return list(new_lms)

    smoothed = []
    for previous, current in zip(prev_lms, new_lms):
        movement = math.sqrt(
            (current[0] - previous[0]) ** 2 +
            (current[1] - previous[1]) ** 2
        )

        if movement > 0.015:
            adaptive_alpha = 0.95
        elif movement > 0.005:
            adaptive_alpha = 0.88
        else:
            adaptive_alpha = 0.78

        smoothed.append(tuple(
            adaptive_alpha * current[i] +
            (1.0 - adaptive_alpha) * previous[i]
            for i in range(3)
        ))

    return smoothed


# ==================================================
# HAND STATE DETECTION
# ==================================================

def count_extended_fingers(landmarks):

    finger_tips = [8, 12, 16, 20]
    finger_pips = [6, 10, 14, 18]

    return sum(
        1
        for tip, pip in zip(finger_tips, finger_pips)
        if landmarks[tip][1] < landmarks[pip][1] - 0.015
    )


def count_extended_fingers_by_angle(landmarks):

    finger_triplets = [
        (5, 6, 8),
        (9, 10, 12),
        (13, 14, 16),
        (17, 18, 20)
    ]

    extended = 0

    for mcp, pip, tip in finger_triplets:

        angle = calculate_angle(
            landmarks[mcp],
            landmarks[pip],
            landmarks[tip]
        )

        if angle >= FINGER_EXTENDED_ANGLE_DEG:
            extended += 1

    return extended


def determine_hand_state(landmarks):

    y_extended = count_extended_fingers(landmarks)
    angle_extended = count_extended_fingers_by_angle(landmarks)

    open_fingers = (
        max(y_extended, angle_extended)
        if angle_extended >= 2
        else min(y_extended, angle_extended)
    )

    if open_fingers >= 3:
        return "OPEN"

    elif open_fingers <= 1:
        return "CLOSED"

    return "PARTIAL"


# ==================================================
# PINCH VALIDATION
# ==================================================

def count_other_extended_fingers(landmarks, target_finger):
    """Count extended non-target fingers for a distinct thumb pinch."""
    triplets = {
        "INDEX": {"MIDDLE": (9, 10, 12), "RING": (13, 14, 16), "LITTLE": (17, 18, 20)},
        "MIDDLE": {"INDEX": (5, 6, 8), "RING": (13, 14, 16), "LITTLE": (17, 18, 20)},
        "RING": {"INDEX": (5, 6, 8), "MIDDLE": (9, 10, 12), "LITTLE": (17, 18, 20)},
        "LITTLE": {"INDEX": (5, 6, 8), "MIDDLE": (9, 10, 12), "RING": (13, 14, 16)}
    }
    count = 0
    for mcp, pip, tip in triplets[target_finger].values():
        angle = calculate_angle(landmarks[mcp], landmarks[pip], landmarks[tip])
        if angle >= PINCH_FINGER_ANGLE_THRESHOLD:
            count += 1
    return count


def calculate_pinch_ratios(landmarks):
    palm_width = landmark_distance(landmarks[5], landmarks[17])
    if palm_width < 1e-6:
        return {finger: 1.0 for finger in PINCH_FINGERS}
    return {
        finger: landmark_distance(landmarks[4], landmarks[tip]) / palm_width
        for finger, tip in PINCH_TIP_IDS.items()
    }


# ==================================================
# EXERCISE MEASUREMENTS
# ==================================================

def calculate_finger_spread(landmarks):

    palm_width = landmark_distance(
        landmarks[5],
        landmarks[17]
    )

    if palm_width < 1e-6:
        return 0.0

    adjacent_pairs = [
        (8, 12),
        (12, 16),
        (16, 20)
    ]

    gaps = []

    for a, b in adjacent_pairs:

        gap = landmark_distance(
            landmarks[a],
            landmarks[b]
        )

        gaps.append(gap / palm_width)

    return float(np.mean(gaps))


# ==================================================
# EXERCISE CLASSIFICATION
# ==================================================

def classify_exercise(landmarks, previous_pinch_target=None, hand_label=None):
    """Classify the current hand pose and reject ordinary fist closing as pinch."""
    extended_count = count_extended_fingers(landmarks)
    pinch_ratios = calculate_pinch_ratios(landmarks)
    hand_state = determine_hand_state(landmarks)

    # A closed fist must never be classified as a pinch, even if fingertips
    # happen to overlap in the camera image during normal open/close motion.
    candidates = []
    if hand_state != "CLOSED":
        for finger in PINCH_FINGERS:
            ratio = pinch_ratios[finger]
            other_extended = count_other_extended_fingers(landmarks, finger)
            if (ratio <= PINCH_CLOSE_RATIO and
                    other_extended >= PINCH_MIN_EXTENDED_FINGERS):
                candidates.append((ratio, finger, other_extended))

    if candidates:
        ratio, target, other_extended = min(candidates, key=lambda item: item[0])
        return f"THUMB-{target} PINCH", target, ratio, other_extended

    spread_ratio = calculate_finger_spread(landmarks)
    if extended_count >= 3:
        if spread_ratio >= ABDUCTION_OPEN_RATIO:
            return "FINGER ABDUCTION", None, min(pinch_ratios.values()), 0
        if spread_ratio <= ADDUCTION_CLOSE_RATIO:
            return "FINGER ADDUCTION", None, min(pinch_ratios.values()), 0
        return "FINGER EXTENSION", None, min(pinch_ratios.values()), 0

    if extended_count <= 1:
        return "FIST FLEXION", None, min(pinch_ratios.values()), 0

    return "TRANSITION", None, min(pinch_ratios.values()), 0


# ==================================================
# EXERCISE ROM & CONSISTENCY
# ==================================================

def mean_angle_change(start_angles, current_angles):

    if not start_angles:
        return None

    changes = [
        abs(current_angles[key] - start_angles[key])
        for key in start_angles
        if key in current_angles
    ]

    return float(np.mean(changes)) if changes else None


def calculate_rep_finger_roms(
    start_angles,
    current_angles
):

    if not start_angles:
        return {}

    rep_roms = {}

    for finger, joints in FINGER_JOINTS.items():

        changes = []

        for joint_name, _ in joints:

            key = f"{finger}_{joint_name}"

            if key in start_angles and key in current_angles:

                changes.append(
                    abs(
                        current_angles[key] -
                        start_angles[key]
                    )
                )

        if changes:

            rep_roms[finger.capitalize()] = float(
                np.mean(changes)
            )

    return rep_roms


def calculate_finger_consistency(hand_label, finger_name):

    history = HAND_STATES[hand_label]["consistency_history"]

    if len(history) < 2:
        return None

    values = [
        rep[finger_name]
        for rep in history
        if finger_name in rep
    ]

    if len(values) < 2:
        return None

    mean_val = np.mean(values)

    if mean_val == 0:
        return 100.0

    cv = (np.std(values) / mean_val) * 100.0

    return max(
        0.0,
        min(100.0, 100.0 - cv)
    )


def calculate_overall_consistency(hand_label):

    scores = [
        score
        for finger in FINGER_NAMES
        if (
            score := calculate_finger_consistency(
                hand_label,
                finger
            )
        ) is not None
    ]

    return float(np.mean(scores)) if scores else None


# ==================================================
# UI DRAWING HELPERS
# ==================================================

def draw_panel_background(
    frame,
    x,
    y,
    w,
    h,
    alpha=0.55
):

    x1 = max(0, int(x))
    y1 = max(0, int(y))
    x2 = min(frame.shape[1], int(x + w))
    y2 = min(frame.shape[0], int(y + h))

    if x2 <= x1 or y2 <= y1:
        return

    roi = frame[y1:y2, x1:x2]

    dark_box = np.full_like(
        roi,
        (20, 20, 20)
    )

    cv2.addWeighted(
        dark_box,
        alpha,
        roi,
        1.0 - alpha,
        0,
        dst=roi
    )

    cv2.rectangle(
        frame,
        (x1, y1),
        (x2, y2),
        (90, 90, 90),
        1
    )


def put_text(
    frame,
    text,
    x,
    y,
    color=(255, 255, 255),
    scale=0.45,
    thickness=1
):

    cv2.putText(
        frame,
        str(text),
        (int(x), int(y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        color,
        thickness,
        cv2.LINE_8
    )


def draw_skeleton(frame, landmarks):

    h, w, _ = frame.shape

    pts = [
        (int(lm[0] * w), int(lm[1] * h))
        for lm in landmarks
    ]

    for start_idx, end_idx in HAND_CONNECTIONS:

        cv2.line(
            frame,
            pts[start_idx],
            pts[end_idx],
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    for pt in pts:
        cv2.circle(
            frame,
            pt,
            4,
            (0, 0, 255),
            -1,
            cv2.LINE_AA
        )


# ==================================================
# CONSISTENCY PANEL
# ==================================================

def draw_consistency_panel(
    frame,
    hand_label,
    x,
    y,
    w=215
):

    h = 210

    draw_panel_background(frame, x, y, w, h)

    history_count = len(
        HAND_STATES[hand_label]["consistency_history"]
    )

    overall = calculate_overall_consistency(hand_label)

    put_text(
        frame,
        "CONSISTENCY",
        x + 10,
        y + 22,
        (0, 255, 255),
        0.48,
        2
    )

    put_text(
        frame,
        f"REPS: {history_count}/20",
        x + 10,
        y + 42,
        (220, 220, 220),
        0.36,
        1
    )

    overall_text = (
        f"{overall:.0f}%"
        if overall is not None
        else "--"
    )

    put_text(
        frame,
        f"OVERALL: {overall_text}",
        x + 105,
        y + 42,
        (0, 255, 0),
        0.36,
        1
    )

    cv2.line(
        frame,
        (x + 10, y + 52),
        (x + w - 10, y + 52),
        (140, 140, 140),
        1
    )

    put_text(
        frame,
        "FINGER",
        x + 12,
        y + 68,
        (255, 255, 0),
        0.38,
        1
    )

    put_text(
        frame,
        "SCORE",
        x + 135,
        y + 68,
        (255, 255, 0),
        0.38,
        1
    )

    cv2.line(
        frame,
        (x + 10, y + 75),
        (x + w - 10, y + 75),
        (140, 140, 140),
        1
    )

    row_y = y + 95

    for finger in FINGER_NAMES:

        score = calculate_finger_consistency(
            hand_label,
            finger
        )

        score_str = (
            f"{score:.1f}%"
            if score is not None
            else "--"
        )

        score_color = (
            (0, 255, 255)
            if score is not None
            else (180, 180, 180)
        )

        put_text(
            frame,
            finger.upper(),
            x + 12,
            row_y,
            (255, 255, 255),
            0.38,
            1
        )

        put_text(
            frame,
            score_str,
            x + 135,
            row_y,
            score_color,
            0.38,
            1
        )

        row_y += 22


# ==================================================
# EXERCISE DASHBOARD
# ==================================================

def draw_exercise_panel(frame):
    x, y, w, h = 445, 445, 390, 245
    draw_panel_background(frame, x, y, w, h, alpha=0.68)
    put_text(frame, "EXERCISE RECOGNITION", x + 12, y + 22, (0, 255, 255), 0.48, 2)
    mid_x = x + (w // 2)
    cv2.line(frame, (mid_x, y + 32), (mid_x, y + h - 8), (110, 110, 110), 1)

    columns = [("Left", x + 12), ("Right", mid_x + 10)]
    rows = [
        ("EXT", "FINGER EXTENSION"),
        ("FIST", "FIST FLEXION"),
        ("T-IDX", "THUMB-INDEX PINCH"),
        ("T-MID", "THUMB-MIDDLE PINCH"),
        ("T-RNG", "THUMB-RING PINCH"),
        ("T-LTL", "THUMB-LITTLE PINCH"),
        ("ABD", "FINGER ABDUCTION"),
        ("ADD", "FINGER ADDUCTION")
    ]

    for hand_label, col_x in columns:
        data = HAND_STATES[hand_label]
        status = data["exercise_name"] if data["detected"] else "NOT DETECTED"
        status_color = (0, 255, 0) if data["detected"] else (160, 160, 160)
        put_text(frame, f"{hand_label.upper()}: {status}"[:27], col_x, y + 43, status_color, 0.27, 1)
        put_text(frame, "EXERCISE       REPS    ROM", col_x, y + 63, (180, 255, 100), 0.25, 1)
        cv2.line(frame, (col_x, y + 68), (col_x + 170, y + 68), (110, 110, 110), 1)
        row_y = y + 88
        for short_label, key in rows:
            reps = data["exercise_reps"][key]
            rom_val = data["exercise_rom"][key]
            rom_text = "--" if rom_val is None else f"{rom_val:.0f}%" if "PINCH" in key or key in ("FINGER ABDUCTION", "FINGER ADDUCTION") else f"{rom_val:.0f}d"
            put_text(frame, f"{short_label:<6} {reps:>3}   {rom_text:>4}", col_x, row_y, (240, 240, 240), 0.27, 1)
            row_y += 18


# ==================================================
# HAND DASHBOARD
# ==================================================

def draw_hand_dashboard(frame, hand_label, x):

    data = HAND_STATES[hand_label]

    panel_w = 200

    put_text(
        frame,
        f"{hand_label.upper()} HAND",
        x,
        42,
        (0, 255, 255),
        0.75,
        2
    )

    put_text(
        frame,
        f"REP: {data['rep_count']}",
        x,
        72,
        (255, 255, 255),
        0.50,
        2
    )

    if data["detected"]:

        put_text(
            frame,
            "DETECTED",
            x,
            96,
            (0, 255, 0),
            0.38,
            1
        )

        state_val = data["state"]

        state_color = (
            (0, 255, 255)
            if state_val == "PARTIAL"
            else (230, 230, 230)
        )

        put_text(
            frame,
            f"STATE: {state_val}",
            x + 95,
            96,
            state_color,
            0.38,
            1
        )

    else:

        put_text(
            frame,
            "NOT DETECTED",
            x,
            96,
            (0, 0, 255),
            0.38,
            1
        )

        return

    # JOINT ANGLES / ROM

    angles_y = 115
    angles_h = 395

    draw_panel_background(
        frame,
        x,
        angles_y,
        panel_w,
        angles_h
    )

    put_text(
        frame,
        "JOINT ANGLES / ROM",
        x + 10,
        angles_y + 22,
        (0, 255, 255),
        0.46,
        2
    )

    curr_y = angles_y + 45

    for finger, joints in FINGER_JOINTS.items():

        put_text(
            frame,
            finger,
            x + 10,
            curr_y,
            (180, 255, 100),
            0.38,
            1
        )

        curr_y += 17

        for j_name, _ in joints:

            key = f"{finger}_{j_name}"

            ang = int(
                data["joint_angles"].get(key, 0)
            )

            raw_rom = (
                data["max_angles"].get(key, ang)
                - data["min_angles"].get(key, ang)
            )

            rom = (
                int(raw_rom)
                if raw_rom >= ROM_NOISE_THRESHOLD
                else 0
            )

            put_text(
                frame,
                f"{j_name}: {ang}",
                x + 22,
                curr_y,
                (255, 255, 255),
                0.36,
                1
            )

            put_text(
                frame,
                f"ROM: {rom}",
                x + 105,
                curr_y,
                (0, 255, 255),
                0.36,
                1
            )

            curr_y += 16

        curr_y += 5

    # MOVEMENT SPEED

    speed_y = angles_y + angles_h + 10
    speed_h = 115

    draw_panel_background(
        frame,
        x,
        speed_y,
        panel_w,
        speed_h
    )

    put_text(
        frame,
        "MOVEMENT SPEED",
        x + 10,
        speed_y + 22,
        (0, 255, 255),
        0.46,
        2
    )

    open_str = (
        f"{data['opening_time']:.2f} s"
        if data["opening_time"] is not None
        else "--"
    )

    close_str = (
        f"{data['closing_time']:.2f} s"
        if data["closing_time"] is not None
        else "--"
    )

    avg_cycle = (
        f"{np.mean(data['cycle_times']):.2f} s"
        if len(data["cycle_times"]) > 0
        else "--"
    )

    put_text(
        frame,
        f"OPENING TIME: {open_str}",
        x + 10,
        speed_y + 48,
        (255, 255, 255),
        0.38,
        1
    )

    put_text(
        frame,
        f"CLOSING TIME: {close_str}",
        x + 10,
        speed_y + 72,
        (255, 255, 255),
        0.38,
        1
    )

    put_text(
        frame,
        f"AVERAGE CYCLE: {avg_cycle}",
        x + 10,
        speed_y + 96,
        (0, 255, 100),
        0.38,
        1
    )

    consistency_x = (
        x + panel_w + 10
        if hand_label == "Left"
        else x - 225
    )

    draw_consistency_panel(
        frame,
        hand_label,
        consistency_x,
        angles_y,
        w=215
    )


# ==================================================
# PINCH REP COUNTING
# ==================================================

def update_pinch_tracking(data, exercise_name, pinch_ratios, other_extended_by_finger, now):
    """Count one rep per confirmed close-and-release cycle for each finger."""
    if not data["detected"]:
        for finger in PINCH_FINGERS:
            data["pinch_states"][finger]["frames"] = 0
        return

    for finger in PINCH_FINGERS:
        state = data["pinch_states"][finger]
        ratio = pinch_ratios[finger]
        key = f"THUMB-{finger} PINCH"

        # Releasing the target finger rearms only that finger's counter.
        if ratio >= PINCH_OPEN_RATIO:
            if state["active"]:
                state["active"] = False
            state["ready"] = True
            state["frames"] = 0
            state["open_ratio"] = max(state["open_ratio"] or 0.0, ratio)
            continue

        valid_target = (
            exercise_name == key
            and ratio <= PINCH_CLOSE_RATIO
            and other_extended_by_finger[finger] >= PINCH_MIN_EXTENDED_FINGERS
        )

        if valid_target and state["ready"]:
            state["frames"] += 1
            if (state["frames"] >= PINCH_CONFIRM_FRAMES and
                    now - state["last_time"] >= PINCH_COOLDOWN_SEC):
                state["active"] = True
                state["ready"] = False
                state["last_time"] = now
                data["exercise_reps"][key] += 1
                open_ratio = state["open_ratio"]
                if open_ratio is not None:
                    data["exercise_rom"][key] = max(0.0, (open_ratio - ratio) * 100.0)
                state["open_ratio"] = None
        else:
            state["frames"] = 0


# ==================================================
# ABDUCTION / ADDUCTION REP COUNTING
# ==================================================

def update_spread_tracking(data, landmarks):

    # Median filtering reduces single-frame landmark jumps.
    raw_spread = calculate_finger_spread(landmarks)
    history = data["spread_history"]
    history.append(raw_spread)
    spread_ratio = float(np.median(history))
    data["finger_spread_ratio"] = spread_ratio

    # Require the fingers to be reasonably extended before measuring
    # abduction/adduction; this prevents curled fingers being counted.
    y_extended = count_extended_fingers(landmarks)
    angle_extended = count_extended_fingers_by_angle(landmarks)
    extended_count = max(y_extended, angle_extended)

    if extended_count < 3:
        data["spread_frames"] = 0
        data["spread_candidate"] = "UNKNOWN"
        return

    # Hysteresis: the neutral band between thresholds does not change
    # the current phase and therefore cannot create a false repetition.
    if spread_ratio >= ABDUCTION_OPEN_RATIO:
        candidate = "ABDUCTION"
    elif spread_ratio <= ADDUCTION_CLOSE_RATIO:
        candidate = "ADDUCTION"
    else:
        data["spread_frames"] = 0
        data["spread_candidate"] = "UNKNOWN"
        return

    if candidate == data["spread_candidate"]:
        data["spread_frames"] += 1
    else:
        data["spread_candidate"] = candidate
        data["spread_frames"] = 1

    if data["spread_frames"] < SPREAD_CONFIRM_FRAMES:
        return

    previous_phase = data["spread_phase"]

    # First stable pose establishes the baseline; it is not a repetition.
    if previous_phase == "UNKNOWN":
        data["spread_phase"] = candidate
        data["spread_frames"] = 0
        data["spread_candidate"] = candidate
        return

    if candidate == previous_phase:
        data["spread_frames"] = 0
        return

    if previous_phase == "ABDUCTION" and candidate == "ADDUCTION":
        data["exercise_reps"]["FINGER ADDUCTION"] += 1
        data["exercise_rom"]["FINGER ADDUCTION"] = spread_ratio * 100.0

    elif previous_phase == "ADDUCTION" and candidate == "ABDUCTION":
        data["exercise_reps"]["FINGER ABDUCTION"] += 1
        data["exercise_rom"]["FINGER ABDUCTION"] = spread_ratio * 100.0

    data["spread_phase"] = candidate
    data["spread_frames"] = 0
    data["spread_candidate"] = candidate


# ==================================================
# HAND METRICS UPDATE
# ==================================================

def update_hand_metrics(hand_label, raw_landmarks, now, dt):

    data = HAND_STATES[hand_label]

    lms = smooth_landmarks(
        data["landmarks"],
        raw_landmarks
    )

    data["landmarks"] = lms

    # 1. EXERCISE RECOGNITION

    previous_target = data.get("pinch_target")
    exercise_name, pinch_target, pinch_ratio, other_extended = classify_exercise(
        lms, previous_target, hand_label
    )
    data["exercise_name"] = exercise_name
    data["pinch_target"] = pinch_target
    data["pinch_ratio"] = pinch_ratio
    data["pinch_other_extended"] = other_extended

    # Update every pair on every frame, so each finger has its own release/rearm cycle.
    pinch_ratios = calculate_pinch_ratios(lms)
    other_extended_by_finger = {
        finger: count_other_extended_fingers(lms, finger)
        for finger in PINCH_FINGERS
    }
    update_pinch_tracking(data, exercise_name, pinch_ratios, other_extended_by_finger, now)

    # 3. ABDUCTION / ADDUCTION TRACKING

    update_spread_tracking(
        data,
        lms
    )

    # 5. JOINT ANGLE CALCULATION

    for finger, joints in FINGER_JOINTS.items():

        for j_name, (i1, i2, i3) in joints:

            key = f"{finger}_{j_name}"

            raw_angle = calculate_angle(
                lms[i1],
                lms[i2],
                lms[i3]
            )

            prev_angle = data["joint_angles"].get(
                key,
                raw_angle
            )

            if hand_label == "Left":
                # Median filtering removes isolated landmark jumps on the
                # left hand; adaptive smoothing keeps real movement responsive.
                history = data["joint_angle_history"].setdefault(
                    key,
                    deque(maxlen=5)
                )
                history.append(raw_angle)
                filtered_angle = float(np.median(history))
                angle_delta = abs(filtered_angle - prev_angle)

                if angle_delta < ANGLE_DEADBAND_DEG:
                    angle = prev_angle
                else:
                    alpha = 0.28 if angle_delta < 8.0 else 0.52
                    angle = (
                        alpha * filtered_angle
                        + (1.0 - alpha) * prev_angle
                    )
            else:
                # Preserve the existing right-hand calculation.
                angle = (
                    prev_angle
                    if abs(raw_angle - prev_angle) < ANGLE_DEADBAND_DEG
                    else raw_angle
                )

            data["joint_angles"][key] = angle

            if key not in data["min_angles"]:

                data["min_angles"][key] = angle
                data["max_angles"][key] = angle

            else:

                data["min_angles"][key] = min(
                    data["min_angles"][key],
                    angle
                )

                data["max_angles"][key] = max(
                    data["max_angles"][key],
                    angle
                )

                if abs(angle - prev_angle) < ANGLE_DEADBAND_DEG:

                    data["min_angles"][key] += (
                        0.003 *
                        (
                            angle -
                            data["min_angles"][key]
                        )
                    )

                    data["max_angles"][key] -= (
                        0.003 *
                        (
                            data["max_angles"][key] -
                            angle
                        )
                    )

    # 6. OPEN / PARTIAL / CLOSED STATE

    detected_state = determine_hand_state(lms)

    if (
        data["state"] in ("OPEN", "CLOSED")
        and detected_state != data["state"]
    ):

        if data["movement_start_time"] is None:
            data["movement_start_time"] = now

    elif detected_state == data["state"]:

        data["movement_start_time"] = None

    if detected_state == data["pending_state"]:

        data["state_frames"] += 1

    else:

        data["pending_state"] = detected_state
        data["state_frames"] = 1

    if (
        data["state_frames"] >= STATE_CONFIRM_FRAMES
        and detected_state in ("OPEN", "PARTIAL", "CLOSED")
    ):

        prev_state = data["state"]

        if prev_state != detected_state:

            ref_start = (
                data["movement_start_time"]
                or data["last_state_change"]
            )

            if ref_start is not None:

                duration = now - ref_start

                if MIN_MOVEMENT_SEC <= duration <= MAX_MOVEMENT_SEC:

                    if detected_state == "OPEN":
                        data["opening_time"] = duration

                    elif detected_state == "CLOSED":
                        data["closing_time"] = duration

                # FINGER EXTENSION

                if (
                    detected_state == "OPEN"
                    and prev_state in ("CLOSED", "PARTIAL")
                ):

                    exercise_key = "FINGER EXTENSION"

                    data["exercise_reps"][exercise_key] += 1

                    rom_value = mean_angle_change(
                        data["exercise_start_angles"],
                        data["joint_angles"]
                    )

                    if rom_value is not None:
                        data["exercise_rom"][exercise_key] = rom_value

                # FIST FLEXION

                if (
                    detected_state == "CLOSED"
                    and prev_state in ("OPEN", "PARTIAL")
                ):

                    data["rep_count"] += 1

                    exercise_key = "FIST FLEXION"

                    data["exercise_reps"][exercise_key] += 1

                    rom_value = mean_angle_change(
                        data["exercise_start_angles"],
                        data["joint_angles"]
                    )

                    if rom_value is not None:
                        data["exercise_rom"][exercise_key] = rom_value

                    if (
                        data["opening_time"] is not None
                        and data["closing_time"] is not None
                    ):

                        cycle_val = (
                            data["opening_time"]
                            + data["closing_time"]
                        )

                        if cycle_val <= MAX_MOVEMENT_SEC * 2:
                            data["cycle_times"].append(cycle_val)

                    rep_finger_roms = calculate_rep_finger_roms(
                        data["exercise_start_angles"],
                        data["joint_angles"]
                    )

                    if rep_finger_roms:
                        data["consistency_history"].append(
                            rep_finger_roms
                        )

            data["exercise_start_angles"] = dict(
                data["joint_angles"]
            )

            data["state"] = detected_state
            data["last_state_change"] = now
            data["movement_start_time"] = None

    # 7. EXERCISE DURATION

    if exercise_name in data["exercise_duration"]:

        if data["exercise_start_times"][exercise_name] is None:

            data["exercise_start_times"][exercise_name] = now

        data["exercise_duration"][exercise_name] += dt


# ==================================================
# HAND LABEL FROM MEDIAPIPE
# ==================================================

def get_hand_label(result, hand_index):

    if (
        not result.handedness
        or hand_index >= len(result.handedness)
        or not result.handedness[hand_index]
    ):

        return None

    label = result.handedness[hand_index][0].category_name

    # Swap because camera frame is mirrored

    if label == "Left":
        return "Right"

    elif label == "Right":
        return "Left"

    return None


# ==================================================
# MAIN APPLICATION
# ==================================================

def main():

    if not MODEL_PATH.exists():

        raise FileNotFoundError(
            f"Hand model not found at {MODEL_PATH}"
        )

    base_options = python.BaseOptions(
        model_asset_path=str(MODEL_PATH)
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=CONFIDENCE_THRESHOLD,
        min_hand_presence_confidence=CONFIDENCE_THRESHOLD,
        min_tracking_confidence=CONFIDENCE_THRESHOLD
    )

    landmarker = vision.HandLandmarker.create_from_options(
        options
    )

    face_cascade = None

    if FACE_MODEL_PATH.exists():

        face_cascade = cv2.CascadeClassifier(
            str(FACE_MODEL_PATH)
        )

    cap = cv2.VideoCapture(0)

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        CAMERA_WIDTH
    )

    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        CAMERA_HEIGHT
    )

    cap.set(
        cv2.CAP_PROP_FPS,
        30
    )

    if not cap.isOpened():

        landmarker.close()

        raise RuntimeError(
            "Camera could not be opened."
        )

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    cv2.resizeWindow(
        WINDOW_NAME,
        WINDOW_WIDTH,
        WINDOW_HEIGHT
    )

    frame_idx = 0
    cached_faces = []
    last_timestamp_ms = 0

    prev_time = time.monotonic()

    try:

        while cap.isOpened():

            ret, raw_frame = cap.read()

            if not ret:
                break

            now = time.monotonic()

            dt = max(
                0.0,
                min(0.2, now - prev_time)
            )

            prev_time = now

            timestamp_ms = max(
                int(now * 1000),
                last_timestamp_ms + 1
            )

            last_timestamp_ms = timestamp_ms
            frame_idx += 1

            # Mirror frame

            small_frame = cv2.flip(
                raw_frame,
                1
            )

            h_small, w_small, _ = small_frame.shape

            rgb_frame = cv2.cvtColor(
                small_frame,
                cv2.COLOR_BGR2RGB
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=rgb_frame
            )

            result = landmarker.detect_for_video(
                mp_image,
                timestamp_ms
            )

            # FACE DETECTION

            if (
                face_cascade is not None
                and frame_idx % FACE_DETECTION_INTERVAL == 0
            ):

                gray = cv2.cvtColor(
                    small_frame,
                    cv2.COLOR_BGR2GRAY
                )

                cached_faces = face_cascade.detectMultiScale(
                    gray,
                    1.2,
                    4,
                    minSize=(60, 60)
                )

            # Dashboard frame

            frame = cv2.resize(
                small_frame,
                (WINDOW_WIDTH, WINDOW_HEIGHT)
            )

            seen_hands = {}

            # HAND DETECTION

            if result.hand_landmarks:

                for hand_index, hand_lms in enumerate(
                    result.hand_landmarks
                ):

                    pts = [
                        (lm.x, lm.y, lm.z)
                        for lm in hand_lms
                    ]

                    wrist_x = int(pts[0][0] * w_small)
                    wrist_y = int(pts[0][1] * h_small)

                    in_face = any(
                        fx <= wrist_x <= fx + fw
                        and fy <= wrist_y <= fy + fh
                        for (fx, fy, fw, fh) in cached_faces
                    )

                    if in_face:
                        continue

                    label = get_hand_label(
                        result,
                        hand_index
                    )

                    if label is None:
                        continue

                    other_label = (
                        "Right"
                        if label == "Left"
                        else "Left"
                    )

                    # Prevent mid-tracking label flip

                    if (
                        HAND_STATES[other_label]["detected"]
                        and not HAND_STATES[label]["detected"]
                        and HAND_STATES[other_label]["landmarks"] is not None
                    ):

                        prev_wrist = (
                            HAND_STATES[other_label]["landmarks"][0]
                        )

                        if landmark_distance(
                            pts[0],
                            prev_wrist
                        ) < 0.18:

                            label = other_label

                    score = (
                        result.handedness[hand_index][0].score
                    )

                    if (
                        label not in seen_hands
                        or score > seen_hands[label][0]
                    ):

                        seen_hands[label] = (
                            score,
                            pts
                        )

            # UPDATE DETECTED HANDS

            for label, (_, pts) in seen_hands.items():

                HAND_STATES[label]["confirm_count"] += 1
                HAND_STATES[label]["missing_count"] = 0

                if (
                    HAND_STATES[label]["confirm_count"]
                    >= HAND_CONFIRM_FRAMES
                ):

                    HAND_STATES[label]["detected"] = True

                    update_hand_metrics(
                        label,
                        pts,
                        now,
                        dt
                    )

                    draw_skeleton(
                        frame,
                        HAND_STATES[label]["landmarks"]
                    )

            # MISSING HAND HANDLING

            for label in ("Left", "Right"):

                if label not in seen_hands:

                    HAND_STATES[label]["missing_count"] += 1

                    if (
                        HAND_STATES[label]["missing_count"]
                        > HAND_MISSING_FRAMES
                    ):

                        HAND_STATES[label]["detected"] = False
                        HAND_STATES[label]["confirm_count"] = 0

            # APPLICATION TITLE

            title_text = (
                "VISION GUIDED ROBOTIC HAND REHABILITATION"
            )

            text_size = cv2.getTextSize(
                title_text,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                2
            )[0]

            title_x = (
                WINDOW_WIDTH - text_size[0]
            ) // 2

            put_text(
                frame,
                title_text,
                title_x,
                42,
                (255, 255, 255),
                0.72,
                2
            )

            # DASHBOARDS

            draw_hand_dashboard(
                frame,
                "Left",
                x=20
            )

            draw_hand_dashboard(
                frame,
                "Right",
                x=WINDOW_WIDTH - 220
            )

            draw_exercise_panel(frame)

            # DEBUG INFORMATION

            debug_y = 425

            for label, x in [
                ("Left", 445),
                ("Right", 650)
            ]:

                data = HAND_STATES[label]

                if data["detected"]:

                    put_text(
                        frame,
                        f"{label} {data['pinch_target'] or 'PINCH'}: {data['pinch_ratio']:.2f}",
                        x,
                        debug_y,
                        (255, 255, 0),
                        0.30,
                        1
                    )


                    put_text(
                        frame,
                        f"SPREAD: {data['finger_spread_ratio']:.2f}",
                        x,
                        debug_y + 28,
                        (255, 255, 0),
                        0.30,
                        1
                    )

            cv2.imshow(
                WINDOW_NAME,
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q") or key == 27:
                break

            elif key == ord("r"):

                HAND_STATES["Left"] = create_hand_state()
                HAND_STATES["Right"] = create_hand_state()

    finally:

        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
