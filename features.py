"""Per-frame feature extraction: Eye Aspect Ratio, mouth ratio, head pose (MediaPipe FaceMesh)."""
import numpy as np
import config as C

# MediaPipe FaceMesh landmark indices (p1..p6 ordering for the EAR formula)
LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
MOUTH = dict(top=13, bottom=14, left=78, right=308)
POSE_IDS = [1, 152, 33, 263, 61, 291]  # nose, chin, eye corners, mouth corners
POSE_MODEL = np.array([
    [0.0, 0.0, 0.0],          # nose tip
    [0.0, -63.6, -12.5],      # chin
    [-43.3, 32.7, -26.0],     # right eye outer corner
    [43.3, 32.7, -26.0],      # left eye outer corner
    [-28.9, -28.9, -24.1],    # mouth left
    [28.9, -28.9, -24.1],     # mouth right
], dtype=np.float64)


def eye_aspect_ratio(p):
    """EAR = (|p2-p6| + |p3-p5|) / (2 |p1-p4|)."""
    v1 = np.linalg.norm(p[1] - p[5])
    v2 = np.linalg.norm(p[2] - p[4])
    h = np.linalg.norm(p[0] - p[3]) + 1e-8
    return (v1 + v2) / (2.0 * h)


def mouth_aspect_ratio(lm):
    v = np.linalg.norm(lm[MOUTH["top"]] - lm[MOUTH["bottom"]])
    h = np.linalg.norm(lm[MOUTH["left"]] - lm[MOUTH["right"]]) + 1e-8
    return v / h


def head_pose(lm_px, w, h):
    """Return (pitch, yaw, roll) in degrees using solvePnP on 6 landmarks."""
    import cv2
    img_pts = np.array([lm_px[i] for i in POSE_IDS], dtype=np.float64)
    f = float(w)
    cam = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, _ = cv2.solvePnP(POSE_MODEL, img_pts, cam, np.zeros((4, 1)),
                               flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    pitch, yaw, roll = angles
    # wrap pitch into [-90, 90] (solvePnP can flip by 180)
    if pitch > 90: pitch -= 180
    if pitch < -90: pitch += 180
    return float(pitch), float(yaw), float(roll)


def landmarks_to_features(lm_norm, w, h):
    """lm_norm: (468+, 3) normalised landmarks from FaceMesh -> feature vector (C.N_FEATURES,)."""
    lm_px = lm_norm[:, :2] * np.array([w, h])
    ear_l = eye_aspect_ratio(lm_px[LEFT_EYE])
    ear_r = eye_aspect_ratio(lm_px[RIGHT_EYE])
    mar = mouth_aspect_ratio(lm_px)
    pitch, yaw, roll = head_pose(lm_px, w, h)
    return np.array([ear_l, ear_r, (ear_l + ear_r) / 2, mar, pitch, yaw, roll, 1.0], dtype=np.float32)


def make_face_mesh():
    import mediapipe as mp
    return mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5)


def frame_to_features(face_mesh, frame_bgr, last=None):
    """Run FaceMesh on one BGR frame. If no face, repeat `last` values with face_found = 0."""
    import cv2
    h, w = frame_bgr.shape[:2]
    res = face_mesh.process(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    if res.multi_face_landmarks:
        lm = np.array([[p.x, p.y, p.z] for p in res.multi_face_landmarks[0].landmark])
        return landmarks_to_features(lm, w, h)
    out = np.zeros(C.N_FEATURES, dtype=np.float32) if last is None else last.copy()
    out[C.F_IDX["face_found"]] = 0.0
    return out
